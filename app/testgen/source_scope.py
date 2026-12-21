"""Which source segments reach a paid test generation, and why each one does.

**The gap this closes.** A test generation's catalogue has always been the
approved flow's own citations — `TestGenerationService._cited_segments`. That is
right for *evidence*: the flow is the specification, and material no flow
version used is not evidence for anything it says. But it is not the whole of
what a source document says about testing.

The audited mini-PDF made the difference concrete. Its 31 segments split into 14
the flow owed and cited, and 17 it did not. Of the uncited ones, six were
neither requirements nor noise:

    in/out of scope boundaries          what must not be invented
    "a smoke test, not exhaustive"      how much to write
    QA/system coverage targets          which cases the document asks for
    developer/unit coverage targets     at which level
    "do not invent endpoints" + quality what a case must carry
    prohibited/unspecified behaviour    what has no requirement at all

None of them can be a screen, an element or an action, so the flow had nowhere
to put them and citing them would have been fabrication — the flow is not
defective. But they are addressed at *test generation*, and test generation
could not see them.

**What this module decides, and what it deliberately does not.** It answers one
question — which segments go in the request — and splits the answer in two:

    cited       the approved flow's evidence. Unchanged, and still the only
                thing that establishes application behaviour.
    directives  test-relevant segments the flow does not cite. They constrain
                *which tests to write* and *what not to invent*. They authorize
                no screen, element, action or behaviour whatsoever.

That split is the whole safety property, and it is kept all the way into the
prompt: `app.testgen.prompt` renders the two under different headings with
different instructions, so "the document says do not invent X" can never be
read as "X exists". Everything downstream — the screen set, the coverage gate,
traceability — is unchanged and still judges the suite against the approved
flow alone.

**Classification is not re-implemented here.** The roles come from
`app.flow.source_coverage`, which already classifies every segment from generic
document structure (repetition, modal verbs, imperative address, list markers)
and knows nothing about any product or project. Two copies of a taxonomy are two
taxonomies, and the audit a reviewer reads must be the one the request obeys.
`TEST_RELEVANT` there is `{test_constraint, negative_scope}`: what to cover, and
what has no requirement.

**Off by default.** `TESTGEN_INCLUDE_TEST_RELEVANT_SEGMENTS` gates it, and with
it off `decide_source_scope` returns the cited set and nothing else — the same
list `_cited_segments` returned, in the same order. The prompt is then
byte-identical, which is why no prompt version moves.

Pure: no database, no provider, no network, no settings import.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from app.flow.source_coverage import FLOW_OWED, SegmentRole, audit_source_coverage
from app.testgen.environment_scope import (
    ADMITTED,
    environment_evidence_kinds,
)

__all__ = [
    "SourceScopeDecision",
    "decide_source_scope",
]


def _segment_id(segment: Any) -> str:
    """`segment_id`, by key or attribute.

    The same duck-typing `audit_source_coverage` uses, for the same reason: a
    caller holding ORM rows, contracts or dicts should not have to convert.
    """
    if isinstance(segment, dict):
        return str(segment.get("segment_id"))
    return str(segment.segment_id)


@dataclass(frozen=True)
class SourceScopeDecision:
    """The catalogue for one request, with a reason for every segment.

    Both lists are in the caller's own order, which
    `TestGenerationService._load_segments` fixed as
    `(document.created_at, document.id, segment.ordinal)` — so the same project
    and flow always produce the same catalogue in the same sequence, and the
    same prompt.
    """

    #: The approved flow's cited segments: the evidence. Never narrowed here.
    cited: tuple[Any, ...]
    #: Test-relevant segments the flow does not cite. Empty when the policy is
    #: off, which is the default.
    directives: tuple[Any, ...]
    #: Why each segment was admitted or left out, keyed by segment ID. Every
    #: segment the project holds appears exactly once, so "why is this not in
    #: the prompt?" is answerable without re-deriving anything.
    reasons: dict[str, str]
    #: Whether the directive policy was in force for this decision.
    enabled: bool

    #: Uncited segments carrying test-ENVIRONMENT evidence: seeded data, a
    #: documented simulation, an identifier convention. A third catalogue rather
    #: than more directives, because the two say different things - a directive
    #: constrains *which* tests to write, this says *how one can be set up* -
    #: and they reach the prompt under different headings with different
    #: contracts. Defaulted, so every existing construction keeps its meaning.
    #:
    #: **Not gated on the directive policy.** A segment here cannot carry
    #: application behaviour (`FLOW_OWED` roles are refused), so admitting it
    #: cannot widen what the suite may claim - only what it may cite as setup.
    #: Gating it behind a flag nobody has set would leave the fix inert.
    environment: tuple[Any, ...] = ()

    @property
    def segments(self) -> tuple[Any, ...]:
        """Everything the request carries: evidence first, then directives.

        Evidence first so the catalogue a model reads opens with the flow's own
        source, and the directives arrive as a qualification of it rather than
        the other way round.

        Environment evidence comes last, for the same reason: it qualifies how
        a case is set up rather than describing the application, and it reaches
        the prompt under its own heading.
        """
        return self.cited + self.directives + self.environment

    @property
    def allowed_segment_ids(self) -> frozenset[str]:
        """Every ID a generated case may cite.

        The union, because a directive the model acted on is evidence for that
        case having been written — a developer case that exists because the
        document asked for unit coverage of date validation should be able to
        say so. Membership is still closed: anything outside this set is
        refused by the provider enum, by parsing, and by
        `app.artifacts.traceability`.
        """
        return frozenset(_segment_id(s) for s in self.segments)

    @property
    def directive_ids(self) -> tuple[str, ...]:
        return tuple(_segment_id(s) for s in self.directives)

    @property
    def environment_ids(self) -> tuple[str, ...]:
        """The environment-evidence IDs, kept apart from `directive_ids`.

        This is what makes a reference "identifiable as environment setup": a
        case citing one of these cited a segment admitted for setup, and the
        run record says so. The citation itself is an ordinary `source_ref` -
        the generated-suite contract is unchanged - and the distinction lives
        in the catalogue record rather than in a new field on every ref.
        """
        return tuple(_segment_id(s) for s in self.environment)

    def to_dict(self) -> dict[str, Any]:
        """The policy, for the run record, the response and a refusal.

        Reported rather than implied: a reviewer reading a suite needs to know
        whether the generator was shown the document's test targets, and an
        operator comparing two runs needs to see that the catalogue changed.
        """
        return {
            "policy": "cited_plus_test_relevant" if self.enabled else "flow_cited_only",
            "enabled": self.enabled,
            "cited_segment_count": len(self.cited),
            "directive_segment_count": len(self.directives),
            "environment_segment_count": len(self.environment),
            "catalogue_size": len(self.segments),
            "directive_segment_ids": list(self.directive_ids),
            # Recorded separately from the flow's citations and from the
            # directives, so "which of this case's refs supported setup rather
            # than behaviour?" is answerable from the run record.
            "environment_segment_ids": list(self.environment_ids),
            # Not every segment's reason - that would put the whole document in
            # every run record. The admitted ones, which are what cost tokens.
            "admitted": {
                segment_id: self.reasons.get(segment_id, "")
                for segment_id in (_segment_id(s) for s in self.segments)
            },
            "excluded_segment_count": len(self.reasons) - len(self.segments),
            "directives_are_not_behaviour_evidence": True,
            "environment_evidence_is_not_behaviour_evidence": True,
            "metrics_note": (
                "claim coverage, segment citation coverage, requirement coverage "
                "and test coverage are four different measurements; this is a "
                "statement about the request's catalogue only, not about any of "
                "them. See app.flow.source_coverage."
            ),
        }


def decide_source_scope(
    project_segments: Sequence[Any],
    flow: Any,
    *,
    enabled: bool,
    directive_roles: Iterable[SegmentRole] | None = None,
) -> SourceScopeDecision:
    """Split a project's segments into evidence, directives and the rest.

    `project_segments` must be **every** segment the project holds, not the
    cited subset: `audit_source_coverage` detects a running header by its
    repetition across the document, so classifying a filtered list would
    misread headers as content. Only the classification needs the whole set —
    nothing uncited and non-directive reaches the prompt.

    With `enabled=False` the result is exactly today's behaviour: `cited` is the
    flow's own citations in catalogue order and `directives` is empty.

    `directive_roles` defaults to `app.flow.source_coverage.TEST_RELEVANT`,
    taken from the report itself rather than restated, and is injectable only so
    a test can pin the role set it is asserting about.
    """
    report = audit_source_coverage(project_segments, flow)
    by_id = {coverage.segment_id: coverage for coverage in report.segments}

    if directive_roles is None:
        wanted = {coverage.role for coverage in report.test_relevant_segments}
    else:
        wanted = set(directive_roles)

    cited: list[Any] = []
    environment: list[Any] = []
    directives: list[Any] = []
    reasons: dict[str, str] = {}

    for segment in project_segments:
        segment_id = _segment_id(segment)
        coverage = by_id.get(segment_id)
        role = coverage.role if coverage is not None else SegmentRole.UNCLASSIFIED
        is_cited = bool(coverage is not None and coverage.cited)

        if is_cited:
            cited.append(segment)
            reasons[segment_id] = (
                f"cited by the approved flow ({len(coverage.claims)} claim(s)); "
                f"classified {role} - evidence for what the application does"
            )
            continue

        if enabled and role in wanted:
            directives.append(segment)
            reasons[segment_id] = (
                f"not cited by the approved flow, classified {role} - admitted as a "
                "TEST-GENERATION DIRECTIVE: it constrains which tests to write or "
                "what not to invent, and authorizes no application behaviour"
            )
            continue

        # Environment evidence: not behaviour the flow owes a claim for, and
        # carrying a setup fact that licenses something. Checked after the
        # directive branch so a test constraint stays a directive.
        if role not in FLOW_OWED and (kinds := environment_evidence_kinds(segment)):
            environment.append(segment)
            reasons[segment_id] = (
                f"not cited by the approved flow, classified {role} - admitted as "
                f"{ADMITTED} ({', '.join(kinds)}): it states how a test can be set "
                "up, and authorizes no application behaviour"
            )
            continue

        reasons[segment_id] = f"not cited by the approved flow, classified {role} - excluded: " + (
            "the directive policy is disabled"
            if role in wanted
            else "it is neither the approved flow's evidence nor a test-"
            "generation directive, so it would cost tokens without "
            "constraining the suite"
        )

    return SourceScopeDecision(
        cited=tuple(cited),
        directives=tuple(directives),
        environment=tuple(environment),
        reasons=reasons,
        enabled=enabled,
    )
