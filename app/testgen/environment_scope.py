"""Which uncited segments may reach test generation as environment evidence.

**The gap.** CampusOne's specification states its test environment in three
places — §2.1 "UAT environment has pre-seeded fictional users",
§14.2 "test accounts are seeded", §2.2 "Use student IDs such as STU-20481" —
and none of them reached the generation prompt. Tracing it:

* the **flow** does not cite them, correctly: they describe the test
  environment, not the application, so there is no screen, element, action or
  rule for them to support;
* `app.testgen.source_scope` admits uncited segments only in
  `source_coverage.TEST_RELEVANT`, which is exactly `{TEST_CONSTRAINT,
  NEGATIVE_SCOPE}`;
* all three classify as `SegmentRole.UNCLASSIFIED`.

So they fell through every catalogue. The gate then demanded a setup mechanism
the model had no way to name, and ten CampusOne cases were refused over it.

**The rule this module adds**, and it is two conjunctions rather than a new
vocabulary:

1. the segment is **not** something the flow owes a claim for
   (`role not in FLOW_OWED`), so admitting it cannot stand in for a behaviour
   claim the flow should have made; and
2. `app.testgen.environment` actually finds a setup fact in its text that
   *licenses* something — provisioned data, a producible state, a documented
   simulation, an identifier convention. A business rule or an unreadable
   sentence licenses nothing and is not admitted.

Both existing abstractions are reused rather than duplicated:
`source_coverage`'s roles decide what is behaviour, and the environment
extractor decides what is setup. No new classification system, and
`SegmentRole` is untouched — adding a role there would change what the *flow*
audit counts as unclassified, which is a different pipeline's contract.

**What this is not.** It does not admit every uncited segment; it does not
change `cited_segment_ids` or flow claim coverage; and it does not relax
traceability. An admitted segment becomes citable *as environment evidence* and
is recorded separately from the flow's own citations, so a reviewer can always
tell which of a case's references supported behaviour and which supported
setup — see `EnvironmentScopeDecision.segment_ids` and
`TestGenPrompt.environment_segment_ids`.

Pure: no database, no provider, no network.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from app.flow.source_coverage import FLOW_OWED, SegmentRole
from app.testgen.environment import extract_environment_contract

__all__ = [
    "ADMISSIBLE_KINDS",
    "ADMITTED",
    "EnvironmentScopeDecision",
    "decide_environment_scope",
    "environment_evidence_kinds",
]

#: The reason recorded for a segment this module admits. One spelling, so a
#: caller can group by it without parsing prose.
ADMITTED = "environment_evidence"


def _segment_id(segment: Any) -> str:
    """`segment_id`, by key or attribute — the duck-typing the sibling uses."""
    if isinstance(segment, dict):
        return str(segment.get("segment_id"))
    return str(segment.segment_id)


@dataclass(frozen=True)
class EnvironmentScopeDecision:
    """The environment-evidence catalogue, with a reason for every candidate.

    Separate from `SourceScopeDecision.directives` on purpose. A directive says
    *which tests to write*; environment evidence says *how a test can be set
    up*. They arrive under different prompt headings with different contracts,
    and conflating them would make one of those contracts a lie.
    """

    #: Segments admitted as environment evidence, in the caller's own order.
    admitted: tuple[Any, ...]
    #: Why each candidate was admitted or left out, keyed by segment ID.
    #: Only candidates appear — a segment the flow cites is not a candidate and
    #: is accounted for by `SourceScopeDecision`.
    reasons: dict[str, str]
    #: Whether the policy was in force for this decision.
    enabled: bool

    @property
    def segment_ids(self) -> tuple[str, ...]:
        """The admitted IDs, for recording what a request carried."""
        return tuple(_segment_id(segment) for segment in self.admitted)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe, for a run record or a diagnostic."""
        return {
            "enabled": self.enabled,
            "admitted": list(self.segment_ids),
            "admitted_count": len(self.admitted),
            "reasons": dict(sorted(self.reasons.items())),
        }


#: The fact kinds that make an **uncited** segment admissible.
#:
#: `threshold` is deliberately absent, and that is the sharpest line this module
#: draws. A rule like "five consecutive failed sign-ins lock the account" is
#: *both* a statement of application behaviour and the mechanism for producing a
#: locked state. Admitting it here on the strength of the second reading would
#: put a behaviour rule the approved flow never cited in front of the model and
#: make it citable — which is precisely "artificially increasing claim
#: coverage", wearing a different hat.
#:
#: Nothing is lost by excluding it. A threshold rule the flow *does* cite is
#: already evidence, and `_ApprovedScope.environment_contract` reads the whole
#: citable catalogue — so CampusOne's BR-03, which the flow cites, still reaches
#: the TEST ENVIRONMENT section as a producible state. One the flow does *not*
#: cite is a flow coverage gap, and the honest report for it is
#: `audit_source_coverage`, not a quiet promotion here.
ADMISSIBLE_KINDS: frozenset[str] = frozenset({"convention", "provisioned", "simulation"})


def environment_evidence_kinds(segment: Any) -> tuple[str, ...]:
    """The admissible kinds this one segment carries, or `()`.

    The per-segment predicate, so `app.testgen.source_scope` can partition in
    the loop it already runs instead of walking the catalogue twice. The whole
    eligibility test for *content* lives here and nowhere else:
    `decide_environment_scope` below calls the same function.

    Returns kind names rather than a bool so a caller can say *why* a segment
    was admitted — "provisioned" and "convention" license different things, and
    a reason line that names them is answerable without re-deriving anything.

    Only `ADMISSIBLE_KINDS` count: see that constant for why a `threshold` rule
    is not an admission ticket.
    """
    contract = extract_environment_contract([segment])
    return tuple(
        sorted(
            {
                fact.kind
                for fact in (
                    *contract.provisioned,
                    *contract.simulations,
                    *contract.conventions,
                )
                if fact.kind in ADMISSIBLE_KINDS
            }
        )
    )


def decide_environment_scope(
    project_segments: Sequence[Any],
    *,
    cited_ids: Iterable[str],
    roles: dict[str, SegmentRole] | None = None,
    enabled: bool = True,
) -> EnvironmentScopeDecision:
    """Pick the uncited segments that carry usable test-environment evidence.

    `cited_ids` is the approved flow's own citations — those are already
    evidence and are never candidates here, so admitting a segment can never
    double-count a flow claim.

    `roles` is `audit_source_coverage`'s classification, passed in rather than
    recomputed: `decide_source_scope` already runs that audit for the same
    request, and running it twice over a 137-segment document would be waste.
    Omitted, the role test is skipped and eligibility rests on the environment
    extractor alone — which is the conservative direction, because the
    extractor is the half that requires a *setup* fact.

    Order-stable: the caller's order is preserved, so the same project and flow
    always produce the same catalogue and the same prompt.

    `enabled=False` returns an empty catalogue with every candidate's reason
    recorded, so turning the policy off is observable rather than silent.
    """
    cited = set(cited_ids)
    admitted: list[Any] = []
    reasons: dict[str, str] = {}

    for segment in project_segments:
        segment_id = _segment_id(segment)
        if segment_id in cited:
            # Already evidence. Not a candidate, and not this module's to
            # explain - `SourceScopeDecision.reasons` covers it.
            continue

        if roles is not None and roles.get(segment_id) in FLOW_OWED:
            # A requirement, rule or workflow the flow should have cited.
            # Admitting it here would quietly supply a behaviour claim the flow
            # never made, which is the one thing this must not do: the honest
            # report for it is the flow's own coverage gap.
            reasons[segment_id] = "flow_owed_behaviour"
            continue

        # The decisive test, and the reason this is not a keyword filter: the
        # extractor must find a fact that *licenses* something. A sentence that
        # merely mentions "test data" in passing, a business rule, or text in a
        # script the classifier cannot read all license nothing.
        kinds = environment_evidence_kinds(segment)
        if not kinds:
            reasons[segment_id] = "no_environment_fact"
            continue

        if not enabled:
            reasons[segment_id] = "policy_disabled"
            continue

        reasons[segment_id] = f"{ADMITTED}:{','.join(kinds)}"
        admitted.append(segment)

    return EnvironmentScopeDecision(admitted=tuple(admitted), reasons=reasons, enabled=enabled)
