"""What happened to every source segment — the fourth coverage question.

**Why a fourth metric.** `app.artifacts.traceability` already reports two, and
they are easy to mistake for a third:

| metric | question it answers |
|---|---|
| claim coverage | of the claims the flow *contains*, how many cite a segment? |
| segment citation coverage | of the segments *available*, how many are cited at least once? |
| **requirement coverage** | of the *substantive requirements in the source*, how many does the flow represent? |
| test coverage | of those requirements, how many do the generated tests exercise? |

A real approved flow reported **38/38 claims cited, 100% claim coverage, and
54.84% segment coverage** (17 of 31). Neither number can tell a reviewer whether
the missing 14 were headers or requirements. Claim coverage cannot: it only looks
at claims that exist, so a flow that omitted a requirement entirely still scores
100%. Segment coverage cannot either: driving it to 100% would mean citing a page
footer as an application rule, which is fabrication.

So this module classifies every segment by the **role its text plays**, and
reports uncited segments only where the role implies the flow owed something.
That is the difference between "14 segments are uncited" and "14 segments are
uncited, 2 of which carry requirements the flow has nowhere to put".

**Application-agnostic by construction.** Every rule below reads generic document
structure - repetition across pages, modal verbs, imperative address to the
reader, list markers - and none of them knows anything about any particular
product, project or document. There are no sample IDs, screen names or domain
words anywhere in this file.

**Advisory, not a gate.** Nothing here can fail a reconstruction. A flow that
omits a requirement is a *review* finding: the reviewer is the one who decides
whether to edit the flow, re-run, or accept the gap, and the existing approval
workflow is where that decision belongs. Failing a run because a footer went
uncited would be the error this module exists to prevent.

Pure: no database, no provider, no network, no clock.
"""

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

__all__ = [
    "SegmentCoverage",
    "SegmentRole",
    "SourceCoverageReport",
    "audit_source_coverage",
]


class SegmentRole(StrEnum):
    """What a segment's text *is*, which decides what the flow owes it.

    Ordered from "the flow must represent this" to "the flow must not invent
    anything for this".
    """

    #: Application behaviour: a screen, a field, a control, an observable
    #: outcome. The flow is expected to represent it.
    REQUIREMENT = "requirement"
    #: A named or modal constraint on behaviour - a validation, a business rule.
    #: Also expected in the flow, as a rule or a validation.
    RULE = "rule"
    #: A step a user performs, or a movement between screens.
    WORKFLOW = "workflow"
    #: A constraint aimed at the *tests* rather than at the application: what to
    #: cover, at which level, to what standard. Relevant to test generation, not
    #: to the flow's screens.
    TEST_CONSTRAINT = "test_constraint"
    #: What is explicitly NOT required. Substantive - it bounds invention - but
    #: it describes absence, so no screen, element or action can carry it.
    NEGATIVE_SCOPE = "negative_scope"
    #: An instruction to whoever reads the document about how to interpret it:
    #: what counts as a source fact, when to mark an inference, what not to
    #: invent. The pipeline's own contract honours these; they are not
    #: application behaviour.
    INTERPRETATION = "interpretation"
    #: A statement of when the exercise as a whole has succeeded.
    ACCEPTANCE = "acceptance"
    #: A title, a running header or footer, a page number, a document
    #: identifier. Carries no requirement at all.
    METADATA = "metadata"
    #: Substantially the same content as an earlier segment.
    DUPLICATE = "duplicate"
    #: Classified by nothing above. Reported as needing a human read rather than
    #: silently assumed harmless - an unclassified segment is an open question,
    #: not a pass.
    UNCLASSIFIED = "unclassified"


#: Roles whose segments the FLOW is expected to represent. An uncited segment in
#: one of these is a reportable gap.
FLOW_OWED = frozenset({SegmentRole.REQUIREMENT, SegmentRole.RULE, SegmentRole.WORKFLOW})

#: Roles that should reach TEST GENERATION, whether or not the flow cites them.
#: `TEST_CONSTRAINT` says which tests to write; `NEGATIVE_SCOPE` says what not to
#: invent while writing them.
TEST_RELEVANT = frozenset({SegmentRole.TEST_CONSTRAINT, SegmentRole.NEGATIVE_SCOPE})

#: Roles the flow legitimately leaves uncited. Citing a page footer as an
#: application rule is fabrication, which is worse than a lower percentage.
FLOW_EXEMPT = frozenset(
    {
        SegmentRole.METADATA,
        SegmentRole.INTERPRETATION,
        SegmentRole.ACCEPTANCE,
        SegmentRole.TEST_CONSTRAINT,
        SegmentRole.DUPLICATE,
    }
)

# --- the generic signals -----------------------------------------------------
#
# Each is ordinary document structure, not domain vocabulary.

#: A page marker, which is what makes a running header recognisable.
_PAGE_MARKER = re.compile(r"\bpage\s+\d+\b", re.IGNORECASE)

#: Second person or bare imperative aimed at the reader of the document, about
#: how to treat the document. "Treat only statements in this document as...",
#: "Do not invent...", "Mark any unavoidable inference...", "record the
#: assumption".
_INTERPRETATION = re.compile(
    r"\b(?:"
    r"treat\s+(?:only|every|this)|do\s+not\s+invent|must\s+not\s+be\s+invented|"
    r"mark\s+(?:any|every|the)\s+\w*\s*inferen|record\s+(?:an?|the)?\s*(?:explicit\s+)?"
    r"(?:inferenc|assumption)|rather\s+than\s+presenting|"
    r"use\s+it\s+to\s+verify|preserve\s+short\s+quoted|"
    r"this\s+is\s+a\s+synthetic|is\s+test\s+data|not\s+a\s+real"
    r")\b",
    re.IGNORECASE,
)

#: Content addressed at the generated tests: which levels, which cases, which
#: quality bar.
_TEST_CONSTRAINT = re.compile(
    r"\b(?:"
    r"(?:qa|system|developer|unit|integration)\s*/?\s*(?:system|unit)?\s*tests?\b|"
    r"test[- ]generation|generate\s+(?:a\s+)?(?:suite|tests?)|"
    r"keep\s+(?:unit\s+)?tests?\s+tied|quality\s+checks?|"
    r"every\s+test\s+has|acceptance\s+targets?|exhaustive\s+product\s+coverage"
    r")\b",
    re.IGNORECASE,
)

#: An explicit statement that something is not required or out of scope.
_NEGATIVE_SCOPE = re.compile(
    r"\b(?:"
    r"out\s+of\s+scope|no\s+requirement\s+exists|not\s+required|"
    r"does\s+not\s+(?:cover|include|prescribe)|is\s+not\s+prescribed|"
    r"not\s+in\s+scope"
    r")\b",
    re.IGNORECASE,
)

#: A segment that OPENS by declaring scope. "In scope: ... Out of scope: ..."
#: enumerates behaviour, so the positive signals fire on it - but it is a summary
#: of scope, not a unique requirement, and its in-scope items are stated again in
#: full elsewhere in any document organised this way. Judged on the opening so a
#: mid-sentence "in scope" does not capture a requirement.
_SCOPE_LEAD = re.compile(r"\b(?:in|out\s+of)\s+scope\b|^scope\b", re.IGNORECASE)

#: A statement of overall success for the exercise.
_ACCEPTANCE = re.compile(
    r"\b(?:pass\s+condition|end[- ]to[- ]end\s+pass|acceptance\s+criteri)\b",
    re.IGNORECASE,
)

#: A named rule, or a modal obligation - the shape a validation statement takes
#: in any specification.
_RULE = re.compile(
    r"(?:\b[A-Z]{2,}-\d{1,3}\b)"  # BR-08, REQ-12, AC-3
    r"|\b(?:must|shall|may\s+not|cannot|is\s+required|are\s+required|"
    r"is\s+rejected|are\s+rejected|is\s+blocked|at\s+least|no\s+more\s+than)\b",
    re.IGNORECASE,
)

#: A step performed by a user, or a movement between parts of the application.
_WORKFLOW = re.compile(
    r"\b(?:"
    r"navigat|returns?\s+to|opens?\s+the|selecting|select\b|submits?\b|submit\b|"
    r"signs?\s+(?:in|out)|sign[- ](?:in|out)\b|enter\b|enters\b|clicks?\b|"
    r"happy[- ]path|workflow|step\b"
    r")",
    re.IGNORECASE,
)

#: Application surface: a thing on a screen, or a thing the application shows.
_REQUIREMENT = re.compile(
    r"\b(?:"
    r"screens?\b|fields?\b|buttons?\b|headings?\b|labels?\b|messages?\b|"
    r"shows?\b|displays?\b|appears?\b|contains?\b|form\b|page\s+shows"
    r")\b",
    re.IGNORECASE,
)

#: Below this many characters a segment is treated as too short to carry a
#: requirement on its own, which is what a stray heading or page number is.
_SHORT_TEXT = 40

#: How far into a segment a page marker still counts as a running header. A
#: header sits at the top; a requirement that merely mentions a page number
#: mentions it mid-sentence.
_HEADER_WINDOW = 120

#: How far into a segment a scope declaration still counts as the segment's
#: subject rather than an aside.
_SCOPE_WINDOW = 40


@dataclass(frozen=True)
class SegmentCoverage:
    """One segment: what it is, whether it was cited, and what that implies."""

    segment_id: str
    ordinal: int
    role: SegmentRole
    summary: str
    cited: bool
    #: Where in the flow this segment is cited, as JSON-ish paths. Empty when
    #: uncited; this is what turns "represented" from an assertion into evidence.
    claims: tuple[str, ...] = ()
    #: Why the classifier decided this role, so a reviewer can disagree with it.
    reason: str = ""

    @property
    def flow_owes_it(self) -> bool:
        """Whether an uncited state is a gap rather than a legitimate omission."""
        return self.role in FLOW_OWED and not self.cited

    @property
    def test_relevant(self) -> bool:
        """Whether test generation should see this segment's content."""
        return self.role in TEST_RELEVANT

    @property
    def needs_review(self) -> bool:
        return self.role is SegmentRole.UNCLASSIFIED and not self.cited

    def to_dict(self) -> dict[str, Any]:
        return {
            "segment_id": self.segment_id,
            "ordinal": self.ordinal,
            "role": str(self.role),
            "summary": self.summary,
            "cited": self.cited,
            "claims": list(self.claims),
            "reason": self.reason,
            "flow_owes_it": self.flow_owes_it,
            "test_relevant": self.test_relevant,
        }


@dataclass(frozen=True)
class SourceCoverageReport:
    """Every segment accounted for, and the four metrics kept apart."""

    segments: tuple[SegmentCoverage, ...]

    # --- the counts a reviewer reads first ---------------------------------
    @property
    def segment_count(self) -> int:
        return len(self.segments)

    @property
    def cited_count(self) -> int:
        return sum(1 for s in self.segments if s.cited)

    @property
    def segment_citation_coverage(self) -> float:
        """The metric that is *not* a quality measure. See the module docstring."""
        return self.cited_count / self.segment_count if self.segments else 0.0

    @property
    def substantive(self) -> tuple[SegmentCoverage, ...]:
        """Segments whose role means the flow is expected to represent them."""
        return tuple(s for s in self.segments if s.role in FLOW_OWED)

    @property
    def uncovered_requirements(self) -> tuple[SegmentCoverage, ...]:
        """The finding that matters: substantive content the flow does not cite."""
        return tuple(s for s in self.segments if s.flow_owes_it)

    @property
    def requirement_coverage(self) -> float:
        """Of the segments the flow owes, how many does it cite?

        1.0 with an empty denominator: a document with no substantive
        requirements has none missing, which is different from scoring zero.
        """
        owed = self.substantive
        if not owed:
            return 1.0
        return sum(1 for s in owed if s.cited) / len(owed)

    @property
    def test_relevant_segments(self) -> tuple[SegmentCoverage, ...]:
        return tuple(s for s in self.segments if s.test_relevant)

    @property
    def test_relevant_uncited(self) -> tuple[SegmentCoverage, ...]:
        """Test-level constraints the flow did not cite.

        Not a flow defect - the flow has no place for "cover the happy path" -
        but it *is* why such a constraint can be invisible to test generation,
        whose catalogue is the flow's own citations. Reported so the gap is a
        decision rather than a surprise.
        """
        return tuple(s for s in self.segments if s.test_relevant and not s.cited)

    @property
    def needs_review(self) -> tuple[SegmentCoverage, ...]:
        return tuple(s for s in self.segments if s.needs_review)

    @property
    def ok(self) -> bool:
        """Whether every segment the flow owes is cited and none is unclassified."""
        return not self.uncovered_requirements and not self.needs_review

    def by_role(self) -> dict[str, int]:
        return dict(Counter(str(s.role) for s in self.segments))

    def warnings(self) -> tuple[str, ...]:
        """Review-ready lines. Advisory: nothing here fails a run."""
        lines: list[str] = []
        for segment in self.uncovered_requirements:
            lines.append(
                f"{segment.segment_id}: {segment.role} content is not cited by any "
                f"flow claim - {segment.summary}"
            )
        for segment in self.needs_review:
            lines.append(
                f"{segment.segment_id}: uncited and unclassified, needs a human read "
                f"- {segment.summary}"
            )
        for segment in self.test_relevant_uncited:
            lines.append(
                f"{segment.segment_id}: {segment.role} relevant to test generation is "
                f"not cited by the flow, so test generation cannot see it - "
                f"{segment.summary}"
            )
        return tuple(lines)

    def to_dict(self, *, include_segments: bool = True) -> dict[str, Any]:
        """The report as a payload. The four metrics are named, never merged."""
        payload: dict[str, Any] = {
            "segment_count": self.segment_count,
            "cited_count": self.cited_count,
            "segment_citation_coverage": round(self.segment_citation_coverage, 4),
            "substantive_count": len(self.substantive),
            "requirement_coverage": round(self.requirement_coverage, 4),
            "uncovered_requirement_ids": [s.segment_id for s in self.uncovered_requirements],
            "test_relevant_ids": [s.segment_id for s in self.test_relevant_segments],
            "test_relevant_uncited_ids": [s.segment_id for s in self.test_relevant_uncited],
            "needs_review_ids": [s.segment_id for s in self.needs_review],
            "roles": self.by_role(),
            "ok": self.ok,
            "warnings": list(self.warnings()),
            # Said explicitly, because the two were confused once already: a
            # flow can cite every claim it contains and still omit a
            # requirement. One number does not substitute for the other.
            "metrics_note": (
                "claim coverage, segment citation coverage, requirement coverage and "
                "test coverage are four different measurements; see "
                "app.flow.source_coverage"
            ),
        }
        if include_segments:
            payload["segments"] = [s.to_dict() for s in self.segments]
        return payload


def _summarize(text: str, *, limit: int = 110) -> str:
    collapsed = " ".join((text or "").split())
    return collapsed if len(collapsed) <= limit else collapsed[: limit - 1] + "…"


def _repeated_prefixes(texts: Sequence[str], *, min_occurrences: int = 2) -> set[str]:
    """Opening phrases that recur across segments - a running header or footer.

    Generic: it looks for repetition, not for any particular wording. A phrase
    that opens two or more segments of a multi-page document is the document
    talking about itself.
    """
    counter: Counter[str] = Counter()
    for text in texts:
        words = " ".join((text or "").split()).split(" ")
        if len(words) >= 6:
            counter[" ".join(words[:6]).lower()] += 1
    return {prefix for prefix, count in counter.items() if count >= min_occurrences}


def _classify(text: str, *, repeated: set[str], seen: dict[str, str]) -> tuple[SegmentRole, str]:
    """One segment's role, from generic document signals only.

    Order matters and encodes precedence: a line that is both a running header
    and a sentence about tests is a header, because its repetition is the
    stronger signal; a statement about what tests to write is a test constraint
    even though it also contains modal verbs.
    """
    collapsed = " ".join((text or "").split())
    lowered = collapsed.lower()
    opening = " ".join(lowered.split(" ")[:6])

    if not collapsed:
        return SegmentRole.METADATA, "empty"

    normalized = re.sub(r"\W+", " ", lowered).strip()
    if normalized in seen:
        return SegmentRole.DUPLICATE, f"same content as {seen[normalized]}"

    # A running header/footer: repeats across the document and carries a page
    # marker. Both conditions, so a repeated *requirement* is not dismissed.
    if opening in repeated and _PAGE_MARKER.search(collapsed):
        return SegmentRole.METADATA, "repeated running header with a page marker"
    page_marker = _PAGE_MARKER.search(collapsed)
    if page_marker is not None and page_marker.start() <= _HEADER_WINDOW:
        # A page number in the opening run of text is a running header or a
        # title block - the document naming itself. Position rather than length,
        # because a title block may be long (document ID, version, scope) and a
        # requirement never opens with "Page 2".
        return SegmentRole.METADATA, "page marker in the opening text: header or title block"

    if _SCOPE_LEAD.search(collapsed[:_SCOPE_WINDOW]):
        return (
            SegmentRole.NEGATIVE_SCOPE,
            "opens by declaring scope; bounds invention rather than adding a requirement",
        )
    if _ACCEPTANCE.search(collapsed):
        return SegmentRole.ACCEPTANCE, "states when the exercise as a whole passes"
    if _TEST_CONSTRAINT.search(collapsed):
        return SegmentRole.TEST_CONSTRAINT, "constrains the generated tests, not the application"
    negative = _NEGATIVE_SCOPE.search(collapsed)
    if negative is not None:
        # Positive content wins when it comes *first*: "show X ... the format is
        # not prescribed" is a requirement that happens to note a gap, not a
        # statement of absence. Only a segment that leads with absence is scope.
        positive = _RULE.search(collapsed) or _WORKFLOW.search(collapsed)
        if positive is None or negative.start() < positive.start():
            return SegmentRole.NEGATIVE_SCOPE, "leads with what is not required"
    if _INTERPRETATION.search(collapsed):
        return SegmentRole.INTERPRETATION, "instructs the reader how to interpret the document"

    if _RULE.search(collapsed):
        return SegmentRole.RULE, "named rule or modal obligation"
    if _WORKFLOW.search(collapsed):
        return SegmentRole.WORKFLOW, "a step a user performs, or a movement"
    if _REQUIREMENT.search(collapsed) and len(collapsed) >= _SHORT_TEXT:
        return SegmentRole.REQUIREMENT, "describes application surface or output"

    if len(collapsed) < _SHORT_TEXT:
        return SegmentRole.METADATA, "too short to carry a requirement"
    return SegmentRole.UNCLASSIFIED, "no generic signal matched"


def _claim_paths(flow: Any) -> dict[str, list[str]]:
    """Segment ID -> the flow paths that cite it.

    Walks the artifact as data rather than through the typed model, so it works
    on a `Flow`, on a `model_dump()`, and on a stored `flow_versions.artifact`
    read straight from the database.
    """
    payload = flow if isinstance(flow, dict) else flow.model_dump(mode="json")
    found: dict[str, list[str]] = {}

    def walk(node: Any, path: str) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "source_refs" and isinstance(value, list):
                    for ref in value:
                        if isinstance(ref, dict) and isinstance(ref.get("segment_id"), str):
                            found.setdefault(ref["segment_id"], []).append(path or "(flow)")
                else:
                    walk(value, f"{path}.{key}" if path else key)
        elif isinstance(node, list):
            for index, item in enumerate(node):
                walk(item, f"{path}[{index}]")

    walk(payload, "")
    return found


def audit_source_coverage(
    segments: Iterable[Any],
    flow: Any,
) -> SourceCoverageReport:
    """Account for every segment against one flow.

    `segments` may be ORM rows, `SourceSegment` contracts or plain dicts - it
    reads `segment_id`, `ordinal` and `text` by attribute or key, so a caller
    does not have to convert. `flow` may be a `Flow`, a dump, or a stored
    artifact.

    Deliberately read-only and side-effect free, so it can audit an *already
    approved* flow without touching it. That is how an existing version gets a
    coverage answer without a provider call or a new run.
    """

    def field(item: Any, name: str, default: Any = None) -> Any:
        if isinstance(item, dict):
            return item.get(name, default)
        return getattr(item, name, default)

    ordered = sorted(
        segments, key=lambda s: field(s, "ordinal") if field(s, "ordinal") is not None else 0
    )
    texts = [str(field(s, "text") or "") for s in ordered]
    repeated = _repeated_prefixes(texts)
    cited = _claim_paths(flow)

    seen: dict[str, str] = {}
    results: list[SegmentCoverage] = []
    for index, segment in enumerate(ordered):
        segment_id = str(field(segment, "segment_id"))
        text = texts[index]
        role, reason = _classify(text, repeated=repeated, seen=seen)
        normalized = re.sub(r"\W+", " ", " ".join(text.split()).lower()).strip()
        seen.setdefault(normalized, segment_id)
        paths = tuple(cited.get(segment_id, ()))
        results.append(
            SegmentCoverage(
                segment_id=segment_id,
                ordinal=int(field(segment, "ordinal") or 0),
                role=role,
                summary=_summarize(text),
                cited=bool(paths),
                claims=paths,
                reason=reason,
            )
        )
    return SourceCoverageReport(segments=tuple(results))
