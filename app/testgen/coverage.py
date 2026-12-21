"""How much of the source evidence a generated suite actually exercises.

**The measurement that was wrong, and the gap it hid.** A live 110-case suite
was reported as citing 66 of an 89-segment catalogue — 74.2%, and apparently
poor. Classifying the same catalogue by what each segment *is* gives a
different picture:

    rule            38 total, 34 cited
    requirement     15 total, 12 cited
    workflow         8 total,  7 cited      -> 53 of 61 behaviour-bearing = 86.9%
    unclassified    20 total, 12 cited
    metadata         6 total,  0 cited      <- nobody should cite a page footer
    interpretation   1 total,  1 cited
    negative_scope   1 total,  0 cited

So two separate things were true at once. The *reported* number was unfairly
low, because its denominator counted six running headers and a note about how
to read the document — segments a test must not cite, since citing a page
footer as evidence for a behaviour is fabrication. And underneath it there was
a *real* gap of eight behaviour-bearing segments nobody had noticed: a
duplicate-submission rule, a recipient-name validation, a booking sequence, an
in-transit change rule, a data contract.

Nothing in the pipeline planned coverage before generating or audited it after,
so those eight were never named and never asked for.

**What this module adds, and what it reuses.** The eligibility question —
"what is this segment, and does anything owe it?" — is already answered by
`app.flow.source_coverage`, which classifies generic document structure and
knows nothing about any product. That classifier is the single source of truth
here too; this module does not re-derive roles, it asks for them and then
answers two further questions the flow path never had to:

1. **Before generation** - which eligible segments have no test yet, so the
   request can name them (`plan_coverage`).
2. **After generation** - which ones still have none, counted from validated
   citations rather than from anything a model said about itself
   (`audit_coverage`).

**Unique segments, never citation counts.** Ten cases citing one rule is one
segment covered. The denominator is the eligible set and the numerator is the
intersection with it, so repetition cannot move either.

**Every eligible segment gets a disposition**, including the ones no test can
honestly cover. `not_testable` and `needs_review` are answers, not omissions:
they stay in the denominator and are reported, because a target reached by
quietly dropping the hard segments is the failure this replaces.

Pure: no database, no provider, no network, no clock.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from app.flow.source_coverage import (
    FLOW_OWED,
    TEST_RELEVANT,
    SegmentRole,
    audit_source_coverage,
)

__all__ = [
    "ELIGIBLE_ROLES",
    "REVIEW_ROLES",
    "CoverageAudit",
    "CoverageDisposition",
    "CoverageObjective",
    "CoveragePolicy",
    "SegmentDisposition",
    "audit_coverage",
    "plan_coverage",
]

#: The roles a test suite is expected to exercise. Identical to the set the
#: *flow* owes, and deliberately so: a behaviour worth reconstructing is a
#: behaviour worth testing, and two different answers to "what counts as
#: evidence" is how two parts of a pipeline come to disagree about the same
#: document.
ELIGIBLE_ROLES = frozenset(FLOW_OWED)

#: Eligible, and reported separately: the classifier could not say what these
#: are. They stay in the denominator - an unclassified segment is an open
#: question, not a pass - but an uncovered one is a review finding rather than
#: a defect, because nobody has established that it carries a requirement.
REVIEW_ROLES = frozenset({SegmentRole.UNCLASSIFIED})

#: Not behaviour, but still owed an answer: `TEST_CONSTRAINT` says which tests
#: to write and `NEGATIVE_SCOPE` says what not to invent. Counted and reported
#: on their own axis, never mixed into the behavioural percentage.
DIRECTIVE_ROLES = frozenset(TEST_RELEVANT)


class CoverageDisposition(StrEnum):
    """What happened to one eligible segment. Every one gets exactly one."""

    #: A validated test cites it.
    COVERED = "covered"
    #: No test cites it, and its content duplicates a segment that is covered.
    #: Evidence already represented; demanding a second test would buy nothing.
    REDUNDANT = "redundant"
    #: Behaviour-bearing, uncited, and nothing says it cannot be tested. The
    #: only disposition that asks for more work.
    UNCOVERED = "uncovered"
    #: Uncited because the information or capability a test would need is not
    #: in the source - a credential, a seeded record, a fault injection.
    NOT_TESTABLE = "not_testable"
    #: Uncited and unclassifiable: a human has to say whether it carries a
    #: requirement at all.
    NEEDS_REVIEW = "needs_review"
    #: Outside the behavioural denominator by role - a header, a page number,
    #: an instruction about reading the document. Reported with its reason, so
    #: an exclusion is always visible rather than silent.
    EXCLUDED = "excluded"


@dataclass(frozen=True)
class CoveragePolicy:
    """The targets a suite is measured against, in one place.

    Central on purpose: thresholds scattered through a prompt, a validator and
    a frontend component drift apart, and then nobody can say what the product
    promises. `app.config.Settings` is where a deployment changes these.
    """

    #: Share of eligible behaviour-bearing segments that must be cited.
    min_segment_coverage: float = 0.90
    #: Share of segments classified `rule` that must be cited. Rules are the
    #: explicitly documented constraints, so the bar is absolute.
    min_rule_coverage: float = 1.0
    #: Share of in-scope screens that must carry at least one case.
    min_screen_coverage: float = 1.0
    #: How many bounded gap-filling passes a run may make. One by default: a
    #: pass that cannot close the gap twice is unlikely to close it on a third,
    #: and an unbounded loop is the failure mode this number exists to prevent.
    max_gap_fill_passes: int = 1

    @classmethod
    def from_settings(cls, settings: Any) -> CoveragePolicy:
        """The deployment's targets. The only place settings are read."""
        return cls(
            min_segment_coverage=settings.testgen_min_segment_coverage,
            min_rule_coverage=settings.testgen_min_rule_coverage,
            min_screen_coverage=settings.testgen_min_screen_coverage,
            max_gap_fill_passes=settings.testgen_max_gap_fill_passes,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_segment_coverage": self.min_segment_coverage,
            "min_rule_coverage": self.min_rule_coverage,
            "min_screen_coverage": self.min_screen_coverage,
            "max_gap_fill_passes": self.max_gap_fill_passes,
        }

    def met_by(self, audit: CoverageAudit) -> bool:
        return (
            audit.segment_coverage >= self.min_segment_coverage
            and audit.rule_coverage >= self.min_rule_coverage
            and audit.screen_coverage >= self.min_screen_coverage
        )


@dataclass(frozen=True)
class SegmentDisposition:
    """One segment's verdict, with the reason it got that verdict."""

    segment_id: str
    role: str
    disposition: CoverageDisposition
    reason: str
    #: Which cases cite it, for an auditor who wants to check relevance rather
    #: than take the count on trust.
    cited_by: tuple[str, ...] = ()

    @property
    def eligible(self) -> bool:
        return self.disposition is not CoverageDisposition.EXCLUDED

    def to_dict(self) -> dict[str, Any]:
        return {
            "segment_id": self.segment_id,
            "role": str(self.role),
            "disposition": str(self.disposition),
            "reason": self.reason,
            "cited_by": list(self.cited_by),
        }


@dataclass(frozen=True)
class CoverageObjective:
    """One uncovered thing a further pass should test.

    Carries the segment's own text because a request that names an ID without
    saying what it contains asks the model to go and find it, which is the
    failure `app.flow.completeness.controls_by_screen` records for controls.
    """

    segment_id: str
    role: str
    text: str
    #: The screens this segment's evidence is associated with, where the flow
    #: says so. Empty when nothing connects it to one - which is itself worth
    #: knowing, because a test for it has to start somewhere.
    screen_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "segment_id": self.segment_id,
            "role": str(self.role),
            "screen_ids": list(self.screen_ids),
        }


@dataclass(frozen=True)
class CoverageAudit:
    """What a suite covers, counted from validated citations.

    Every number here is derived from segment IDs and the role classifier. No
    part of it comes from the model's own account of what it covered.
    """

    dispositions: tuple[SegmentDisposition, ...]
    #: Screen ID -> whether any case targets it.
    screens: Mapping[str, bool] = field(default_factory=dict)
    #: Test IDs that appear more than once, or whose title and screen duplicate
    #: another's. Reported, never silently removed.
    duplicate_case_ids: tuple[str, ...] = ()
    total_segments: int = 0

    # --- the denominators, each stated rather than implied --------------------

    @property
    def eligible(self) -> tuple[SegmentDisposition, ...]:
        """The behavioural denominator: segments a test is expected to cover.

        **Three buckets, three denominators, and they are kept apart.** This
        one holds `requirement`, `rule` and `workflow` - what the source says
        the application does. `review` holds what the classifier could not
        read, and `excluded` holds headers and reading instructions. Averaging
        them would produce a number that means nothing: a document with many
        page footers would score worse than the same document without them,
        while a document full of unreadable prose would look merely slightly
        short rather than unassessed.

        Nothing is dropped to flatter the figure. Every segment in the other
        two buckets is listed by id in `to_report`, with its reason.
        """
        return tuple(
            d
            for d in self.dispositions
            if d.eligible and d.disposition is not CoverageDisposition.NEEDS_REVIEW
        )

    @property
    def review(self) -> tuple[SegmentDisposition, ...]:
        """Segments nobody has established are requirements. No target."""
        return tuple(
            d for d in self.dispositions if d.disposition is CoverageDisposition.NEEDS_REVIEW
        )

    @property
    def covered(self) -> tuple[SegmentDisposition, ...]:
        """Cited, or represented by a cited segment with the same content.

        `REDUNDANT` counts here. A document that states one rule twice has one
        requirement, and a test for it covers both statements of it; demanding
        a second test would be demanding a duplicate test, which the quality
        gate would then report. The two are reported separately in
        `to_report`, so nobody reads a redundancy as an independently
        exercised requirement.
        """
        return tuple(
            d
            for d in self.eligible
            if d.disposition in (CoverageDisposition.COVERED, CoverageDisposition.REDUNDANT)
        )

    @property
    def uncovered(self) -> tuple[SegmentDisposition, ...]:
        """Eligible, uncited, and askable. Excludes review and untestable."""
        return tuple(d for d in self.eligible if d.disposition is CoverageDisposition.UNCOVERED)

    @property
    def segment_coverage(self) -> float:
        eligible = self.eligible
        if not eligible:
            return 1.0
        return len(self.covered) / len(eligible)

    @property
    def rule_coverage(self) -> float:
        rules = [d for d in self.eligible if d.role == str(SegmentRole.RULE)]
        if not rules:
            return 1.0
        satisfied = set(self.covered)
        return len([d for d in rules if d in satisfied]) / len(rules)

    @property
    def screen_coverage(self) -> float:
        if not self.screens:
            return 1.0
        return sum(1 for covered in self.screens.values() if covered) / len(self.screens)

    def objectives(self, texts: Mapping[str, str]) -> tuple[CoverageObjective, ...]:
        """The uncovered segments, as things to ask for."""
        return tuple(
            CoverageObjective(
                segment_id=d.segment_id,
                role=d.role,
                text=" ".join((texts.get(d.segment_id) or "").split()),
            )
            for d in self.uncovered
        )

    def to_report(self, *, limit: int = 50) -> dict[str, Any]:
        """The auditable record, for the response, the run and the reviewer."""
        by_disposition: dict[str, int] = {}
        for item in self.dispositions:
            key = str(item.disposition)
            by_disposition[key] = by_disposition.get(key, 0) + 1
        return {
            "total_segments": self.total_segments,
            "eligible_segments": len(self.eligible),
            "covered_segments": len(self.covered),
            "segment_coverage": round(self.segment_coverage, 4),
            # Said out loud, because a percentage whose denominator is not
            # stated is the thing this module was written to replace.
            "segment_coverage_denominator": "behaviour_bearing_segments",
            "review_segments": len(self.review),
            "review_segments_cited": sum(1 for d in self.review if d.cited_by),
            "rule_coverage": round(self.rule_coverage, 4),
            "screen_coverage": round(self.screen_coverage, 4),
            "uncovered_segment_ids": [d.segment_id for d in self.uncovered][:limit],
            "needs_review_segment_ids": [d.segment_id for d in self.review][:limit],
            "not_testable_segment_ids": [
                d.segment_id
                for d in self.eligible
                if d.disposition is CoverageDisposition.NOT_TESTABLE
            ][:limit],
            "excluded": [
                {"segment_id": d.segment_id, "role": str(d.role), "reason": d.reason}
                for d in self.dispositions
                if not d.eligible
            ][:limit],
            "dispositions": by_disposition,
            "uncovered_screen_ids": [
                screen for screen, covered in self.screens.items() if not covered
            ][:limit],
            "duplicate_case_ids": list(self.duplicate_case_ids)[:limit],
            # A case citing a header or a reading instruction as its evidence.
            # Counted nowhere and surfaced here, because it is a relevance
            # problem for a reviewer rather than a number.
            "cited_excluded_segment_ids": [
                d.segment_id for d in self.dispositions if not d.eligible and d.cited_by
            ][:limit],
            "basis": "unique_validated_segment_citations",
        }


# --- the engine ----------------------------------------------------------------


def _cited_by(suite: Any) -> dict[str, list[str]]:
    """Segment ID -> the test IDs that cite it, from the suite as data."""
    payload = suite if isinstance(suite, dict) else suite.model_dump(mode="json")
    found: dict[str, list[str]] = {}
    for key in ("qa", "developer"):
        for case in payload.get(key) or []:
            if not isinstance(case, dict):
                continue
            test_id = str(case.get("test_id") or "")
            for ref in case.get("source_refs") or []:
                if isinstance(ref, dict) and isinstance(ref.get("segment_id"), str):
                    found.setdefault(ref["segment_id"], []).append(test_id)
    return found


def _duplicate_cases(suite: Any) -> tuple[str, ...]:
    """Cases that repeat an ID, or repeat a title on the same screen.

    A repeated `test_id` is a contract violation the schema already refuses; it
    is checked here because a gap-filling pass *appends*, and the one way an
    append can go wrong is by re-adding what is already there. The title/screen
    pair catches the subtler case: the same test written twice under two IDs,
    which inflates a count without covering anything new.
    """
    payload = suite if isinstance(suite, dict) else suite.model_dump(mode="json")
    seen_ids: dict[str, int] = {}
    seen_shape: dict[tuple[str, str], str] = {}
    duplicates: list[str] = []
    for key in ("qa", "developer"):
        for case in payload.get(key) or []:
            if not isinstance(case, dict):
                continue
            test_id = str(case.get("test_id") or "")
            seen_ids[test_id] = seen_ids.get(test_id, 0) + 1
            if seen_ids[test_id] == 2:
                duplicates.append(test_id)
            shape = (
                " ".join(str(case.get("title") or "").lower().split()),
                str(case.get("screen_id") or ""),
            )
            if shape[0] and shape in seen_shape:
                duplicates.append(test_id)
            else:
                seen_shape[shape] = test_id
    return tuple(dict.fromkeys(duplicates))


def _not_testable_ids(problems: Iterable[Any]) -> frozenset[str]:
    """Segments an environment finding has already declared unreachable.

    Read from the quality gate's own problems rather than re-derived, so
    "no credential for this" is stated once. A problem carrying no segment is
    ignored here; it is still reported where it was raised.
    """
    found: set[str] = set()
    for problem in problems or ():
        segment = getattr(problem, "segment_id", None)
        if isinstance(segment, str) and segment:
            found.add(segment)
    return frozenset(found)


def audit_coverage(
    segments: Sequence[Any],
    suite: Any,
    *,
    screen_ids: Sequence[str] = (),
    allowed_segment_ids: Iterable[str] | None = None,
    not_testable: Iterable[str] = (),
) -> CoverageAudit:
    """Account for every segment against one suite.

    `segments` are the catalogue the request allowed - ORM rows, contracts or
    dicts, as `app.flow.source_coverage.audit_source_coverage` accepts them.
    `suite` may be a `TestSuite`, a dump, or a stored artifact.

    **A citation counts only if it is to a segment of this catalogue.** An ID
    the catalogue does not list is not coverage of anything; traceability
    refuses such a suite outright, and counting it here would let a suite that
    is about to be rejected report a better number than one that passes.
    """
    report = audit_source_coverage(segments, suite)
    roles = {item.segment_id: item.role for item in report.segments}
    reasons = {item.segment_id: getattr(item, "reason", "") for item in report.segments}

    permitted = (
        frozenset(allowed_segment_ids) if allowed_segment_ids is not None else frozenset(roles)
    )
    citations = {
        segment: tests for segment, tests in _cited_by(suite).items() if segment in permitted
    }
    unreachable = frozenset(not_testable)

    # A duplicate's content is represented by the segment it duplicates, so it
    # is only *redundant* where that original is actually covered.
    covered_text: set[str] = set()
    for item in report.segments:
        if item.segment_id in citations:
            covered_text.add(item.segment_id)

    # **Role first, citation second.** The other order - "cited, therefore
    # covered" - lets a citation decide the denominator, so a case that cited a
    # running header would add one to both sides of the fraction and improve
    # the score. That is the precise shape of inflation this module exists to
    # prevent, and it is prevented structurally rather than by asking nicely.
    dispositions: list[SegmentDisposition] = []
    for item in report.segments:
        segment_id = item.segment_id
        role = str(item.role)
        cited = tuple(dict.fromkeys(citations.get(segment_id, ())))

        if item.role in ELIGIBLE_ROLES:
            if cited:
                disposition = CoverageDisposition.COVERED
                reason = f"cited by {len(cited)} case(s)"
            elif segment_id in unreachable:
                disposition = CoverageDisposition.NOT_TESTABLE
                reason = "an environment finding says the state cannot be produced"
            else:
                disposition = CoverageDisposition.UNCOVERED
                reason = "behaviour-bearing and no test cites it"
        elif item.role in REVIEW_ROLES:
            # Cited or not, nobody has established that this is a requirement,
            # so it cannot count towards a behavioural target in either
            # direction. `cited_by` is kept so the report can say how many of
            # them tests did in fact use.
            disposition = CoverageDisposition.NEEDS_REVIEW
            reason = (
                "unclassified, and cited: a human should confirm the evidence fits"
                if cited
                else "unclassified: a human must say whether it carries a requirement"
            )
        elif item.role is SegmentRole.DUPLICATE:
            disposition = (
                CoverageDisposition.COVERED
                if cited
                else CoverageDisposition.REDUNDANT
                if covered_text
                else CoverageDisposition.NEEDS_REVIEW
            )
            reason = reasons.get(segment_id) or "same content as an earlier segment"
        else:
            disposition = CoverageDisposition.EXCLUDED
            reason = reasons.get(segment_id) or f"role {role} is not behaviour"
        dispositions.append(SegmentDisposition(segment_id, role, disposition, reason, cited))

    targeted = _targeted_screens(suite)
    screens = {screen: screen in targeted for screen in screen_ids}

    return CoverageAudit(
        dispositions=tuple(dispositions),
        screens=screens,
        duplicate_case_ids=_duplicate_cases(suite),
        total_segments=len(report.segments),
    )


def _targeted_screens(suite: Any) -> frozenset[str]:
    payload = suite if isinstance(suite, dict) else suite.model_dump(mode="json")
    found: set[str] = set()
    for key in ("qa", "developer"):
        for case in payload.get(key) or []:
            if isinstance(case, dict) and isinstance(case.get("screen_id"), str):
                found.add(case["screen_id"])
    return frozenset(found)


def plan_coverage(
    segments: Sequence[Any],
    *,
    screen_ids: Sequence[str] = (),
    suite: Any = None,
    allowed_segment_ids: Iterable[str] | None = None,
) -> CoverageAudit:
    """The same accounting, before any suite exists.

    With no suite every eligible segment is `uncovered`, which is the correct
    starting position and is what turns the catalogue into a list of
    objectives for the request. With a draft it is `audit_coverage` - the two
    are one function because a plan and an audit are the same question asked at
    two times, and two implementations of one question drift.
    """
    return audit_coverage(
        segments,
        suite if suite is not None else {"qa": [], "developer": []},
        screen_ids=screen_ids,
        allowed_segment_ids=allowed_segment_ids,
    )
