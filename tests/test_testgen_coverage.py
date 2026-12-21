"""How much eligible evidence a suite covers, and what is done about the rest.

**The measurement this is written from.** A live 110-case suite over an
89-segment catalogue was reported as 74.2% covered. Classifying the catalogue
by what each segment *is* gave two different and more useful facts: the
denominator was wrong — six running headers and a reading instruction can
never honestly be cited — and underneath it eight behaviour-bearing segments
really were missed, among them a duplicate-submission rule and a field
validation. Nothing planned coverage before generating or audited it after, so
nobody could have known either.

    before this module    66 of 89 raw      = 74.2%, meaning unclear
    after                 53 of 61 eligible = 86.9%, 8 named misses

These tests pin the arithmetic, the eligibility rules, the dispositions, the
bounded gap-filling pass and - most importantly - the several ways a coverage
number could be made to look better than the suite deserves. Every one of
those is a test here, because a metric that can be gamed is worse than none.

Offline: synthetic catalogues and `FakeProvider`. No provider is called.
"""

from typing import Any

import pytest
from sqlalchemy.orm import Session

from app.config import Settings
from app.schemas.source import SourceSegment
from app.schemas.testing import TestSuite
from app.testgen.coverage import (
    CoverageDisposition,
    CoveragePolicy,
    audit_coverage,
    plan_coverage,
)
from app.testgen.service import (
    COVERAGE_PURPOSE,
    PURPOSE,
    TestGenerationService,
    merge_additional_cases,
)
from tests.fakes import FakeProvider
from tests.testgen_fixtures import (
    FIXTURE_SCREEN_IDS,
    qa_cases_for_screen,
    seed_approved,
    valid_suite_payload,
)

# --- synthetic catalogues ------------------------------------------------------
#
# Generic by construction: roles come from ordinary document structure, so the
# texts below are shaped like a specification and name no product.

RULE = "The system must reject an order whose declared value exceeds the limit."
REQUIREMENT = "The summary screen shows the total, the tax and the delivery date."
WORKFLOW = "1. Open the booking screen. 2. Select a slot. 3. Confirm the booking."
HEADER = "Specification v2.1 Page 4"
#: Prose the classifier cannot place: no modal verb, no step, no screen.
UNCLEAR = "Pricing tiers vary by region and season for partner accounts."
READING = "Treat only statements in this document as source facts; do not invent."


def segment(index: int, text: str) -> SourceSegment:
    return SourceSegment(
        segment_id=f"seg_cov123_{index:04d}",
        text=text,
        source_type="pdf",
        ordinal=index,
    )


def catalogue(*texts: str) -> list[SourceSegment]:
    return [segment(i, t) for i, t in enumerate(texts)]


def case(
    test_id: str, *segment_ids: str, screen: str = "summary", title: str = ""
) -> dict[str, Any]:
    return {
        "test_id": test_id,
        "title": title or f"Case {test_id}",
        "objective": "Verifies the documented behaviour",
        "category": "functional",
        "priority": "medium",
        "screen_id": screen,
        "steps": [{"action": "Open the screen"}],
        "expected_result": "The documented outcome is shown",
        "assertions": [{"assertion": "the outcome is shown", "verification_method": "ui text"}],
        "risk": None,
        "application_area": "orders",
        "test_level": "UI",
        "behavior_support": "explicit",
        "source_refs": [{"segment_id": s, "confidence": "explicit"} for s in segment_ids],
    }


def suite_of(*cases: dict[str, Any]) -> dict[str, Any]:
    return {"qa": list(cases), "developer": []}


def ids(dispositions: Any) -> set[str]:
    return {d.segment_id for d in dispositions}


# --- 1. the arithmetic ---------------------------------------------------------


def test_coverage_counts_unique_segments_not_citations() -> None:
    """Ten cases citing one rule is one segment covered."""
    segments = catalogue(RULE, REQUIREMENT, WORKFLOW)
    many = suite_of(*[case(f"QA-{i:03d}", segments[0].segment_id) for i in range(10)])

    audit = audit_coverage(segments, many)

    assert len(audit.covered) == 1, "ten citations of one segment is one segment"
    assert audit.segment_coverage == pytest.approx(1 / 3)


def test_the_denominator_is_behaviour_bearing_segments_only() -> None:
    """A header and a reading instruction are not coverage opportunities."""
    segments = catalogue(RULE, REQUIREMENT, HEADER, READING)
    audit = audit_coverage(
        segments, suite_of(case("QA-001", segments[0].segment_id, segments[1].segment_id))
    )

    assert len(audit.eligible) == 2, "two behaviour-bearing segments"
    assert audit.segment_coverage == 1.0
    excluded = {d.segment_id for d in audit.dispositions if not d.eligible}
    assert len(excluded) == 2
    assert all(d.reason for d in audit.dispositions if not d.eligible), "and each says why"


def test_citing_an_excluded_segment_cannot_improve_the_score() -> None:
    """The inflation this is built to prevent: coverage by citing a footer."""
    segments = catalogue(RULE, REQUIREMENT, HEADER)
    honest = audit_coverage(segments, suite_of(case("QA-001", segments[0].segment_id)))
    padded = audit_coverage(
        segments,
        suite_of(case("QA-001", segments[0].segment_id, segments[2].segment_id)),
    )

    assert padded.segment_coverage == honest.segment_coverage
    assert len(padded.eligible) == len(honest.eligible), "the denominator did not move"
    assert padded.to_report()["cited_excluded_segment_ids"] == [segments[2].segment_id]


def test_a_citation_outside_the_catalogue_counts_for_nothing() -> None:
    segments = catalogue(RULE, REQUIREMENT)
    audit = audit_coverage(
        segments,
        suite_of(case("QA-001", "seg_other0_0001")),
        allowed_segment_ids={s.segment_id for s in segments},
    )

    assert audit.segment_coverage == 0.0
    assert len(audit.uncovered) == 2


def test_every_segment_gets_exactly_one_disposition() -> None:
    segments = catalogue(RULE, REQUIREMENT, WORKFLOW, HEADER, READING, RULE)
    audit = audit_coverage(segments, suite_of(case("QA-001", segments[0].segment_id)))

    assert len(audit.dispositions) == len(segments)
    assert len({d.segment_id for d in audit.dispositions}) == len(segments)
    assert all(isinstance(d.disposition, CoverageDisposition) for d in audit.dispositions)
    assert all(d.reason for d in audit.dispositions), "and a reason for each"


def test_repeated_evidence_is_redundant_rather_than_uncovered() -> None:
    """The same sentence twice is one requirement, not two misses."""
    segments = catalogue(RULE, RULE)
    audit = audit_coverage(segments, suite_of(case("QA-001", segments[0].segment_id)))

    dispositions = {d.segment_id: d.disposition for d in audit.dispositions}
    assert dispositions[segments[0].segment_id] is CoverageDisposition.COVERED
    assert dispositions[segments[1].segment_id] is CoverageDisposition.REDUNDANT
    assert audit.segment_coverage == 1.0, "duplicated evidence is not a gap"


def test_unclassified_segments_are_reported_for_review_not_scored() -> None:
    """Neither counted against the target nor silently dropped."""
    segments = catalogue(RULE, UNCLEAR)
    audit = audit_coverage(segments, suite_of(case("QA-001", segments[0].segment_id)))

    report = audit.to_report()
    assert audit.segment_coverage == 1.0
    assert report["review_segments"] == 1
    assert segments[1].segment_id in report["needs_review_segment_ids"]


def test_an_environment_gap_is_not_counted_as_an_untested_requirement() -> None:
    segments = catalogue(RULE, REQUIREMENT)
    audit = audit_coverage(
        segments,
        suite_of(case("QA-001", segments[0].segment_id)),
        not_testable={segments[1].segment_id},
    )

    dispositions = {d.segment_id: d.disposition for d in audit.dispositions}
    assert dispositions[segments[1].segment_id] is CoverageDisposition.NOT_TESTABLE
    assert audit.uncovered == (), "nothing left to ask for"
    assert segments[1].segment_id in audit.to_report()["not_testable_segment_ids"]


def test_rule_and_screen_coverage_are_their_own_measures() -> None:
    segments = catalogue(RULE, REQUIREMENT)
    audit = audit_coverage(
        segments,
        suite_of(case("QA-001", segments[1].segment_id, screen="summary")),
        screen_ids=["summary", "checkout"],
    )

    assert audit.rule_coverage == 0.0, "the one rule is uncited"
    assert audit.screen_coverage == 0.5
    assert audit.segment_coverage == 0.5
    assert audit.to_report()["uncovered_screen_ids"] == ["checkout"]


def test_duplicate_cases_are_reported() -> None:
    segments = catalogue(RULE)
    duplicated = suite_of(
        case("QA-001", segments[0].segment_id, title="Rejects an over-limit order"),
        case("QA-002", segments[0].segment_id, title="Rejects an over-limit order"),
    )

    audit = audit_coverage(segments, duplicated)

    assert "QA-002" in audit.duplicate_case_ids


# --- 2. the plan ----------------------------------------------------------------


def test_a_plan_with_no_suite_marks_every_eligible_segment_uncovered() -> None:
    segments = catalogue(RULE, REQUIREMENT, HEADER)
    plan = plan_coverage(segments)

    assert len(plan.uncovered) == 2
    assert len(plan.eligible) == 2


def test_objectives_carry_the_text_a_test_would_be_written_from() -> None:
    segments = catalogue(RULE, REQUIREMENT)
    plan = plan_coverage(segments)
    texts = {s.segment_id: s.text for s in segments}

    objectives = plan.objectives(texts)

    assert {o.segment_id for o in objectives} == {s.segment_id for s in segments}
    assert any(RULE[:30] in o.text for o in objectives)


# --- 3. the policy ---------------------------------------------------------------


def test_the_policy_comes_from_settings_in_one_place() -> None:
    policy = CoveragePolicy.from_settings(
        Settings(
            _env_file=None,
            testgen_min_segment_coverage=0.5,
            testgen_min_rule_coverage=0.75,
            testgen_max_gap_fill_passes=2,
        )
    )
    assert policy.min_segment_coverage == 0.5
    assert policy.min_rule_coverage == 0.75
    assert policy.max_gap_fill_passes == 2


def test_the_policy_is_not_met_while_a_rule_is_uncited() -> None:
    segments = catalogue(RULE, REQUIREMENT, WORKFLOW)
    audit = audit_coverage(
        segments,
        suite_of(case("QA-001", segments[1].segment_id, segments[2].segment_id)),
    )

    assert audit.segment_coverage == pytest.approx(2 / 3)
    assert CoveragePolicy().met_by(audit) is False


# --- 4. the merge, which is how a pass adds without losing ------------------------


def test_merging_appends_and_keeps_the_accepted_cases_first() -> None:
    segments = catalogue(RULE, REQUIREMENT)
    accepted = TestSuite.model_validate(suite_of(case("QA-001", segments[0].segment_id)))
    additions = suite_of(case("QA-002", segments[1].segment_id))

    merged, added = merge_additional_cases(accepted, additions)

    assert added == 1
    assert [c.test_id for c in merged.qa] == ["QA-001", "QA-002"]


def test_merging_drops_an_addition_reusing_an_accepted_id() -> None:
    segments = catalogue(RULE, REQUIREMENT)
    accepted = TestSuite.model_validate(suite_of(case("QA-001", segments[0].segment_id)))
    additions = suite_of(case("QA-001", segments[1].segment_id, title="Rewritten"))

    merged, added = merge_additional_cases(accepted, additions)

    assert added == 0
    assert merged.qa[0].title == "Case QA-001", "the accepted case is untouched"


def test_merging_drops_a_restated_case_under_a_new_id() -> None:
    """The shape a count-inflating addition takes when it cannot reuse an ID."""
    segments = catalogue(RULE, REQUIREMENT)
    accepted = TestSuite.model_validate(
        suite_of(case("QA-001", segments[0].segment_id, title="Rejects an over-limit order"))
    )
    additions = suite_of(
        case("QA-900", segments[1].segment_id, title="Rejects an over-limit order")
    )

    merged, added = merge_additional_cases(accepted, additions)

    assert added == 0
    assert len(merged.qa) == 1


def test_merging_nothing_returns_the_accepted_suite_unchanged() -> None:
    segments = catalogue(RULE)
    accepted = TestSuite.model_validate(suite_of(case("QA-001", segments[0].segment_id)))

    merged, added = merge_additional_cases(accepted, {"qa": [], "developer": []})

    assert added == 0
    assert merged is accepted


# --- 5. the bounded pass, end to end ---------------------------------------------


def settings_for(**overrides: Any) -> Settings:
    return Settings(_env_file=None, **overrides)


def service_for(*responses: Any, **overrides: Any) -> TestGenerationService:
    return TestGenerationService(
        provider=FakeProvider(*responses), settings=settings_for(**overrides)
    )


def purposes(service: TestGenerationService) -> list[str]:
    return [getattr(c, "purpose", "") for c in service.provider.calls]  # type: ignore[attr-defined]


def uncovered_case(seeded: Any, segment_id: str) -> dict[str, Any]:
    """One extra QA case citing a segment the fixture suite leaves uncited.

    Built from the fixture's own case generator so it passes the quality and
    executability gates on its own merits — the point of the test is the
    coverage pass, not whether a hand-written case is executable.
    """
    extra = qa_cases_for_screen(seeded, FIXTURE_SCREEN_IDS[0], count=6)[-1]
    extra["test_id"] = "QA-GAP-001"
    extra["title"] = "Covers the remaining documented evidence"
    extra["source_refs"] = [{"segment_id": segment_id, "confidence": "explicit"}]
    return {"qa": [extra], "developer": []}


def test_a_short_suite_triggers_one_bounded_pass_that_adds_cases(
    db_session: Session,
) -> None:
    """The headline: the gap is named, asked for, merged and revalidated."""
    seeded = seed_approved(db_session)
    service = TestGenerationService(provider=None, settings=settings_for())
    scope = service._load_scope(db_session, project_id=seeded.project_id)
    first = audit_coverage(
        [*scope.segment_payloads, *scope.directive_payloads],
        TestSuite.model_validate(valid_suite_payload(seeded)),
        screen_ids=[s.screen_id for s in scope.flow.screens],
        allowed_segment_ids=scope.allowed_segment_ids,
    )
    gap = first.uncovered[0].segment_id

    run = service_for(
        valid_suite_payload(seeded),
        uncovered_case(seeded, gap),
        testgen_max_provider_calls_per_run=2,
        testgen_max_output_tokens_per_run=80_000,
        # Headroom for the appended case: the fixture suite already sits at
        # the per-screen default, and a pass that cannot fit its answer would
        # be testing the size gate rather than the coverage pass.
        testgen_max_qa_cases_per_screen=10,
    )
    response = run.generate(db_session, project_id=seeded.project_id)

    assert purposes(run) == [PURPOSE, COVERAGE_PURPOSE], "one extra call, named"
    coverage = response.source_coverage
    assert coverage["covered_segments"] > first.to_report()["covered_segments"]
    assert gap not in coverage["uncovered_segment_ids"]


def test_the_pass_does_not_run_when_the_policy_is_already_met(
    db_session: Session,
) -> None:
    seeded = seed_approved(db_session)
    run = service_for(
        valid_suite_payload(seeded),
        testgen_min_segment_coverage=0.0,
        testgen_min_rule_coverage=0.0,
        testgen_min_screen_coverage=0.0,
    )

    run.generate(db_session, project_id=seeded.project_id)

    assert purposes(run) == [PURPOSE], "nothing to ask for, so nothing is asked"


def test_the_pass_is_bounded_by_configuration(db_session: Session) -> None:
    """Zero passes means report-only: the audit still runs, no call is made."""
    seeded = seed_approved(db_session)
    run = service_for(valid_suite_payload(seeded), testgen_max_gap_fill_passes=0)

    response = run.generate(db_session, project_id=seeded.project_id)

    assert purposes(run) == [PURPOSE]
    assert response.source_coverage["uncovered_segment_ids"], "still reported"
    assert response.source_coverage["meets_policy"] is False


def test_a_rejected_pass_keeps_the_accepted_suite(db_session: Session) -> None:
    """A pass that cannot improve the suite must not be able to lose it."""
    seeded = seed_approved(db_session)
    broken = {"qa": [{"test_id": "QA-BAD"}], "developer": []}
    run = service_for(
        valid_suite_payload(seeded),
        broken,
        testgen_max_provider_calls_per_run=2,
        testgen_max_output_tokens_per_run=80_000,
    )

    response = run.generate(db_session, project_id=seeded.project_id)

    assert response.test_suite_version.version_no == 1, "the suite was still stored"
    assert response.test_suite_version.qa_count > 0


def test_the_pass_cannot_add_a_duplicate_case(db_session: Session) -> None:
    seeded = seed_approved(db_session)
    payload = valid_suite_payload(seeded)
    run = service_for(
        payload,
        payload,  # the pass answers with the very same cases
        testgen_max_provider_calls_per_run=2,
        testgen_max_output_tokens_per_run=80_000,
    )

    response = run.generate(db_session, project_id=seeded.project_id)

    assert response.test_suite_version.qa_count == len(payload["qa"])
    assert response.source_coverage["duplicate_case_ids"] == []


def test_coverage_is_reported_even_when_the_target_is_missed(
    db_session: Session,
) -> None:
    """Honest reporting is the floor: a short suite says so rather than passing."""
    seeded = seed_approved(db_session)
    run = service_for(valid_suite_payload(seeded), testgen_max_gap_fill_passes=0)

    response = run.generate(db_session, project_id=seeded.project_id)

    coverage = response.source_coverage
    assert coverage["meets_policy"] is False
    assert coverage["segment_coverage"] < 1.0
    assert coverage["basis"] == "unique_validated_segment_citations"
    assert coverage["policy"]["min_segment_coverage"] == 0.9


def test_the_gates_still_run_over_the_merged_suite(db_session: Session) -> None:
    """An appended case is held to the contract the accepted ones passed."""
    seeded = seed_approved(db_session)
    service = TestGenerationService(provider=None, settings=settings_for())
    scope = service._load_scope(db_session, project_id=seeded.project_id)
    gap = (
        audit_coverage(
            [*scope.segment_payloads, *scope.directive_payloads],
            TestSuite.model_validate(valid_suite_payload(seeded)),
            screen_ids=[s.screen_id for s in scope.flow.screens],
            allowed_segment_ids=scope.allowed_segment_ids,
        )
        .uncovered[0]
        .segment_id
    )

    addition = uncovered_case(seeded, gap)
    addition["qa"][0]["screen_id"] = "a-screen-the-flow-does-not-have"
    run = service_for(
        valid_suite_payload(seeded),
        addition,
        testgen_max_provider_calls_per_run=2,
        testgen_max_output_tokens_per_run=80_000,
    )

    response = run.generate(db_session, project_id=seeded.project_id)

    # The pass was refused by the screen gate, so the accepted suite stands.
    assert response.test_suite_version.qa_count == len(valid_suite_payload(seeded)["qa"])


# --- 6. the same engine for every source type --------------------------------------


@pytest.mark.parametrize("source_type", ["pdf", "html", "transcript"])
def test_the_engine_reads_any_supported_source_type(source_type: str) -> None:
    """Coverage is a property of the evidence, not of how it was captured."""
    segments = [
        SourceSegment(segment_id=f"seg_any123_{i:04d}", text=t, source_type=source_type, ordinal=i)
        for i, t in enumerate((RULE, REQUIREMENT, HEADER))
    ]

    audit = audit_coverage(segments, suite_of(case("QA-001", segments[0].segment_id)))

    assert len(audit.eligible) == 2
    assert audit.segment_coverage == 0.5
