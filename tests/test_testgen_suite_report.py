"""The nine report sections, and the endpoint that serves them (§17).

What section 17 asks for is a report; what makes one worth reading is that
every number in it can be checked against an artifact. So each section here is
structured data built from the approved suite, its pinned flow, that flow's
cited segments, the quality gate's advisory findings and the Phase 2
conversion - and these tests check the three properties that keep it honest:

* **nothing is fabricated.** A section with no data says so rather than filling
  itself in: no requirements register means no requirement coverage number, no
  risk means `risk_stated: 0`, and the techniques listed are the ones the
  suite's own categories evidence.
* **nothing is silently truncated.** Section 4 pages, and every response says
  which batch of how many it is and how many cases exist in total.
* **six populations stay apart.** Generated, approved, runner-eligible,
  execution-ready, exploratory and executed are six different questions, and
  the last is zero because nothing in this system has run a case.

Deterministic throughout: a scripted provider for the generation path, and the
stored fixture for the rest. No live calls, no browser.
"""

import json
from pathlib import Path
from typing import Any

import pytest

from app.schemas.flow import Flow
from app.schemas.source import SourceSegment
from app.schemas.testing import TestSuite
from app.testgen.phase2 import convert_suite
from app.testgen.quality import review_warnings
from app.testgen.suite_report import DEFAULT_BATCH_SIZE, build_suite_report

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "phase2_reported_suite"


def _load(name: str) -> Any:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def stored() -> tuple[TestSuite, Flow, list[SourceSegment]]:
    return (
        TestSuite.model_validate(_load("suite.json")),
        Flow.model_validate(_load("flow.json")),
        [SourceSegment.model_validate(row) for row in _load("segments.json")],
    )


def report_for(
    stored: tuple[TestSuite, Flow, list[SourceSegment]], **overrides: Any
) -> dict[str, Any]:
    suite, flow, segments = stored
    # The evidence-aware findings need the text of the segments each case
    # cites - the endpoint passes it, and so must a test that expects section
    # 7 to show them.
    cited = {
        case.test_id: [
            segment.text
            for segment in segments
            if segment.segment_id in {ref.segment_id for ref in case.source_refs}
        ]
        for case in suite.qa
    }
    kwargs: dict[str, Any] = {
        "project_name": "PHASE 2 DEMO",
        "suite_version_no": 1,
        "flow_version_no": 1,
        "approved": True,
        "documents": ["www.demoblaze.com.walkthrough.json"],
        "warnings": review_warnings(suite, cited),
    }
    kwargs.update(overrides)
    return build_suite_report(suite, flow, segments, convert_suite(suite, flow, segments), **kwargs)


# --- the nine sections exist and are built from real data ---------------------


def test_all_nine_sections_are_present_in_order(
    stored: tuple[TestSuite, Flow, list[SourceSegment]],
) -> None:
    report = report_for(stored)

    assert report["sections"] == [
        "scenario_understanding",
        "requirements_and_assumptions",
        "test_design",
        "test_cases",
        "coverage_matrix",
        "duplicate_analysis",
        "unresolved_questions",
        "execution_readiness",
        "final_summary",
    ]
    for section in report["sections"]:
        assert section in report, section


def test_section_one_describes_the_approved_flow_and_its_sources(
    stored: tuple[TestSuite, Flow, list[SourceSegment]],
) -> None:
    """Scenario understanding, from the artifacts rather than from prose."""
    section = report_for(stored)["scenario_understanding"]

    assert section["project"] == "PHASE 2 DEMO"
    assert [screen["screen_id"] for screen in section["screens"]] == [
        "home",
        "prod.html",
        "cart.html",
    ]
    assert sum(screen["elements"] for screen in section["screens"]) == 31
    assert section["cited_segments"] == 27
    assert section["documents"] == ["www.demoblaze.com.walkthrough.json"]


def test_section_two_separates_requirements_from_assumptions(
    stored: tuple[TestSuite, Flow, list[SourceSegment]],
) -> None:
    """§2: explicit requirements, derived conditions, assumptions, exploratory.

    The explicit requirements are the flow's own rules - what a reviewer
    signed off - and the assumptions are the citations a case marked
    `inferred`, with the reason it gave. Neither is narrative.
    """
    section = report_for(stored)["requirements_and_assumptions"]

    assert len(section["explicit_requirements"]) == 3
    for requirement in section["explicit_requirements"]:
        assert requirement["rule_id"] and requirement["source_refs"]
    assert section["assumptions"], "the stored suite has inferred citations"
    for assumption in section["assumptions"]:
        assert assumption["test_id"] and assumption["segment_id"]
    assert section["requirement_references_cited"] == [], "none of these cases names one"


def test_section_three_reports_what_the_suite_claims_not_what_it_should(
    stored: tuple[TestSuite, Flow, list[SourceSegment]],
) -> None:
    """A technique is listed because a case evidences it."""
    section = report_for(stored)["test_design"]

    assert section["categories"] == {"business_rule": 2, "positive": 12, "validation": 1}
    assert section["priorities"] == {"critical": 3, "high": 4, "low": 2, "medium": 6}
    assert section["priority_codes"] == {"P0": 3, "P1": 4, "P2": 6, "P3": 2}
    assert section["risk_stated"] == 0, "no case states one, and none is invented"
    assert section["techniques_evidenced"] == [
        "decision table testing",
        "equivalence partitioning",
        "use-case testing",
    ]
    assert "state transition testing" not in section["techniques_evidenced"]


def test_section_five_and_six_are_the_analysis_modules_own_output(
    stored: tuple[TestSuite, Flow, list[SourceSegment]],
) -> None:
    """Composed, not duplicated: the report does not recompute coverage."""
    report = report_for(stored)

    coverage = report["coverage_matrix"]["summary"]["requirement_coverage"]
    assert coverage["flow_screens"] == 100.0
    assert coverage["source_segments"] == 63.0
    assert report["duplicate_analysis"]["pairs_compared"] == 105
    assert report["duplicate_analysis"]["removed"] == 0


def test_section_five_reports_element_coverage_and_what_it_could_not_resolve(
    stored: tuple[TestSuite, Flow, list[SourceSegment]],
) -> None:
    """The coverage counts the report carries are the analysis module's own.

    Element coverage answers two questions separately. `covered` is what the
    suite *tests*; `evidence_linked` is what it is traceable to and has not
    been shown to exercise. The stored suite declares no targets, so its
    coverage comes from evidence specific enough to name one control, and the
    screen observations that list many controls each produce links instead -
    which is why 7 controls are tested and 22 are only cited.
    """
    from app.testgen.analysis import coverage_report

    suite, flow, segments = stored
    section = report_for(stored)["coverage_matrix"]
    elements = next(
        dimension
        for dimension in section["dimensions"]
        if dimension["dimension"] == "flow_elements"
    )

    assert elements["identified_count"] == 31, "the denominator is every control"
    assert elements["covered_count"] == 7
    assert elements["percentage"] == 22.6
    assert len(elements["uncovered"]) == 24
    assert elements["evidence_linked_count"] == 22
    assert elements["unresolved"] == {}, "no case declares an ambiguous target"
    assert "not coverage" in elements["note"]

    # The link is provenance and is preserved, not discarded: every cart
    # control the 17-control screen observation lists is linked to the case
    # that cites it, and none of them is counted as tested.
    assert elements["evidence_linked"]["cart.html/purchase_btn"]
    assert "cart.html/purchase_btn" in elements["uncovered"]

    # Composed, not recomputed: the report carries the analysis verbatim.
    assert elements == coverage_report(suite, flow, segments).by_name("flow_elements").to_dict()


def test_section_seven_collects_every_unresolved_question(
    stored: tuple[TestSuite, Flow, list[SourceSegment]],
) -> None:
    """What the pipeline could not settle, in one place.

    The stored artifact is a real generation, and it is *incomplete* - no QA
    case carries an assertion, an `application_area` or a `test_level`. Those
    findings belong here, which is what section 7 is for: a reviewer opening
    this suite needs to see that its outcomes have nothing checking them. The
    two `lost_exact_text` findings are the evidence-aware ones and are still
    reported alongside.
    """
    section = report_for(stored)["unresolved_questions"]

    kinds = [w["kind"] for w in section["quality_warnings"]]
    assert kinds.count("lost_exact_text") == 2
    assert "missing_assertions" in kinds, "the outcomes nothing verifies"
    assert {"thin_application_area", "thin_test_level"} <= set(kinds)
    assert section["conversion_gaps"], "the cases that cannot run as written"
    assert section["unresolved_assertions"], "and the outcomes nothing can check"
    assert {d["dimension"] for d in section["blocked_coverage_dimensions"]} >= {
        "requirement_register",
        "user_roles",
        "security_risks",
    }
    assert section["expansion_plan"]["stop_reason"] == "gaps_documented"
    # Every control the suite is only *linked* to is now named here as a gap
    # instead of being counted as covered: 34 targets rather than 12.
    assert section["expansion_plan"]["target_count"] == 34


def test_section_eight_is_phase_twos_readiness_not_a_result(
    stored: tuple[TestSuite, Flow, list[SourceSegment]],
) -> None:
    section = report_for(stored)["execution_readiness"]

    assert {name: len(ids) for name, ids in section["by_readiness"].items()} == {
        "execution_ready": 3,
        "exploratory": 7,
        "needs_information": 3,
        "manual_only": 2,
    }
    assert len(section["export_tiers"]["execution_ready"]) == 3
    assert len(section["export_tiers"]["with_exploratory"]) == 10
    assert section["needs_locator_discovery"] == [
        "QA-CART-001",
        "QA-HOME-001",
        "QA-HOME-002",
    ]
    assert section["manual_only"] == ["QA-PROD-002", "QA-PROD-004"]


def test_section_nine_keeps_six_populations_apart(
    stored: tuple[TestSuite, Flow, list[SourceSegment]],
) -> None:
    """The distinction the whole report exists to preserve."""
    summary = report_for(stored)["final_summary"]

    assert summary["populations"] == {
        "generated": 15,
        "approved": 15,
        "runner_eligible": 10,
        "execution_ready": 3,
        "exploratory": 7,
        "executed": 0,
    }
    assert summary["execution_status"] == {"NOT_RUN": 15}
    assert summary["known_gaps"] == 34, "the untested controls count as gaps"
    assert summary["developer_cases"] == 2
    assert summary["conversion"] == {"converted": 3, "partial": 9, "unconvertible": 3}


def test_an_unapproved_suite_is_counted_as_generated_only(
    stored: tuple[TestSuite, Flow, list[SourceSegment]],
) -> None:
    """Generated and approved are not the same number in general."""
    summary = report_for(stored, approved=False)["final_summary"]

    assert summary["populations"]["generated"] == 15
    assert summary["populations"]["approved"] == 0


def test_no_section_claims_complete_coverage_or_execution(
    stored: tuple[TestSuite, Flow, list[SourceSegment]],
) -> None:
    """§13 and §14: never claim coverage or a pass without evidence.

    Checked against the data rather than the prose - the summary's own note
    says no claim of complete coverage is made, and a substring search cannot
    tell that from the claim itself.
    """
    report = report_for(stored)

    # No percentage anywhere for a dimension nothing enumerates.
    for dimension in report["coverage_matrix"]["dimensions"]:
        if not dimension["denominator_known"]:
            assert dimension["percentage"] is None, dimension["dimension"]

    # Nothing has run, and every count that could imply otherwise is zero.
    assert report["final_summary"]["populations"]["executed"] == 0
    assert report["coverage_matrix"]["summary"]["execution_coverage"]["executed"] == 0
    assert set(report["final_summary"]["execution_status"]) == {"NOT_RUN"}
    for case in report["test_cases"]["cases"]:
        assert case["status"] == "NOT_RUN"

    # And the gaps are reported rather than absent.
    assert report["final_summary"]["known_gaps"] > 0
    assert report["unresolved_questions"]["blocked_coverage_dimensions"]


def test_section_seven_is_empty_of_evidence_aware_findings_without_evidence(
    stored: tuple[TestSuite, Flow, list[SourceSegment]],
) -> None:
    """A check that needs the source and is given none does not guess.

    The caller supplies the quality findings, because only the caller knows
    whether it has the segments to judge them against. Given none, section 7
    reports none - and says nothing it cannot support.
    """
    suite, flow, segments = stored

    report = build_suite_report(
        suite,
        flow,
        segments,
        convert_suite(suite, flow, segments),
        project_name="x",
        suite_version_no=1,
        flow_version_no=1,
        approved=True,
    )

    # No evidence was supplied, so no evidence-aware finding is reported.
    kinds = {w["kind"] for w in report["unresolved_questions"]["quality_warnings"]}
    assert "lost_exact_text" not in kinds, "it cannot be judged without the source"
    # The findings that need no evidence are still there - the completeness
    # ones among them, which are decidable from the case alone.
    assert report["unresolved_questions"]["conversion_gaps"]
    assert "missing_assertions" in kinds


# --- section 4 pages, and never truncates silently ---------------------------


@pytest.mark.parametrize(
    ("batch", "size", "expected"), [(1, 10, 10), (2, 10, 5), (1, 50, 15), (1, 1, 1)]
)
def test_section_four_pages_without_dropping_anything(
    stored: tuple[TestSuite, Flow, list[SourceSegment]],
    batch: int,
    size: int,
    expected: int,
) -> None:
    section = report_for(stored, batch=batch, batch_size=size)["test_cases"]

    assert section["total"] == 15
    assert section["cases_in_batch"] == expected == len(section["cases"])
    assert section["batch"] == batch
    assert section["batch_count"] == -(-15 // size)
    assert section["truncated"] is False


def test_every_case_appears_in_exactly_one_batch(
    stored: tuple[TestSuite, Flow, list[SourceSegment]],
) -> None:
    """The property that makes paging safe."""
    seen: list[str] = []
    for batch in (1, 2, 3):
        section = report_for(stored, batch=batch, batch_size=6)["test_cases"]
        seen.extend(case["test_id"] for case in section["cases"])

    suite, _, _ = stored
    assert seen == [case.test_id for case in suite.qa]
    assert len(seen) == len(set(seen)) == 15


def test_a_batch_beyond_the_last_is_clamped_rather_than_empty(
    stored: tuple[TestSuite, Flow, list[SourceSegment]],
) -> None:
    """An out-of-range page returns the last one and says so, not nothing."""
    section = report_for(stored, batch=99, batch_size=10)["test_cases"]

    assert section["batch"] == section["batch_count"] == 2
    assert section["cases_in_batch"] == 5


def test_the_other_sections_describe_the_whole_suite_whatever_the_batch(
    stored: tuple[TestSuite, Flow, list[SourceSegment]],
) -> None:
    """A coverage matrix for a tenth of a suite would mislead."""
    first = report_for(stored, batch=1, batch_size=5)
    second = report_for(stored, batch=3, batch_size=5)

    for section in ("coverage_matrix", "duplicate_analysis", "final_summary"):
        assert first[section] == second[section], section


def test_the_report_is_deterministic(stored: tuple[TestSuite, Flow, list[SourceSegment]]) -> None:
    assert json.dumps(report_for(stored), sort_keys=True) == json.dumps(
        report_for(stored), sort_keys=True
    )


def test_an_empty_qa_suite_reports_zeroes_rather_than_failing() -> None:
    """A developer-only suite is a legitimate shape at this stage."""
    suite = TestSuite.model_validate(
        {
            "qa": [],
            "developer": [
                {
                    "test_id": "UT-001",
                    "title": "validates an email",
                    "component": "auth",
                    "function_under_test": "validate_email",
                    "framework": "pytest",
                    "assertions": ["rejects a malformed address"],
                    "source_refs": [{"segment_id": "seg_a1b2c3_0001", "confidence": "explicit"}],
                }
            ],
        }
    )
    flow = Flow.model_validate(
        {
            "schema_version": 1,
            "name": "Demo",
            "source_refs": [{"segment_id": "seg_a1b2c3_0001", "confidence": "explicit"}],
            "screens": [
                {
                    "screen_id": "login",
                    "name": "Login",
                    "source_refs": [{"segment_id": "seg_a1b2c3_0001", "confidence": "explicit"}],
                }
            ],
        }
    )

    report = build_suite_report(
        suite,
        flow,
        [],
        convert_suite(suite, flow, []),
        project_name="Empty",
        suite_version_no=1,
        flow_version_no=1,
        approved=False,
    )

    assert report["test_cases"]["total"] == 0
    assert report["test_cases"]["batch_count"] == 1
    assert report["duplicate_analysis"]["pairs_compared"] == 0
    assert report["final_summary"]["populations"]["generated"] == 0
    assert report["final_summary"]["developer_cases"] == 1
    assert report["coverage_matrix"]["summary"]["requirement_coverage"]["flow_screens"] == 0.0


def test_the_default_batch_size_serves_a_modest_suite_whole(
    stored: tuple[TestSuite, Flow, list[SourceSegment]],
) -> None:
    section = report_for(stored)["test_cases"]

    assert DEFAULT_BATCH_SIZE >= 15
    assert section["batch_count"] == 1 and section["cases_in_batch"] == 15
