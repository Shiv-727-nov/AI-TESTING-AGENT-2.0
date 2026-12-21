"""The completed canonical case: the rest of the fields, and four corrections.

`tests/test_testgen_structured_canonical.py` covers the three fields decided
first - `target`, `assertions`, `status`. This module covers the remainder of
the canonical structure and, more importantly, the **four mappings that were
wrong** and have been corrected:

* `test_type` had been read as the single `category`, which reduced an array to
  one value. A case that is both negative and a boundary case could not say so.
* `test_level` had been read as suite membership. `qa` versus `developer` is
  who runs a case; the level is what it exercises, and a non-UI case needs to
  be able to say that.
* `application_area` had been read as `screen_id`. "Checkout totals" is a
  functionality; `cart.html` is a location. Both exist now, and `screen_id`
  keeps its coverage and traceability duties untouched.
* `test_data` had been read as the step-level field only. The case-level object
  says what the data *is*; a step says what it types.

The rules the fields are held to are the same throughout, and they are what
these tests are really about: a field is filled from evidence or left empty, a
derived value is only ever what the singular form already meant, and no stored
case may claim a result nobody observed.

Deterministic fixtures and a scripted provider. No live calls, no browser.
"""

import json
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy.orm import Session

from app.models.artifact import TestCaseVersion as SuiteVersionRow
from app.schemas.enums import (
    ExecutionStatus,
    FailureClassification,
    Priority,
    QATestCategory,
)
from app.schemas.flow import Flow
from app.schemas.source import SourceSegment
from app.schemas.testing import (
    AutomationAssessment,
    QATestCase,
    RiskAssessment,
    TestDataSpec,
    TestSuite,
)
from app.testgen.phase2 import ExportTier, Readiness, convert_suite
from app.testgen.quality import check_quality
from tests.fakes import FakeProvider
from tests.test_testgen_phase2 import REF, flow_with, suite_with, walkthrough_segments
from tests.testgen_fixtures import Seeded, seed_approved, valid_suite_payload

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "phase2_reported_suite"


@pytest.fixture
def seeded(db_session: Session) -> Seeded:
    return seed_approved(db_session)


def generation_service(provider: FakeProvider) -> Any:
    from app.config import Settings
    from app.testgen.service import TestGenerationService

    return TestGenerationService(
        provider=provider, settings=Settings(_env_file=None, testgen_max_gap_fill_passes=0)
    )


def case_data(**overrides: Any) -> dict[str, Any]:
    """A minimal canonical case: nothing optional set."""
    base: dict[str, Any] = {
        "test_id": "QA-001",
        "title": "signs in",
        "category": "positive",
        "screen_id": "home",
        "steps": [{"action": "Enter the email", "test_data": "user@example.test"}],
        "expected_result": "The user is redirected to /dashboard.html",
        "priority": "high",
        "source_refs": [{"segment_id": REF, "confidence": "explicit"}],
    }
    base.update(overrides)
    return base


# --- 1. the four corrected mappings -------------------------------------------


def test_test_type_is_an_array_and_keeps_every_category() -> None:
    """The correction: one category was a reduction of a list.

    `category` stays as the primary - every gate and the workbook export read
    it - and `test_type` carries the whole set, primary first.
    """
    case = QATestCase.model_validate(case_data(category="negative", test_type=["negative", "edge"]))

    assert case.category is QATestCategory.NEGATIVE
    assert case.test_type == [QATestCategory.NEGATIVE, QATestCategory.EDGE]
    assert case.model_dump(mode="json")["test_type"] == ["negative", "edge"]


def test_a_single_category_case_reads_as_a_one_element_array() -> None:
    """What an older case always meant, made explicit rather than invented."""
    case = QATestCase.model_validate(case_data(category="validation"))

    assert case.test_type == [QATestCategory.VALIDATION]


def test_test_type_may_not_omit_the_primary_category() -> None:
    """A case that disagrees with itself is refused, not quietly reconciled."""
    with pytest.raises(ValueError, match="omits the primary category"):
        QATestCase.model_validate(case_data(category="positive", test_type=["edge"]))


def test_test_level_is_not_suite_membership() -> None:
    """The second correction. Two questions, two fields.

    A case in `qa` is one a tester runs against the application; its *level*
    is what it exercises, and an API-level case belongs in neither of the old
    answers.
    """
    suite = TestSuite.model_validate(
        {
            "qa": [
                case_data(test_level="UI"),
                case_data(test_id="QA-002", test_level="API"),
                case_data(test_id="QA-003"),
            ],
            "developer": [],
        }
    )

    assert [case.test_level for case in suite.qa] == ["UI", "API", None]
    # Membership is unchanged and says nothing about the level.
    assert len(suite.qa) == 3 and suite.developer == []


@pytest.mark.parametrize(
    "level", ["UI", "API", "integration", "system", "performance", "security", "contract"]
)
def test_any_justified_level_is_accepted(level: str) -> None:
    """The list is open: "another justified level" is a level too."""
    assert QATestCase.model_validate(case_data(test_level=level)).test_level == level


def test_application_area_is_independent_of_screen_identity() -> None:
    """The third correction, and both fields keep their own job."""
    case = QATestCase.model_validate(
        case_data(application_area="checkout totals", screen_id="cart.html")
    )

    assert case.application_area == "checkout totals"
    assert case.screen_id == "cart.html", "coverage and traceability are unaffected"
    assert QATestCase.model_validate(case_data()).application_area is None


def test_case_level_and_step_level_test_data_both_survive() -> None:
    """The fourth correction: neither overwrites the other.

    The case says what its data is; the step says what it types. A reader of
    one does not lose the other.
    """
    case = QATestCase.model_validate(
        case_data(
            test_data={
                "description": "a registered user and a valid card",
                "values": {"email": "user@example.test"},
                "secret_references": ["pw-fixture-1"],
            },
            steps=[
                {"action": "Enter the email", "test_data": "user@example.test"},
                {"action": "Enter the password", "test_data": "pw-fixture-1"},
            ],
        )
    )

    assert isinstance(case.test_data, TestDataSpec)
    assert case.test_data.description.startswith("a registered user")
    assert case.test_data.values == {"email": "user@example.test"}
    assert case.test_data.secret_references == ["pw-fixture-1"]
    assert [step.test_data for step in case.steps] == [
        "user@example.test",
        "pw-fixture-1",
    ]


def test_a_secret_is_referenced_rather_than_stored() -> None:
    """The field exists so a value does not have to be in the artifact."""
    spec = TestDataSpec.model_validate(
        {"description": "a locked account", "secret_references": ["vault://pw/locked"]}
    )

    assert spec.values == {}
    assert spec.secret_references == ["vault://pw/locked"]


# --- 2. expected results, plural ----------------------------------------------


def test_multiple_expected_results_are_preserved() -> None:
    case = QATestCase.model_validate(
        case_data(
            expected_result="The user is redirected to /dashboard.html",
            expected_results=[
                "The user is redirected to /dashboard.html",
                "The session cookie is set",
            ],
        )
    )

    assert len(case.expected_results) == 2


def test_an_older_single_outcome_reads_as_a_one_element_list() -> None:
    """Legacy compatibility, without translating the artifact."""
    case = QATestCase.model_validate(case_data())

    assert case.expected_results == ["The user is redirected to /dashboard.html"]
    assert case.expected_results[0] == case.expected_result


def test_the_two_outcome_fields_may_not_disagree() -> None:
    with pytest.raises(ValueError, match="expected_results\\[0\\] must be"):
        QATestCase.model_validate(case_data(expected_results=["something else"]))


def test_phase_two_checks_every_outcome_a_case_states() -> None:
    """The consumption that the plural form exists for.

    Two grounded outcomes become two runner assertions; prose could only have
    been read once.
    """
    report = convert_suite(
        suite_with(
            case_data(
                steps=[{"action": "Click the Log in button"}],
                expected_result="The user is redirected to /dashboard.html",
                expected_results=[
                    "The user is redirected to /dashboard.html",
                    "The page shows 'Welcome back'",
                ],
            )
        ),
        flow_with("home", screen_refs=[REF]),
        walkthrough_segments(),
    )

    assert [expectation.to_dict() for expectation in report.cases[0].expected] == [
        {"type": "url_contains", "value": "/dashboard.html"},
        {"type": "text_contains", "value": "Welcome back"},
    ]
    assert report.outcomes[0].readiness is Readiness.EXECUTION_READY


# --- 3. step numbering --------------------------------------------------------


def test_step_numbers_are_derived_from_the_order() -> None:
    case = QATestCase.model_validate(
        case_data(steps=[{"action": "Open the page"}, {"action": "Click Save"}, {"action": "Wait"}])
    )

    assert [step.step_number for step in case.steps] == [1, 2, 3]
    dumped = case.model_dump(mode="json")
    assert [step["step_number"] for step in dumped["steps"]] == [1, 2, 3]


def test_a_declared_step_number_must_agree_with_the_order() -> None:
    """The order is the authority, so the two cannot drift apart."""
    ok = QATestCase.model_validate(
        case_data(
            steps=[
                {"step_number": 1, "action": "Open the page"},
                {"step_number": 2, "action": "Click Save"},
            ]
        )
    )
    assert [step.step_number for step in ok.steps] == [1, 2]

    with pytest.raises(ValueError, match="the order is the authority"):
        QATestCase.model_validate(
            case_data(
                steps=[
                    {"step_number": 2, "action": "Open the page"},
                    {"step_number": 1, "action": "Click Save"},
                ]
            )
        )


def test_numbering_does_not_reorder_the_steps() -> None:
    """Numbering is a label on the sequence, never a re-sort of it."""
    actions = ["Open the page", "Enter the email", "Click Save"]
    case = QATestCase.model_validate(case_data(steps=[{"action": action} for action in actions]))

    assert [step.action for step in case.steps] == actions


# --- 4. risk, automation, evidence, cleanup, tags, notes ----------------------


def test_risk_needs_all_three_parts_or_none() -> None:
    """A rating without a rationale is decoration, so the object requires one."""
    risk = RiskAssessment.model_validate(
        {
            "impact": "no customer can complete a purchase",
            "likelihood": "low",
            "rationale": "segment 5 records the only recorded checkout path",
        }
    )
    assert risk.rationale.startswith("segment 5")

    for partial in (
        {"impact": "high", "likelihood": "low"},
        {"impact": "high", "rationale": "because"},
        {"likelihood": "low", "rationale": "because"},
    ):
        with pytest.raises(ValueError):
            RiskAssessment.model_validate(partial)

    assert QATestCase.model_validate(case_data()).risk is None, "null, not invented"


@pytest.mark.parametrize(
    ("automatable", "notes", "description"),
    [
        (True, "the Log in button is recorded with an accessible name", "automatable"),
        (False, "needs a human to judge whether the layout reads well", "manual"),
        (None, "the Name field has no accessible name; a locator must be found", "discovery"),
        (None, "no tool here can assert that a video played", "capability gap"),
    ],
)
def test_automation_distinguishes_the_four_kinds_of_answer(
    automatable: bool | None, notes: str, description: str
) -> None:
    """Three-valued on purpose, and the note says what stands in the way.

    `None` is the honest default: generation has not looked for a locator, and
    `app.testgen.phase2.readiness` is what answers the question per runner
    against real evidence.
    """
    assessment = AutomationAssessment.model_validate(
        {"automatable": automatable, "automation_notes": notes}
    )

    assert assessment.automatable is automatable, description
    assert assessment.automation_notes == notes


def test_automation_defaults_to_undetermined() -> None:
    assert AutomationAssessment().automatable is None
    assert QATestCase.model_validate(case_data()).automation is None


def test_the_canonical_automation_answer_is_not_the_runner_answer() -> None:
    """They are different questions and neither overwrites the other.

    A case may claim it is automatable while this runner cannot locate its
    target: the canonical claim is preserved and the readiness verdict is still
    the evidence's.
    """
    report = convert_suite(
        suite_with(
            case_data(
                steps=[{"action": "Click the Save button", "target": "Save"}],
                automation={
                    "automatable": True,
                    "suggested_tool": "playwright",
                    "automation_notes": "straightforward",
                },
            )
        ),
        flow_with("home", screen_refs=[REF]),
        walkthrough_segments(),
    )

    outcome = report.outcomes[0]
    assert outcome.readiness is Readiness.NEEDS_INFORMATION, "no Save in the evidence"
    assert outcome.export_tier is None
    # And the claim is untouched: conversion reads, it does not correct.
    assert report.outcomes[0].canonical["automation"]["automatable"] is True


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("evidence_required", ["a screenshot of the receipt"]),
        ("cleanup", ["delete the created order"]),
        ("tags", ["smoke", "checkout"]),
        ("notes", ["the exact wording of the receipt is unverified"]),
    ],
)
def test_the_list_fields_carry_what_the_source_gives(field: str, value: list[str]) -> None:
    case = QATestCase.model_validate(case_data(**{field: value}))

    assert getattr(case, field) == value
    assert getattr(QATestCase.model_validate(case_data()), field) == [], "empty default"


def test_objective_and_requirement_reference_are_null_unless_the_source_names_them() -> None:
    plain = QATestCase.model_validate(case_data())
    assert plain.objective is None
    assert plain.requirement_reference is None

    named = QATestCase.model_validate(
        case_data(
            objective="Verify that a signed-in user reaches the dashboard",
            requirement_reference="REQ-114",
        )
    )
    assert named.requirement_reference == "REQ-114"


# --- 5. execution status, actual result, failure classification ---------------


def test_a_result_may_not_sit_beside_not_run() -> None:
    """The one contradiction this pair can express, and it is refused."""
    with pytest.raises(ValueError, match="has not run has no actual_result"):
        QATestCase.model_validate(case_data(actual_result="it passed"))

    with pytest.raises(ValueError, match="has not run has no actual_result"):
        QATestCase.model_validate(case_data(failure_classification="LOCATOR_ISSUE"))


def test_a_result_is_allowed_only_with_a_status_that_implies_a_run() -> None:
    """What the execution phase would write, once something runs a case."""
    executed = QATestCase.model_validate(
        case_data(
            status="FAILED",
            actual_result="the dashboard did not load",
            failure_classification="PRODUCT_DEFECT",
        )
    )

    assert executed.status is ExecutionStatus.FAILED
    assert executed.actual_result == "the dashboard did not load"
    assert executed.failure_classification is FailureClassification.PRODUCT_DEFECT


def test_failure_classification_is_the_specifications_closed_list() -> None:
    """Section 15's list, and the distinction it exists to draw.

    An automation or locator fault filed as a product defect is the mistake
    this vocabulary prevents, and a free string could not be checked for it.
    """
    assert {member.value for member in FailureClassification} == {
        "PRODUCT_DEFECT",
        "REQUIREMENT_MISMATCH",
        "TEST_DATA_ISSUE",
        "LOCATOR_ISSUE",
        "AUTOMATION_SCRIPT_ISSUE",
        "ENVIRONMENT_ISSUE",
        "DEPENDENCY_FAILURE",
        "TIMING_ISSUE",
        "PERMISSION_ISSUE",
        "CONFIGURATION_ISSUE",
        "INCONCLUSIVE",
    }

    with pytest.raises(ValueError):
        QATestCase.model_validate(
            case_data(
                status="FAILED",
                actual_result="it broke",
                failure_classification="something else",
            )
        )


def test_defaults_are_null_and_not_run() -> None:
    case = QATestCase.model_validate(case_data())

    assert case.status is ExecutionStatus.NOT_RUN
    assert (case.actual_result, case.failure_classification) == (None, None)


# --- 6. priority: one scale, two spellings ------------------------------------


@pytest.mark.parametrize(
    ("code", "level"),
    [
        ("P0", Priority.CRITICAL),
        ("P1", Priority.HIGH),
        ("P2", Priority.MEDIUM),
        ("P3", Priority.LOW),
    ],
)
def test_the_canonical_priority_codes_are_accepted_and_stored_as_levels(
    code: str, level: Priority
) -> None:
    """A mapping, not a second field - and the stored spelling is unchanged."""
    case = QATestCase.model_validate(case_data(priority=code))

    assert case.priority is level
    assert case.model_dump(mode="json")["priority"] == level.value
    assert level.code == code


def test_an_unknown_priority_code_is_still_refused() -> None:
    with pytest.raises(ValueError):
        QATestCase.model_validate(case_data(priority="P9"))


# --- 7. older artifacts, and the whole pipeline -------------------------------


def test_the_stored_suite_still_reads_and_converts_identically() -> None:
    """The regression that matters: the approved artifact is unaffected."""
    suite = TestSuite.model_validate(
        json.loads((FIXTURES / "suite.json").read_text(encoding="utf-8"))
    )
    flow = Flow.model_validate(json.loads((FIXTURES / "flow.json").read_text(encoding="utf-8")))
    segments = [
        SourceSegment.model_validate(row)
        for row in json.loads((FIXTURES / "segments.json").read_text(encoding="utf-8"))
    ]

    for case in suite.qa:
        assert case.test_type == [case.category], "derived, not invented"
        assert case.expected_results == [case.expected_result]
        assert [step.step_number for step in case.steps] == list(range(1, len(case.steps) + 1))
        assert case.risk is None and case.automation is None and case.test_data is None
        assert case.objective is None and case.application_area is None
        assert case.tags == [] and case.notes == []
        assert case.status is ExecutionStatus.NOT_RUN
        assert case.actual_result is None
        assert case.source_refs and case.screen_id, "traceability untouched"

    assert check_quality(suite) == [], "and it is still approvable"

    report = convert_suite(suite, flow, segments)
    assert report.counts() == {"converted": 3, "partial": 9, "unconvertible": 3}
    assert report.readiness_counts() == {
        "execution_ready": 3,
        "exploratory": 7,
        "needs_information": 3,
        "manual_only": 2,
    }
    assert len(report.artifact()) == 3
    assert len(report.artifact(ExportTier.WITH_EXPLORATORY)) == 10


def test_the_report_carries_the_completed_canonical_case() -> None:
    """A diagnostic reader sees the whole case, including the new fields."""
    report = convert_suite(
        suite_with(
            case_data(
                objective="Verify the dashboard is reachable",
                application_area="authentication",
                test_level="UI",
                test_type=["positive", "edge"],
                tags=["smoke"],
                risk={
                    "impact": "nobody can sign in",
                    "likelihood": "low",
                    "rationale": "the recorded path is the only one",
                },
            )
        ),
        flow_with("home", screen_refs=[REF]),
        walkthrough_segments(),
    )

    canonical = report.outcomes[0].canonical
    assert canonical["objective"] == "Verify the dashboard is reachable"
    assert canonical["application_area"] == "authentication"
    assert canonical["test_level"] == "UI"
    assert canonical["test_type"] == ["positive", "edge"]
    assert canonical["risk"]["likelihood"] == "low"
    assert canonical["tags"] == ["smoke"]
    assert canonical["expected_results"] == [case_data()["expected_result"]]
    # And nothing runner-shaped leaks into the canonical echo.
    assert "selector" not in json.dumps(canonical)


def test_a_fully_populated_suite_survives_generation_and_storage(
    db_session: Session, seeded: Seeded
) -> None:
    """End to end: generated, validated, persisted, read back whole."""
    payload = valid_suite_payload(seeded)
    payload["qa"][0].update(
        {
            "objective": "Verify a malformed email is rejected",
            "requirement_reference": "REQ-2",
            "application_area": "sign-in validation",
            "test_type": ["positive", "validation"],
            "test_level": "UI",
            "test_data": {
                "description": "a registered user",
                "values": {"email": "user@example.com"},
                "secret_references": ["pw-fixture"],
            },
            "risk": {
                "impact": "users cannot sign in",
                "likelihood": "medium",
                "rationale": "segment 2 records the validation message",
            },
            "evidence_required": ["a screenshot of the error"],
            "cleanup": ["sign out"],
            "automation": {"automatable": None, "automation_notes": "locator unknown"},
            "tags": ["smoke"],
            "notes": ["the exact copy is unverified"],
        }
    )
    payload["qa"][0]["test_type"] = ["positive", "validation"]
    payload["qa"][0]["category"] = "positive"

    response = generation_service(FakeProvider(payload)).generate(
        db_session, project_id=seeded.project_id
    )

    stored = db_session.get(SuiteVersionRow, response.test_suite_version.id)
    assert stored is not None
    case = TestSuite.model_validate(stored.artifact).qa[0]
    assert case.objective == "Verify a malformed email is rejected"
    assert case.requirement_reference == "REQ-2"
    assert case.application_area == "sign-in validation"
    assert [category.value for category in case.test_type] == ["positive", "validation"]
    assert case.test_level == "UI"
    assert case.test_data is not None and case.test_data.secret_references == ["pw-fixture"]
    assert case.risk is not None and case.risk.likelihood == "medium"
    assert case.evidence_required == ["a screenshot of the error"]
    assert case.cleanup == ["sign out"]
    assert case.automation is not None and case.automation.automatable is None
    assert case.tags == ["smoke"] and case.notes == ["the exact copy is unverified"]
    assert case.status is ExecutionStatus.NOT_RUN
    assert case.source_refs, "and traceability came through with it"


def test_the_prompt_asks_for_the_rest_on_evidence_terms() -> None:
    from app.testgen.prompt import PROMPT_VERSION, SYSTEM_PROMPT

    assert PROMPT_VERSION >= 14, "rule 29 arrived with version 14"
    rule = SYSTEM_PROMPT.split("29. **The rest", 1)[1]
    assert "an empty list or a null is the right answer" in rule
    assert "which is not the screen it starts on" in rule
    assert "never an identifier you mint" in rule
    assert "every" in rule and "`test_level`" in rule
    # v19 reworded this. The rule still refuses an ungrounded risk; it now
    # also says a case may not claim `critical`/`high` without one, and names
    # the honest alternative - lower the priority rather than invent a
    # rationale.
    assert "required on any case marked" in rule
    assert "Mark the case `medium` or `low` instead" in rule
    assert "`secret_references`" in rule
    assert "nothing has run this case" in rule
