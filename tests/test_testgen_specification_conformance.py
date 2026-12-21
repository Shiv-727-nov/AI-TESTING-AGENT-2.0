"""Conformance with the supplied specification, where it is checkable (M5.4).

The 19-section specification was finally supplied in full, and reading it
closed four gaps that the field-name list alone had hidden. Each of these
tests is one of them, written against the section it comes from:

* **§4 / §9 - the category vocabulary.** Nineteen testing categories, and
  `test_type` carries every one that applies. The enum had five values, so a
  security, accessibility, performance or concurrency case could not say what
  it was.
* **§9 / §11 - test-data values.** `values` is a JSON object, and §11 asks for
  numbers, boundaries and malformed structures. A string-only map could hold
  none of them.
* **§9 - a step's `input`.** The specification names the field `input`; every
  artifact here names it `test_data`. Both now validate.
* **§15 - failure classification.** A closed list of eleven causes, which
  exists so that a locator or automation fault is never filed as a product
  defect. A free string could not be checked for that.

Plus §10's locator rule, which forbids resolving an ambiguous target by
picking the first candidate - the one behavioural change this reading
produced in Phase 2.

What is *not* claimed: conformance to the sections this suite cannot check.
§13's coverage analysis, §16's expansion loop and §17's report sections are
behaviours of a generating agent, not properties of the schema or the
converter, and nothing here asserts them.
"""

import json
from typing import Any

import pytest

from app.schemas.enums import (
    ExecutionStatus,
    FailureClassification,
    Priority,
    QATestCategory,
)
from app.schemas.testing import QATestCase, QATestStep, TestDataSpec, TestSuite
from app.testgen.phase2 import ProblemKind, Readiness, convert_suite
from app.testgen.phase2.evidence import EvidenceIndex, LocatorIndex
from tests.test_testgen_phase2 import REF, flow_with, segment, suite_with

#: Section 4's categories, in the specification's own words. The mapping is to
#: the member that *means* that category - three of them already existed under
#: this project's names.
SPECIFICATION_CATEGORIES = {
    "Functional": QATestCategory.FUNCTIONAL,
    "Positive": QATestCategory.POSITIVE,
    "Negative": QATestCategory.NEGATIVE,
    "Input Validation": QATestCategory.VALIDATION,
    "Boundary Value": QATestCategory.EDGE,
    "Decision and Business Rule": QATestCategory.BUSINESS_RULE,
    "State Transition": QATestCategory.STATE_TRANSITION,
    "Integration": QATestCategory.INTEGRATION,
    "UI": QATestCategory.UI,
    "API": QATestCategory.API,
    "Security": QATestCategory.SECURITY,
    "Accessibility": QATestCategory.ACCESSIBILITY,
    "Compatibility": QATestCategory.COMPATIBILITY,
    "Performance": QATestCategory.PERFORMANCE,
    "Reliability and Recovery": QATestCategory.RELIABILITY,
    "Regression": QATestCategory.REGRESSION,
    "Data Integrity": QATestCategory.DATA_INTEGRITY,
    "Concurrency": QATestCategory.CONCURRENCY,
    "Exploratory": QATestCategory.EXPLORATORY,
}


def case_data(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "test_id": "QA-001",
        "title": "signs in",
        "category": "positive",
        "screen_id": "home",
        "steps": [{"action": "Enter the email", "test_data": "user@example.test"}],
        "expected_result": "The user is redirected to /dashboard.html",
        "priority": "P1",
        "source_refs": [{"segment_id": REF, "confidence": "explicit"}],
    }
    base.update(overrides)
    return base


# --- section 4 and 9: the categories a case may claim --------------------------


def test_every_specification_category_is_expressible() -> None:
    """All nineteen, and the labels the specification writes them with."""
    assert len(SPECIFICATION_CATEGORIES) == 19

    for label, member in SPECIFICATION_CATEGORIES.items():
        assert QATestCategory(label) is member, label


def test_a_case_may_claim_several_categories_at_once() -> None:
    """Section 9's example carries two, and §4 expects more where they apply."""
    case = QATestCase.model_validate(
        case_data(
            category="security",
            test_type=["Security", "Negative", "API"],
        )
    )

    assert [member.value for member in case.test_type] == ["security", "negative", "api"]
    assert case.category is QATestCategory.SECURITY


@pytest.mark.parametrize(
    ("label", "member"), list(SPECIFICATION_CATEGORIES.items()), ids=lambda value: str(value)
)
def test_each_category_survives_a_round_trip(label: str, member: QATestCategory) -> None:
    """Stored in this project's spelling, read back as the same category."""
    case = QATestCase.model_validate(case_data(category=label))
    dumped = case.model_dump(mode="json")

    assert dumped["category"] == member.value
    assert QATestCase.model_validate({**case_data(), **dumped}).category is member


def test_a_label_that_names_no_category_is_refused() -> None:
    with pytest.raises(ValueError):
        QATestCase.model_validate(case_data(category="Chaos Engineering"))


# --- section 9 and 11: test-data values are JSON ------------------------------


@pytest.mark.parametrize(
    ("description", "values"),
    [
        ("a string", {"email": "user@example.test"}),
        ("an integer boundary", {"quantity": 0}),
        ("a negative number", {"balance": -1}),
        ("a float with precision", {"total": 10.005}),
        ("a boolean", {"consent": False}),
        ("an explicit null", {"middle_name": None}),
        ("an array", {"items": ["a", "b"]}),
        ("a nested object", {"address": {"postcode": "SW1A 1AA", "lines": 2}}),
        ("a malformed structure, deliberately", {"payload": {"id": [1, {"x": None}]}}),
        ("a large value", {"notes": "x" * 5000}),
    ],
)
def test_test_data_values_hold_any_json_type(description: str, values: dict[str, Any]) -> None:
    """Section 11 asks for numbers, boundaries, nulls and malformed structures.

    A string-only map could express none of them, which would have forced
    every boundary value to be written as text - and a test for `0` is not a
    test for `"0"`.
    """
    spec = TestDataSpec.model_validate({"description": description, "values": values})

    assert spec.values == values
    round_tripped = TestDataSpec.model_validate(json.loads(spec.model_dump_json()))
    assert round_tripped.values == values, description


def test_secrets_are_referenced_and_values_are_not_secrets() -> None:
    """Section 9: never include real secrets; reference them externally.

    How a reference is resolved is the caller's business - a fixture name, a
    vault path, an environment key - and this project resolves none of them,
    which is why nothing here invents one.
    """
    spec = TestDataSpec.model_validate(
        {
            "description": "a registered user",
            "values": {"email": "user@example.test"},
            "secret_references": ["fixtures/locked-account#password"],
        }
    )

    assert spec.secret_references == ["fixtures/locked-account#password"]
    assert "password" not in json.dumps(spec.values)


# --- section 9: a step's `input` ----------------------------------------------


def test_a_step_accepts_the_specifications_field_name() -> None:
    """`input` in, `test_data` stored - an alias with a job, not a new field."""
    via_specification = QATestStep.model_validate(
        {"step_number": 1, "action": "Enter the email", "input": "user@example.test"}
    )
    via_project = QATestStep.model_validate(
        {"step_number": 1, "action": "Enter the email", "test_data": "user@example.test"}
    )

    assert via_specification == via_project
    assert via_specification.test_data == "user@example.test"


def test_the_stored_name_is_unchanged_by_the_alias() -> None:
    """Every artifact ever written uses `test_data`, and still will."""
    step = QATestStep.model_validate({"action": "Enter the email", "input": "a@b.test"})

    dumped = step.model_dump(mode="json")
    assert "test_data" in dumped and "input" not in dumped
    assert QATestStep.model_validate(dumped) == step


def test_both_names_at_once_are_refused() -> None:
    """Two spellings of one field in one object is a case that disagrees."""
    with pytest.raises(ValueError):
        QATestStep.model_validate(
            {"action": "Enter the email", "input": "a@b.test", "test_data": "other"}
        )


# --- section 14 and 15: statuses and failure causes ---------------------------


def test_the_execution_statuses_are_the_specifications_seven() -> None:
    assert {status.value for status in ExecutionStatus} == {
        "NOT_RUN",
        "PASSED",
        "FAILED",
        "BLOCKED",
        "INCONCLUSIVE",
        "AUTOMATION_ERROR",
        "ENVIRONMENT_ERROR",
    }


def test_the_failure_causes_are_the_specifications_eleven() -> None:
    """Section 15's list. The distinction it draws is the reason it is closed.

    "Do not classify an automation error as a product defect without
    supporting evidence" is unenforceable against a free string.
    """
    assert len(list(FailureClassification)) == 11
    assert FailureClassification("LOCATOR_ISSUE") is not FailureClassification.PRODUCT_DEFECT


def test_a_generated_case_starts_not_run_with_no_result() -> None:
    """Section 9: NOT_RUN, and never PASSED before execution."""
    case = QATestCase.model_validate(case_data())

    assert case.status is ExecutionStatus.NOT_RUN
    assert case.actual_result is None
    assert case.failure_classification is None


# --- section 8: priorities ----------------------------------------------------


@pytest.mark.parametrize(
    ("code", "level"),
    [
        ("P0", Priority.CRITICAL),
        ("P1", Priority.HIGH),
        ("P2", Priority.MEDIUM),
        ("P3", Priority.LOW),
    ],
)
def test_the_specification_priorities_are_the_four_levels(code: str, level: Priority) -> None:
    """P0-P3 in, this project's spelling stored, and `code` back out again."""
    case = QATestCase.model_validate(case_data(priority=code))

    assert case.priority is level
    assert case.priority.code == code


# --- section 7: identifiers ---------------------------------------------------


def test_identifiers_are_unique_across_the_whole_suite() -> None:
    """Section 7: unique within the suite, qa and developer together."""
    developer = {
        "test_id": "QA-001",  # deliberately colliding with the QA case
        "title": "a unit test",
        "component": "auth",
        "function_under_test": "validate",
        "framework": "pytest",
        "assertions": ["returns false"],
        "source_refs": [{"segment_id": REF, "confidence": "explicit"}],
    }

    with pytest.raises(ValueError, match="duplicate test_id"):
        TestSuite.model_validate({"qa": [case_data()], "developer": [developer]})


@pytest.mark.parametrize(
    "test_id",
    ["TC-AREA-FUNC-001", "TC-CHECKOUT-NEG-012", "QA-HOME-001", "UT-001"],
)
def test_the_identifier_structure_is_open(test_id: str) -> None:
    """Section 7's pattern is illustrative - "use a structure such as".

    `TC-<AREA>-<CATEGORY>-<SEQUENCE>` validates, and so does the
    area-and-sequence form this project's generator already produces, so
    adopting the specification's shape needs no schema change.
    """
    assert QATestCase.model_validate(case_data(test_id=test_id)).test_id == test_id


# --- section 10: an ambiguous target is never resolved by picking one ---------


def two_controls_named_the_same() -> list[Any]:
    """A screen where "Log in" is both a button and a link.

    Not contrived: a page with a header link and a form button of the same
    accessible name is ordinary, and a recorder captures both.
    """
    return [
        segment(
            REF,
            "Screen with two Log in controls.",
            source_type="html",
            metadata={
                "input_format": "walkthrough",
                "observation_kind": "screen",
                "url": "http://site.test/",
                "screen_key": "home",
                "controls": [
                    {"role": "button", "name": "Log in"},
                    {"role": "link", "name": "Log in"},
                ],
            },
        )
    ]


def test_an_ambiguous_name_resolves_to_neither_control() -> None:
    """Section 10, and the brief's rule against an arbitrary `.first`.

    Two different controls answer to "Log in". Returning whichever came first
    is how a test passes against the wrong element, so the index reports the
    ambiguity instead.
    """
    evidence = EvidenceIndex.from_segments(two_controls_named_the_same())
    flow = flow_with("home", screen_refs=[REF])
    index = LocatorIndex.build(flow.screens[0], flow, evidence)

    found, ambiguous = index.in_prose("Click the Log in control")

    assert found is None
    assert ambiguous is True


def test_a_step_whose_target_is_ambiguous_is_reported_not_guessed() -> None:
    """And the conversion says so, naming the problem rather than choosing."""
    report = convert_suite(
        suite_with(case_data(steps=[{"action": "Click the Log in control"}])),
        flow_with("home", screen_refs=[REF]),
        two_controls_named_the_same(),
    )

    outcome = report.outcomes[0]
    assert outcome.readiness is Readiness.NEEDS_INFORMATION
    problem = next(p for p in outcome.problems if p.kind is ProblemKind.AMBIGUOUS_LOCATOR)
    assert "more than one recorded control" in problem.detail
    assert report.artifact() == []


def test_an_unambiguous_name_still_resolves() -> None:
    """The counterpart: one control of that name is not an ambiguity."""
    evidence = EvidenceIndex.from_segments(
        [
            segment(
                REF,
                "Screen with one Log in button.",
                source_type="html",
                metadata={
                    "input_format": "walkthrough",
                    "observation_kind": "screen",
                    "url": "http://site.test/",
                    "screen_key": "home",
                    "controls": [{"role": "button", "name": "Log in"}],
                },
            )
        ]
    )
    flow = flow_with("home", screen_refs=[REF])
    index = LocatorIndex.build(flow.screens[0], flow, evidence)

    found, ambiguous = index.in_prose("Click the Log in button")

    assert ambiguous is False
    assert found is not None and found.describe() == 'button "Log in"'


# --- the prompt carries what the schema cannot say ----------------------------


def test_the_prompt_states_the_three_unschematisable_rules() -> None:
    from app.testgen.prompt import PROMPT_VERSION, SYSTEM_PROMPT

    # Rule 30 arrived with version 15 and is still here; 16 added rule 11's
    # category vocabulary and the evidence-aware flow rendering.
    assert PROMPT_VERSION == 22
    rule = SYSTEM_PROMPT.split("30. **Three things", 1)[1]
    assert "whole category vocabulary" in rule
    assert "any JSON type" in rule
    assert "say so in the" in rule and "rationale" in rule
