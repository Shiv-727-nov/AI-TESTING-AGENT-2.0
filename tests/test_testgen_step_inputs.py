"""The missing-test-data loophole, from both sides.

The defect, in `app.testgen.quality._case_supplies_a_value_elsewhere`:

    if case.preconditions:
        return True

Its docstring said "a precondition **naming the data**". The code checked only
that the list was non-empty, so any precondition — about anything — switched the
input check off for every step of the case. Six of the ten CampusOne problems of
2026-10-24 could be erased by writing one precondition about something else.

Every verdict below comes from the real `check_quality`, so these test the gate
rather than the helper in isolation. The helper's own unit cases are here too,
because the gate can only be driven through whole suites and the boundary
between "states a value" and "describes a state" is where this lives or dies.
"""

from typing import Any

import pytest

from app.schemas.testing import TestSuite
from app.testgen.quality import check_quality
from app.testgen.step_inputs import (
    precondition_defines_a_value,
    step_input_is_defined,
)
from tests.factories import explicit

SEG = "seg_c9376b_0001"


def case(
    *,
    preconditions: list[str],
    steps: list[dict[str, Any]],
    **overrides: Any,
) -> dict[str, Any]:
    """A QA case complete in every field but the one under test."""
    payload: dict[str, Any] = {
        "test_id": "QA-001",
        "title": "Sign-in is rejected for a locked account",
        "objective": "Verify the lockout rule blocks a correct credential.",
        "application_area": "Identity",
        "category": "negative",
        "test_level": "system",
        "behavior_support": "explicit",
        "screen_id": "sign-in",
        "preconditions": preconditions,
        "steps": steps,
        "expected_result": "A generic authentication error is shown.",
        "assertions": [
            {
                "assertion": "The error does not reveal whether the account exists.",
                "verification_method": "screen text",
            }
        ],
        "priority": "high",
        "risk": {
            "impact": "account enumeration",
            "likelihood": "medium",
            "rationale": "the source states the generic-error requirement",
        },
        "source_refs": [explicit(SEG)],
    }
    payload.update(overrides)
    return payload


def kinds_at(payload: dict[str, Any], path: str) -> set[str]:
    suite = TestSuite.model_validate({"qa": [payload], "developer": []})
    return {p.kind for p in check_quality(suite, None, require_completeness=True) if p.path == path}


INPUT_STEP = {"action": "Enter correct password and sign in", "target": "sign-in"}


# --- the loophole, closed ----------------------------------------------------------


def test_an_unrelated_precondition_no_longer_suppresses_the_check() -> None:
    """The defect itself. "Account is in a locked state" states no value.

    Before the fix this reported nothing at `steps[0]`.
    """
    payload = case(preconditions=["Account is in a locked state"], steps=[dict(INPUT_STEP)])

    assert "missing_test_data" in kinds_at(payload, "qa[0].steps[0]")


def test_a_value_shaped_but_unrelated_precondition_does_not_suppress() -> None:
    """Stating *a* value is not stating *this step's* value.

    A course capacity is real data and has nothing to do with a password field.
    """
    payload = case(preconditions=["Course CSE210 has capacity 30"], steps=[dict(INPUT_STEP)])

    assert "missing_test_data" in kinds_at(payload, "qa[0].steps[0]")


@pytest.mark.parametrize(
    "precondition",
    [
        "Account is in a locked state",
        "The student is enrolled in the current term",
        "A registered, active user exists",
        "The session has been invalidated",
        "The upload deadline has passed",
    ],
)
def test_state_only_preconditions_never_suppress(precondition: str) -> None:
    """Each describes a state and none supplies a value."""
    payload = case(preconditions=[precondition], steps=[dict(INPUT_STEP)])

    assert "missing_test_data" in kinds_at(payload, "qa[0].steps[0]")


# --- and not over-closed -----------------------------------------------------------


def test_a_precondition_that_states_the_value_still_suppresses() -> None:
    """The legitimate case the original docstring described.

    Shares `password` with the step and states a literal, so the value exists
    somewhere a reader can find it.
    """
    payload = case(
        preconditions=["The seeded student's password is 'Secret-123'"],
        steps=[dict(INPUT_STEP)],
    )

    assert "missing_test_data" not in kinds_at(payload, "qa[0].steps[0]")


def test_the_step_s_own_test_data_is_always_enough() -> None:
    payload = case(
        preconditions=[],
        steps=[dict(INPUT_STEP, test_data="STU-20481 / Secret-123")],
    )

    assert "missing_test_data" not in kinds_at(payload, "qa[0].steps[0]")


def test_a_sibling_step_s_value_still_suffices() -> None:
    """Deliberately unchanged leniency.

    The contract asks that the value exist somewhere a reader can find it, not
    that every step repeat it. Narrowing this is a separate judgement about a
    different sentence, and tightening two rules at once would make a
    regression impossible to attribute.
    """
    payload = case(
        preconditions=[],
        steps=[
            {"action": "Enter the student ID", "test_data": "STU-20481"},
            dict(INPUT_STEP),
        ],
    )

    assert "missing_test_data" not in kinds_at(payload, "qa[0].steps[1]")


def test_a_step_that_consumes_no_input_stays_valid() -> None:
    """The over-rejection guard: most steps in any suite type nothing."""
    payload = case(
        preconditions=["Account is in a locked state"],
        steps=[{"action": "Open the sign-in page", "target": "sign-in"}],
    )

    assert kinds_at(payload, "qa[0].steps[0]") == set()


def test_the_state_check_is_independent_of_the_input_check() -> None:
    """Both fire, and neither switches the other off.

    They answer different questions — "can this state be produced?" and "what
    does this step type?" — and the defect was one silencing the other.
    """
    payload = case(preconditions=["Account is in a locked state"], steps=[dict(INPUT_STEP)])
    suite = TestSuite.model_validate({"qa": [payload], "developer": []})

    found = {(p.path, p.kind) for p in check_quality(suite, None, require_completeness=True)}

    assert ("qa[0].steps[0]", "missing_test_data") in found
    assert ("qa[0].preconditions", "unreproducible_precondition") in found


# --- what counts as stating a value ------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "The password is 'Secret-123'",
        "Use student ID STU-20481",
        "The account email is user@example.com",
        "password: Secret-123",
        "quantity = 5",
        "Seed the product with stock 0",
        "The file is 20 MB",
        "Credentials come from the student_fixture",
    ],
)
def test_these_state_a_value(text: str) -> None:
    assert precondition_defines_a_value(text) is True


@pytest.mark.parametrize(
    "text",
    [
        "Account is in a locked state",
        "The student is enrolled",
        "A registered, active user exists",
        "The subscription is suspended",
        "following the source rule:  .",
        "",
        "   ",
    ],
)
def test_these_state_no_value(text: str) -> None:
    assert precondition_defines_a_value(text) is False


def test_a_cited_source_quotation_is_not_read_as_data() -> None:
    """A citation is evidence for a state, never data for a field.

    `app.testgen.executability` writes exactly this shape, and its quoted rule
    carries `BR-03` — identifier-shaped, and nothing a tester can type into a
    password box. Counting it would let an explanation of *why* a state exists
    stand in for the value a step needs.
    """
    repaired = (
        "Establish the Locked account state in the test itself against a seeded "
        'test account, following the source rule: "Security BR-03 After five '
        "consecutive failed sign-in attempts, the account is locked for 15 "
        'minutes." (seg_1b36be_0030).'
    )

    assert precondition_defines_a_value(repaired) is False


def test_a_non_latin_action_gets_no_verdict() -> None:
    """A Tamil or Devanagari step must not be judged through English rules.

    `quality._is_readable` gives the reasoning: a false "this needs data" on
    text the rule cannot read is worse than no opinion.
    """

    class Step:
        action = "கடவுச்சொல்லை உள்ளிடவும்"
        test_data = None

    class Case:
        test_data = None

        def __init__(self, steps: list) -> None:
            self.preconditions = ["The password is 'Secret-123'"]
            self.steps = steps

    step = Step()

    assert step_input_is_defined(Case([step]), step) is False


def test_the_helper_is_asked_per_step_not_per_case() -> None:
    """The shape of the fix, pinned directly.

    One step has its value and the other does not, in the same case. The old
    function could not express that: it took no step.
    """

    class Step:
        def __init__(self, action: str, test_data: str | None) -> None:
            self.action = action
            self.test_data = test_data

    class Case:
        test_data = None

        def __init__(self, steps: list, preconditions: list[str]) -> None:
            self.steps = steps
            self.preconditions = preconditions

    supplied = Step("Enter the student ID", "STU-20481")
    bare = Step("Enter correct password and sign in", None)
    stub = Case([supplied, bare], ["Account is in a locked state"])

    assert step_input_is_defined(stub, supplied) is True
    # True only through the sibling clause, which is deliberately kept - the
    # precondition contributes nothing.
    assert step_input_is_defined(stub, bare) is True
    assert step_input_is_defined(Case([bare], ["Account is in a locked state"]), bare) is False
