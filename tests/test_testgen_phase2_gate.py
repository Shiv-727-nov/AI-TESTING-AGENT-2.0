"""The execution-readiness gate: one status, the right one, and never flattering.

`app.testgen.phase2.gate` turns the conversion's criteria and problems into the
one thing an operator asks — what do I have to do before this runs? These tests
pin the two properties that make that answer worth having:

* **precedence**. A case short of several things gets the status naming the one
  to act on first, and the order is an order of dependency: an engine that
  cannot perform the action at all is not a missing input; a sign-in that is
  not set up makes every later verdict a guess about a page the browser never
  reaches.
* **no promotion**. `READY` is a promise that running the case will test
  something. Nothing reaches it on a technicality — not an unmet criterion, not
  a blocking problem, not a missing session.

Pure: no browser, no database, no provider.
"""

from __future__ import annotations

import pytest

from app.testgen.phase2.gate import AuthRequirement, ReadinessStatus, assess_gate
from app.testgen.phase2.problems import ConversionProblem, ProblemKind
from app.testgen.phase2.readiness import Assessment, Criterion, Readiness


def _problem(kind: ProblemKind, path: str = "steps[0]") -> ConversionProblem:
    return ConversionProblem(
        test_id="QA-001", path=path, kind=kind, detail=f"a {kind.value} problem"
    )


def _assessment(readiness: Readiness, *, unmet: tuple[str, ...] = ()) -> Assessment:
    names = (
        "actions_expressible",
        "case_acts_for_itself",
        "targets_resolvable",
        "data_available",
        "outcome_expressible",
        "verification_meaningful",
        "prerequisites_satisfied",
    )
    return Assessment(
        readiness=readiness,
        criteria=tuple(
            Criterion(name=name, met=name not in unmet, detail=f"{name} detail") for name in names
        ),
    )


READY = _assessment(Readiness.EXECUTION_READY)


# --- the happy path ---------------------------------------------------------------------


def test_a_fully_converted_case_with_no_problems_is_ready() -> None:
    result = assess_gate(READY, [])
    assert result.status is ReadinessStatus.READY
    assert result.executable
    assert result.reasons == ()
    assert result.readiness is Readiness.EXECUTION_READY


def test_ready_carries_the_conversion_classification_unchanged() -> None:
    """The gate adds a label; it never overrides the conversion's own verdict."""
    result = assess_gate(_assessment(Readiness.EXPLORATORY), [])
    assert result.readiness is Readiness.EXPLORATORY
    assert result.status is ReadinessStatus.NEEDS_REVIEW


# --- each status, from the problem that produces it ---------------------------------------


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        (ProblemKind.MISSING_LOCATOR, ReadinessStatus.NEEDS_LOCATOR),
        (ProblemKind.AMBIGUOUS_LOCATOR, ReadinessStatus.NEEDS_LOCATOR),
        (ProblemKind.INCOMPATIBLE_TARGET, ReadinessStatus.NEEDS_LOCATOR),
        (ProblemKind.MISSING_VALUE, ReadinessStatus.NEEDS_DATA),
        (ProblemKind.SENSITIVE_TEST_DATA, ReadinessStatus.NEEDS_DATA),
        (ProblemKind.UNSUPPORTED_ACTION, ReadinessStatus.UNSUPPORTED),
        (ProblemKind.UNSUPPORTED_CAPABILITY, ReadinessStatus.UNSUPPORTED),
        (ProblemKind.UNMAPPABLE_EXPECTED_RESULT, ReadinessStatus.NEEDS_REVIEW),
        (ProblemKind.UNVERIFIABLE_INSPECTION, ReadinessStatus.NEEDS_REVIEW),
        (ProblemKind.NO_RESOLVED_STEPS, ReadinessStatus.NEEDS_REVIEW),
    ],
)
def test_each_problem_kind_names_the_job_it_creates(
    kind: ProblemKind, expected: ReadinessStatus
) -> None:
    result = assess_gate(_assessment(Readiness.NEEDS_INFORMATION), [_problem(kind)])
    assert result.status is expected
    assert any(kind.value in reason for reason in result.reasons), result.reasons


def test_the_status_always_explains_itself() -> None:
    """A status with no reason sends somebody looking through fifty cases."""
    for readiness in Readiness:
        for problems in ([], [_problem(ProblemKind.MISSING_LOCATOR)]):
            result = assess_gate(_assessment(readiness, unmet=("outcome_expressible",)), problems)
            if result.status is not ReadinessStatus.READY:
                assert result.reasons, (readiness, problems)


# --- precedence -------------------------------------------------------------------------


def test_a_missing_locator_outranks_a_missing_value() -> None:
    """An element that cannot be addressed makes the value typed into it moot."""
    result = assess_gate(
        _assessment(Readiness.NEEDS_INFORMATION),
        [_problem(ProblemKind.MISSING_VALUE), _problem(ProblemKind.MISSING_LOCATOR)],
    )
    assert result.status is ReadinessStatus.NEEDS_LOCATOR


def test_a_fixable_gap_outranks_an_engine_limitation() -> None:
    """`UNSUPPORTED` is reserved for cases nothing an operator supplies will fix.

    A case that is *also* missing a locator is reported as missing a locator,
    because that half is somebody's job. Reporting it as unsupported would
    retire a case that one selector away is runnable.
    """
    result = assess_gate(
        _assessment(Readiness.NEEDS_INFORMATION),
        [
            _problem(ProblemKind.UNSUPPORTED_CAPABILITY, path="assertions[0]"),
            _problem(ProblemKind.MISSING_LOCATOR),
        ],
    )
    assert result.status is ReadinessStatus.NEEDS_LOCATOR


def test_authentication_outranks_every_input_gap() -> None:
    """Signed out, the other verdicts describe a page the browser never sees."""
    result = assess_gate(
        _assessment(Readiness.NEEDS_INFORMATION),
        [_problem(ProblemKind.MISSING_LOCATOR), _problem(ProblemKind.MISSING_VALUE)],
        auth=AuthRequirement(required=True, satisfied=False, profile="google"),
    )
    assert result.status is ReadinessStatus.NEEDS_AUTH
    assert "google" in result.reasons[0]


def test_an_unsupported_action_outranks_authentication() -> None:
    """Nothing an operator sets up makes the engine perform it."""
    result = assess_gate(
        _assessment(Readiness.NEEDS_INFORMATION),
        [_problem(ProblemKind.UNSUPPORTED_ACTION)],
        auth=AuthRequirement(required=True, satisfied=False, profile="google"),
    )
    assert result.status is ReadinessStatus.UNSUPPORTED


# --- no promotion -------------------------------------------------------------------------


def test_a_case_needing_an_unavailable_session_is_never_ready() -> None:
    result = assess_gate(
        READY, [], auth=AuthRequirement(required=True, satisfied=False, profile="google")
    )
    assert result.status is ReadinessStatus.NEEDS_AUTH
    assert not result.executable


def test_the_same_case_is_ready_once_the_session_exists() -> None:
    result = assess_gate(
        READY, [], auth=AuthRequirement(required=True, satisfied=True, profile="google")
    )
    assert result.status is ReadinessStatus.READY
    assert result.auth.required and result.auth.satisfied


def test_a_blocking_problem_prevents_ready_even_when_the_conversion_said_so() -> None:
    """Belt and braces: the two inputs would have to agree to reach READY."""
    blocking = _problem(ProblemKind.MISSING_LOCATOR)
    assert blocking.blocks_execution
    assert assess_gate(READY, [blocking]).status is not ReadinessStatus.READY


def test_an_unmet_criterion_with_no_problem_is_a_review_not_a_pass() -> None:
    result = assess_gate(_assessment(Readiness.EXPLORATORY, unmet=("outcome_expressible",)), [])
    assert result.status is ReadinessStatus.NEEDS_REVIEW
    assert any("outcome_expressible" in reason for reason in result.reasons)


# --- the payload a screen reads -------------------------------------------------------------


def test_the_result_serialises_for_a_ui() -> None:
    result = assess_gate(
        _assessment(Readiness.NEEDS_INFORMATION),
        [_problem(ProblemKind.MISSING_VALUE)],
        auth=AuthRequirement(required=True, satisfied=True, profile="google"),
    )
    payload = result.to_dict()
    assert payload["status"] == "NEEDS_DATA"
    assert payload["readiness"] == "needs_information"
    assert payload["kinds"] == ["missing_value"]
    assert payload["auth"]["profile"] == "google"
    assert payload["reasons"]


def test_every_status_is_one_of_the_six_the_brief_named() -> None:
    assert {status.value for status in ReadinessStatus} == {
        "READY",
        "NEEDS_DATA",
        "NEEDS_AUTH",
        "NEEDS_LOCATOR",
        "NEEDS_REVIEW",
        "UNSUPPORTED",
    }
