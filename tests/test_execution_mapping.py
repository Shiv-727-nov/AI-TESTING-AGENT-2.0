"""A runner result becomes an `ExecutionStatus`, and no more than it supports.

`ExecutionStatus` has seven values because "the runner exited zero" and "this
test passed" are different claims. These tests pin the reluctance:

* a reported pass with no assertion in it is `INCONCLUSIVE` - it ran and
  verified nothing;
* a reported pass contradicted by a failed step is `INCONCLUSIVE` - the result
  disagrees with itself;
* only the runner's own `assertion_failed` becomes `FAILED`. A locator that
  found nothing or several things is `AUTOMATION_ERROR` with `LOCATOR_ISSUE`,
  because the application was never judged;
* an unreadable result - an unknown contract version, an unclassified failure,
  a status that is neither passed nor failed - is `INCONCLUSIVE`.

Pure: no HTTP, no browser, no database.
"""

import pytest

from app.execution.contract import RUNNER_CONTRACT_VERSION, CaseResult
from app.execution.mapping import blocked_verdict, map_result
from app.schemas.enums import ExecutionStatus, FailureClassification


def result(**overrides) -> CaseResult:
    payload = {
        "test_id": "QA-001",
        "status": "passed",
        "runner_contract_version": RUNNER_CONTRACT_VERSION,
        "steps": [
            {"step": 1, "action": "goto", "status": "passed"},
            {"step": "Expected 1", "action": "url_contains", "status": "passed"},
        ],
    }
    payload.update(overrides)
    return CaseResult.read(payload)


def failed(kind: str, code: str, *, detail: str = "boom", **extra) -> CaseResult:
    failure = {"kind": kind, "code": code, "detail": detail, "step": 2, "action": "click"}
    failure.update(extra)
    return result(
        status="failed",
        error=detail,
        failure=failure,
        steps=[
            {"step": 1, "action": "goto", "status": "passed"},
            {
                "step": 2,
                "action": "click",
                "status": "failed",
                "error": detail,
                "kind": kind,
                "code": code,
            },
        ],
    )


# --- 1. a pass has to have verified something --------------------------------


def test_a_pass_with_an_assertion_that_held_is_passed() -> None:
    verdict = map_result(result())

    assert verdict.status is ExecutionStatus.PASSED
    assert verdict.classification is None
    assert verdict.verified == ("Expected 1",)
    assert "1 assertion(s) held" in verdict.detail


def test_a_pass_with_no_assertion_at_all_is_inconclusive() -> None:
    """It ran. It verified nothing. Those are different things."""
    verdict = map_result(result(steps=[{"step": 1, "action": "goto", "status": "passed"}]))

    assert verdict.status is ExecutionStatus.INCONCLUSIVE
    assert verdict.classification is FailureClassification.INCONCLUSIVE
    assert "nothing about the application was verified" in verdict.detail
    assert verdict.qualification == "ran without verifying its objective"


def test_a_pass_contradicted_by_a_failed_step_is_inconclusive() -> None:
    """The runner saying "passed" does not override its own step record."""
    verdict = map_result(
        result(
            steps=[
                {"step": 1, "action": "goto", "status": "passed"},
                {"step": 2, "action": "click", "status": "failed", "error": "not found"},
                {"step": "Expected 1", "action": "url_contains", "status": "passed"},
            ]
        )
    )

    assert verdict.status is ExecutionStatus.INCONCLUSIVE
    assert verdict.qualification == "the result contradicts itself"
    assert "while step '2' failed" in verdict.detail


def test_many_assertions_are_all_named() -> None:
    verdict = map_result(
        result(
            steps=[
                {"step": 1, "action": "goto", "status": "passed"},
                {"step": "Expected 1", "action": "url_contains", "status": "passed"},
                {"step": "Expected 2", "action": "text_contains", "status": "passed"},
            ]
        )
    )

    assert verdict.status is ExecutionStatus.PASSED
    assert verdict.verified == ("Expected 1", "Expected 2")


# --- 2. a failure is classified by whose failure it is ------------------------


def test_an_assertion_failure_is_the_application_disagreeing() -> None:
    verdict = map_result(failed("assertion_failed", "assertion_failed", detail="URL is /home"))

    assert verdict.status is ExecutionStatus.FAILED
    assert verdict.classification is FailureClassification.PRODUCT_DEFECT
    assert verdict.detail == "URL is /home"
    assert verdict.qualification == "", "a real failure needs no qualification"


@pytest.mark.parametrize(
    ("code", "classification"),
    [
        ("locator_not_found", FailureClassification.LOCATOR_ISSUE),
        ("locator_ambiguous", FailureClassification.LOCATOR_ISSUE),
        ("missing_target", FailureClassification.LOCATOR_ISSUE),
        ("selector_invalid", FailureClassification.LOCATOR_ISSUE),
        ("incompatible_target", FailureClassification.AUTOMATION_SCRIPT_ISSUE),
        ("unsupported_action", FailureClassification.AUTOMATION_SCRIPT_ISSUE),
        ("unsupported_assertion", FailureClassification.AUTOMATION_SCRIPT_ISSUE),
        ("missing_value", FailureClassification.AUTOMATION_SCRIPT_ISSUE),
        ("wait_timeout", FailureClassification.TIMING_ISSUE),
    ],
)
def test_an_automation_failure_is_never_reported_as_a_defect(code, classification) -> None:
    """The test could not act on what it named, so the application is unjudged."""
    verdict = map_result(failed("automation_error", code))

    assert verdict.status is ExecutionStatus.AUTOMATION_ERROR
    assert verdict.classification is classification
    assert verdict.status is not ExecutionStatus.FAILED


def test_a_locator_failure_says_the_application_was_not_judged() -> None:
    verdict = map_result(failed("automation_error", "locator_ambiguous", candidates=3))

    assert "could not act on the element the case named" in verdict.qualification


def test_an_environment_failure_is_neither_the_application_nor_the_test() -> None:
    verdict = map_result(failed("environment_error", "navigation_failed"))

    assert verdict.status is ExecutionStatus.ENVIRONMENT_ERROR
    assert verdict.classification is FailureClassification.ENVIRONMENT_ISSUE
    assert "the environment failed" in verdict.qualification


def test_a_dialog_is_the_application_doing_something_unexpected() -> None:
    verdict = map_result(failed("assertion_failed", "dialog_unexpected"))

    assert verdict.status is ExecutionStatus.FAILED
    assert verdict.classification is FailureClassification.PRODUCT_DEFECT


# --- 3. an unreadable result is not a verdict --------------------------------


def test_an_unclassified_failure_is_inconclusive() -> None:
    """An older runner, or one that stopped classifying: say so."""
    verdict = map_result(
        result(
            status="failed",
            error="it broke",
            steps=[{"step": 1, "action": "click", "status": "failed"}],
        )
    )

    assert verdict.status is ExecutionStatus.INCONCLUSIVE
    assert "without classifying it" in verdict.qualification


def test_a_different_contract_version_is_not_interpreted() -> None:
    verdict = map_result(result(runner_contract_version=RUNNER_CONTRACT_VERSION + 1))

    assert verdict.status is ExecutionStatus.INCONCLUSIVE
    assert str(RUNNER_CONTRACT_VERSION) in verdict.detail
    assert verdict.qualification == "the result was not interpreted"


def test_a_status_that_is_neither_passed_nor_failed_is_inconclusive() -> None:
    verdict = map_result(result(status="skipped"))

    assert verdict.status is ExecutionStatus.INCONCLUSIVE
    assert "'skipped'" in verdict.detail


def test_a_failure_kind_is_taken_from_the_step_when_the_top_level_has_none() -> None:
    """The runner always sets both; a partial result still maps correctly."""
    verdict = map_result(
        result(
            status="failed",
            steps=[
                {
                    "step": 1,
                    "action": "click",
                    "status": "failed",
                    "kind": "automation_error",
                    "code": "locator_not_found",
                    "error": "no match",
                }
            ],
        )
    )

    assert verdict.status is ExecutionStatus.AUTOMATION_ERROR
    assert verdict.classification is FailureClassification.LOCATOR_ISSUE
    assert verdict.detail == "no match"


# --- 4. a case that never ran ------------------------------------------------


def test_a_case_that_was_not_dispatched_is_blocked_with_its_reason() -> None:
    verdict = blocked_verdict("QA-014", "readiness manual_only is outside the tier")

    assert verdict.status is ExecutionStatus.BLOCKED
    assert verdict.detail == "readiness manual_only is outside the tier"
    assert verdict.qualification == "not dispatched"
    assert verdict.status is not ExecutionStatus.NOT_RUN, "the reason would be lost"


def test_every_verdict_serialises_with_its_classification() -> None:
    for verdict in (
        map_result(result()),
        map_result(failed("assertion_failed", "assertion_failed")),
        map_result(failed("automation_error", "locator_not_found")),
        blocked_verdict("QA-1", "withheld"),
    ):
        payload = verdict.to_dict()
        assert payload["test_id"]
        assert payload["status"] in {member.value for member in ExecutionStatus}
        assert payload["detail"]


def test_no_mapping_ever_returns_not_run() -> None:
    """`NOT_RUN` is where a case starts, never something execution concludes."""
    for case in (
        result(),
        result(status="failed"),
        result(status="weird"),
        failed("automation_error", "locator_not_found"),
        failed("environment_error", "navigation_failed"),
        failed("assertion_failed", "assertion_failed"),
    ):
        assert map_result(case).status is not ExecutionStatus.NOT_RUN


# --- a case whose whole verification is an inspection step --------------------


def test_a_passing_inspection_step_is_a_verified_assertion() -> None:
    """`Expected N` is not the only shape a verification comes back in.

    A case converted from "Locate the Guide button" carries its check as an
    `assert` *step* with a selector: the runner resolves the element uniquely
    and fails as `assertion_failed` when it is not visible. Such a case has an
    empty `expected` list, so counting only `Expected N` labels made it come
    back INCONCLUSIVE after passing - while readiness calls it execution-ready.
    The two would then disagree about the same case.
    """
    passed = result(
        status="passed",
        steps=[
            {"step": 1, "action": "goto", "status": "passed"},
            {
                "step": 2,
                "action": "assert",
                "status": "passed",
                "selector": 'role=button[name="Guide"]',
            },
        ],
    )

    verdict = map_result(passed)

    assert verdict.status is ExecutionStatus.PASSED, verdict
    assert verdict.verified == ("2",), "the inspection step is the verification"


def test_a_case_with_no_check_at_all_is_still_inconclusive() -> None:
    """The control: the rule is narrowed, not removed.

    Steps that only act prove nothing about the application, so a reported
    pass over them alone remains inconclusive - which is what stops an
    exploratory case from being recorded as a pass.
    """
    verdict = map_result(
        result(
            status="passed",
            steps=[
                {"step": 1, "action": "goto", "status": "passed"},
                {"step": 2, "action": "click", "status": "passed"},
            ],
        )
    )

    assert verdict.status is ExecutionStatus.INCONCLUSIVE
    assert verdict.verified == ()


def test_a_failing_inspection_step_is_the_applications_disagreement() -> None:
    """And when the element is not there, that is a product defect."""
    verdict = map_result(
        result(
            status="failed",
            error="the element 'role=button[name=\"Guide\"]' is not visible",
            failure={
                "kind": "assertion_failed",
                "code": "assertion_failed",
                "step": 2,
                "action": "assert",
            },
            steps=[
                {"step": 1, "action": "goto", "status": "passed"},
                {
                    "step": 2,
                    "action": "assert",
                    "status": "failed",
                    "kind": "assertion_failed",
                    "error": "not visible",
                },
            ],
        )
    )

    assert verdict.status is ExecutionStatus.FAILED
    assert verdict.classification is FailureClassification.PRODUCT_DEFECT
