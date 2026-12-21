"""A runner result turned into an `ExecutionStatus`, without flattery.

`ExecutionStatus` exists because "the test passed" and "the runner exited
zero" are different claims. This module is where the second becomes the first,
and it is deliberately reluctant:

* a case is `PASSED` only when the runner says it passed **and** the result
  shows a verifying assertion that held. A case whose steps all ran and which
  asserted nothing has not verified its objective, so it is `INCONCLUSIVE`.
* `FAILED` means the application disagreed with the test - the runner's own
  `assertion_failed`. A case the automation could not drive is
  `AUTOMATION_ERROR`, which is not a defect report.
* a locator that resolved to nothing or to several things is
  `AUTOMATION_ERROR` classified `LOCATOR_ISSUE`, never `FAILED`: the test did
  not get far enough to judge the application.
* a result whose contract version is not the one we know, or whose failure
  carries no kind, is `INCONCLUSIVE`. An unreadable answer is not a verdict.
* a case we declined to dispatch is `BLOCKED`, and the reason travels with it.

Pure: no HTTP, no database, no clock. The caller supplies everything.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from app.execution.contract import (
    LOCATOR_CODES,
    RUNNER_ASSERT_ACTIONS,
    RUNNER_CONTRACT_VERSION,
    UNSUPPORTED_CODES,
    CaseResult,
    FailureKind,
)
from app.execution.diagnosis import ControlEvidence, Diagnosis, diagnose
from app.schemas.enums import ExecutionStatus, FailureClassification

__all__ = ["Verdict", "blocked_verdict", "map_result"]

#: Runner failure code -> our classification, for the codes that name a cause
#: precisely enough to classify. Anything else is classified from the kind.
_CODE_CLASSIFICATION = {
    # A selector that found nothing, found several things, was missing or was
    # unusable is the same class of problem: the test's locator, not the
    # application.
    "locator_not_found": FailureClassification.LOCATOR_ISSUE,
    "locator_ambiguous": FailureClassification.LOCATOR_ISSUE,
    "missing_target": FailureClassification.LOCATOR_ISSUE,
    "selector_invalid": FailureClassification.LOCATOR_ISSUE,
    # The script asked for something of the wrong kind, or for something the
    # runner does not implement.
    "incompatible_target": FailureClassification.AUTOMATION_SCRIPT_ISSUE,
    "unsupported_action": FailureClassification.AUTOMATION_SCRIPT_ISSUE,
    "unsupported_assertion": FailureClassification.AUTOMATION_SCRIPT_ISSUE,
    "missing_value": FailureClassification.AUTOMATION_SCRIPT_ISSUE,
    "wait_timeout": FailureClassification.TIMING_ISSUE,
    "navigation_failed": FailureClassification.ENVIRONMENT_ISSUE,
    # The application did something the case says it should not.
    "dialog_unexpected": FailureClassification.PRODUCT_DEFECT,
    "assertion_failed": FailureClassification.PRODUCT_DEFECT,
}

#: Steps whose label the runner writes for a root-level assertion. A case that
#: has none of these verified nothing, whatever its steps did.
_ASSERTION_LABEL = "Expected"


@dataclass(frozen=True)
class Verdict:
    """What we are willing to record about one case having been run."""

    test_id: str
    status: ExecutionStatus
    classification: FailureClassification | None = None
    #: One sentence a reviewer can act on. Never invented: assembled from what
    #: the runner reported.
    detail: str = ""
    #: Why this is not simply the runner's answer, when it is not.
    qualification: str = ""
    #: The assertions that actually held, by the runner's own step label.
    verified: tuple[str, ...] = ()
    #: Why it failed, in the six-cause vocabulary of `app.execution.diagnosis`.
    #: `None` for a pass, and for a failure no rule could account for.
    diagnosis: Diagnosis | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "test_id": self.test_id,
            "status": self.status.value,
            "detail": self.detail,
        }
        if self.classification is not None:
            payload["failure_classification"] = self.classification.value
        if self.qualification:
            payload["qualification"] = self.qualification
        if self.verified:
            payload["verified_assertions"] = list(self.verified)
        if self.diagnosis is not None:
            payload["diagnosis"] = self.diagnosis.to_dict()
        return payload


def blocked_verdict(test_id: str, reason: str) -> Verdict:
    """A case that was never dispatched, and why.

    `BLOCKED` is the status for "could not be attempted", which is exactly
    what a case held back by an eligibility rule is. Recording it as `NOT_RUN`
    would lose the reason; recording it as `FAILED` would invent a defect.
    """
    return Verdict(
        test_id=test_id,
        status=ExecutionStatus.BLOCKED,
        classification=FailureClassification.AUTOMATION_SCRIPT_ISSUE,
        detail=reason,
        qualification="not dispatched",
    )


def map_result(
    result: CaseResult,
    *,
    dispatched: Mapping[str, Any] | None = None,
    canonical: Mapping[str, Any] | None = None,
    observed: Mapping[tuple[str, str], ControlEvidence] | None = None,
) -> Verdict:
    """The verdict a runner result supports - and no more than that.

    The three keyword arguments are the context `app.execution.diagnosis` reads
    to say *why* a case failed: the payload it was dispatched as, the approved
    case behind it, and the capture's own record of where each control was
    seen. All optional, and a caller that passes none still gets the same
    verdict - only a less specific cause. Nothing here calls out: the caller
    supplies everything, as it always did.
    """
    unreadable = _unreadable(result)
    if unreadable is not None:
        return unreadable

    if result.reported_passed:
        return _passed_verdict(result, dispatched)

    kind = result.failure_kind or _kind_from_steps(result)
    detail = result.error or _first_failure_detail(result) or "the runner reported a failure"
    diagnosis = diagnose(result, dispatched=dispatched, canonical=canonical, observed=observed)

    if kind is FailureKind.ASSERTION_FAILED:
        return Verdict(
            test_id=result.test_id,
            status=ExecutionStatus.FAILED,
            classification=_assertion_classification(result, diagnosis),
            detail=detail,
            qualification=_assertion_qualification(diagnosis),
            verified=_verified(result),
            diagnosis=diagnosis,
        )

    if kind is FailureKind.AUTOMATION_ERROR:
        return Verdict(
            test_id=result.test_id,
            status=ExecutionStatus.AUTOMATION_ERROR,
            classification=_classify(result, FailureClassification.AUTOMATION_SCRIPT_ISSUE),
            detail=detail,
            qualification=(
                "the automation could not act on the element the case named, so "
                "the application was not judged"
                if (result.failure_code or "") in LOCATOR_CODES
                else "the automation failed before the application was judged"
            ),
            verified=_verified(result),
            diagnosis=diagnosis,
        )

    if kind is FailureKind.ENVIRONMENT_ERROR:
        return Verdict(
            test_id=result.test_id,
            status=ExecutionStatus.ENVIRONMENT_ERROR,
            classification=_classify(result, FailureClassification.ENVIRONMENT_ISSUE),
            detail=detail,
            qualification="the environment failed, so the application was not judged",
            verified=_verified(result),
            diagnosis=diagnosis,
        )

    return Verdict(
        test_id=result.test_id,
        status=ExecutionStatus.INCONCLUSIVE,
        classification=FailureClassification.INCONCLUSIVE,
        detail=detail,
        qualification=(
            "the runner reported a failure without classifying it, so what failed "
            "cannot be determined from this result"
        ),
        verified=_verified(result),
        diagnosis=diagnosis,
    )


def _unreadable(result: CaseResult) -> Verdict | None:
    """A result this contract cannot interpret is inconclusive, not a verdict."""
    if result.contract_version is not None and result.contract_version != RUNNER_CONTRACT_VERSION:
        return Verdict(
            test_id=result.test_id,
            status=ExecutionStatus.INCONCLUSIVE,
            classification=FailureClassification.INCONCLUSIVE,
            detail=(
                f"the runner reports contract version {result.contract_version}, and this "
                f"backend reads version {RUNNER_CONTRACT_VERSION}"
            ),
            qualification="the result was not interpreted",
        )
    if result.status not in {"passed", "failed"}:
        return Verdict(
            test_id=result.test_id,
            status=ExecutionStatus.INCONCLUSIVE,
            classification=FailureClassification.INCONCLUSIVE,
            detail=f"the runner reported the status {result.status!r}, which is not passed or failed",
            qualification="the result was not interpreted",
        )
    return None


def _passed_verdict(result: CaseResult, dispatched: Mapping[str, Any] | None = None) -> Verdict:
    """A reported pass, checked against what the result actually shows.

    Three things can make a reported pass less than a pass, and all three are
    visible in the result rather than guessed at:

    * a step that failed while the case was reported as passing - the two
      disagree, and the disagreement is the finding;
    * no assertion in the result at all, so nothing was verified;
    * an assertion step that did not pass.
    """
    inconsistent = result.failed_steps
    if inconsistent:
        return Verdict(
            test_id=result.test_id,
            status=ExecutionStatus.INCONCLUSIVE,
            classification=FailureClassification.INCONCLUSIVE,
            detail=(
                f"the runner reported this case as passed while step "
                f"{inconsistent[0].step!r} failed: {inconsistent[0].error or 'no detail'}"
            ),
            qualification="the result contradicts itself",
            verified=_verified(result),
        )

    verified = _verified(result)
    if not verified:
        return Verdict(
            test_id=result.test_id,
            status=ExecutionStatus.INCONCLUSIVE,
            classification=FailureClassification.INCONCLUSIVE,
            detail=(
                "every step ran, and the result carries no assertion, so nothing "
                "about the application was verified"
            ),
            qualification="ran without verifying its objective",
        )

    missing = _unreported_expectations(result, dispatched)
    if missing:
        return Verdict(
            test_id=result.test_id,
            status=ExecutionStatus.INCONCLUSIVE,
            classification=FailureClassification.INCONCLUSIVE,
            detail=(
                f"the runner reported a pass but no result for {', '.join(missing)}; "
                f"{len(verified)} other assertion(s) held"
            ),
            qualification="not every expected result was checked",
            verified=verified,
        )

    return Verdict(
        test_id=result.test_id,
        status=ExecutionStatus.PASSED,
        detail=f"{len(verified)} assertion(s) held: {', '.join(verified)}",
        verified=verified,
    )


def _unreported_expectations(
    result: CaseResult, dispatched: Mapping[str, Any] | None
) -> tuple[str, ...]:
    """The `Expected N` labels the dispatched case asked for and the result lacks.

    Review item R-24: a reported pass with at least one held assertion was
    `PASSED` even when the case carried more expected results than the runner
    reported - a truncated or partial result read as a full pass. Without the
    dispatched payload there is nothing to compare against, so nothing is
    missing.
    """
    if not dispatched:
        return ()
    expected = dispatched.get("expected")
    if not isinstance(expected, list | tuple) or not expected:
        return ()
    held = {step.step for step in result.steps if step.passed}
    return tuple(
        label
        for label in (f"{_ASSERTION_LABEL} {index}" for index in range(1, len(expected) + 1))
        if label not in held
    )


def _verified(result: CaseResult) -> tuple[str, ...]:
    """Everything in this result that checked something and held, by label.

    Two shapes count, because the conversion emits two. An entry of the case's
    `expected` list is reported by the runner as `Expected N`. An *inspection*
    is reported as an ordinary numbered step whose action is one of the
    runner's assertion verbs - it names an element or a text, and the runner
    fails it as `assertion_failed` when the check does not hold.

    Counting only the first shape made a case whose whole verification was such
    a step come back `INCONCLUSIVE` after passing, because the result appeared
    to verify nothing. Readiness calls that case execution-ready, so the two
    would have disagreed about the same case.
    """
    return tuple(
        step.step
        for step in result.steps
        if step.passed
        and (
            step.step.startswith(_ASSERTION_LABEL)
            or step.action.strip().lower() in RUNNER_ASSERT_ACTIONS
        )
    )


def _kind_from_steps(result: CaseResult) -> FailureKind | None:
    """The kind of the first failed step, for a result with no top-level one."""
    for step in result.steps:
        if not step.passed and step.kind:
            return FailureKind.read(step.kind)
    return None


def _first_failure_detail(result: CaseResult) -> str | None:
    for step in result.steps:
        if not step.passed and step.error:
            return step.error
    return None


def _assertion_classification(
    result: CaseResult, diagnosis: Diagnosis | None
) -> FailureClassification:
    """A failed assertion is a defect report only when it judged the objective.

    The conversion emits two kinds of check, and the runner fails both as
    `assertion_failed`:

    * an entry of the case's `expected` - the case's own verdict on the
      application, and a defect report when it does not hold;
    * an *inspection* read out of a step, which the case performs on the way to
      its objective. `app.testgen.phase2.intent` says so outright: an INSPECT is
      "an assertion the runner performs mid-case, which is different from the
      case's expected result".

    A case whose inspection fails before any of its expectations were evaluated
    has not judged the behaviour it is about, and calling that `PRODUCT_DEFECT`
    reports a defect nobody established. Section 15 requires the opposite. The
    honest value is `INCONCLUSIVE`: a check did not hold, and what that means
    for the application is not determined by this result.

    A case that carries no `expected` at all is unaffected - its verification
    *is* that step, which is why `_verified` counts one.
    """
    if diagnosis is not None and diagnosis.objective_unverified:
        return FailureClassification.INCONCLUSIVE
    return _classify(result, FailureClassification.PRODUCT_DEFECT)


def _assertion_qualification(diagnosis: Diagnosis | None) -> str:
    if diagnosis is not None and diagnosis.objective_unverified:
        return (
            "a check the case makes on the way did not hold, so the case's own "
            "expected result was never evaluated and the application was not "
            "judged on the behaviour this case is about"
        )
    return ""


def _classify(result: CaseResult, default: FailureClassification) -> FailureClassification:
    code = result.failure_code or next(
        (step.code for step in result.steps if not step.passed and step.code), None
    )
    if code in UNSUPPORTED_CODES:
        return FailureClassification.AUTOMATION_SCRIPT_ISSUE
    return _CODE_CLASSIFICATION.get(code or "", default)
