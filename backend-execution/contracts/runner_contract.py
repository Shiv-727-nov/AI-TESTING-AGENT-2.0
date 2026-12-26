"""The result contract an orchestrating backend reads, and the translation to it.

`POST /execute/functional` already returns a rich result: a status, a
`FailureClassification`, per-step records, screenshots and `BrainFeedback`.
Those fields stay exactly as they are. What this module adds is the small,
*derived* vocabulary an orchestrator needs to turn a result into a verdict
without guessing from error strings:

* `runner_contract_version` on every result, so a reader can tell whether it
  understands the shape it was handed rather than discovering it field by
  field;
* a nested `failure` object naming **whose problem** the failure is;
* the same naming on each failed step, because a run can fail at one step and
  a reader needs to know which kind of thing went wrong where.

**Why a separate vocabulary at all.** `FailureClassification` has thirteen
members and answers "what sort of failure was it". An orchestrator has a
narrower and more consequential question: *may this be reported as the
application being wrong?* Only `assertion_failed` may. A locator that did not
resolve and a browser that did not launch are both failures of the test
apparatus, and reporting either as a defect sends someone to debug an
application that was never judged. The three kinds below are that distinction,
and nothing else.

**This module invents nothing.** Every kind is derived from a
`FailureClassification` the runner itself raised — twelve of the thirteen are
raised explicitly with `ClassifiedExecutionError` — and every optional field is
omitted rather than filled in when the runner has no evidence for it. A
`selector` is reported only when the test case declared one; `candidates` only
when a count was actually observed. There is no inference from message text
here beyond what `_classify_exception` already does.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Dict, Mapping, Optional

from contracts.schemas import FailureClassification

#: Version of the *result* contract this runner emits.
#:
#: Deliberately distinct from `contracts.schemas.SCHEMA_VERSION` ("2.0"), which
#: versions the test-case payload a caller sends *in*. This versions the result
#: shape that goes back *out*. They are different directions and move for
#: different reasons, so they are different constants; an orchestrator reading
#: a result cannot use the request schema's version to decide whether it
#: understands the response.
#:
#: Bump this when a key below is renamed, removed, or changes meaning. Adding a
#: key is backward compatible and does not need a bump.
RUNNER_CONTRACT_VERSION = 2


class FailureKind(StrEnum):
    """Whose problem a failed case is.

    The wire values are lower case and are what an orchestrator matches on.
    """

    #: The application disagreed with the test: an assertion did not hold.
    #: The only kind that may be reported as a defect.
    ASSERTION_FAILED = "assertion_failed"
    #: The test could not find or act on what it named, or asked for something
    #: this runner does not implement. Not a statement about the application.
    AUTOMATION_ERROR = "automation_error"
    #: Navigation, the browser, the network, credentials or a safety refusal.
    #: Nothing was learned about the application.
    ENVIRONMENT_ERROR = "environment_error"


#: `FailureClassification` -> `FailureKind`, total over the enum.
#:
#: Each entry is justified by where the runner actually raises it:
#:
#: * `ASSERTION_FAILURE` — twelve explicit raises in `_execute_assertion`, each
#:   an expectation that did not hold.
#: * `APPLICATION_FAILURE` — raised once explicitly, for a `no_dialog`
#:   assertion finding an unexpected dialog: an expectation about the
#:   application that did not hold. It is also `_classify_exception`'s
#:   fallback, which is why `failure_kind_for` refuses to use it as a kind
#:   unless an assertion was the thing that failed. See that function.
#: * `LOCATOR_FAILURE` — `resolve_locator` exhausted every strategy.
#: * `TEST_CASE_ERROR` — a step or assertion that named no usable target
#:   ("requires a valid locator", "missing target locator").
#: * `UNSUPPORTED_TEST` — an action or assertion type this runner does not
#:   implement.
#: * `TEST_DATA_FAILURE` — the case's own data was unusable.
#: * `INFRASTRUCTURE_ERROR` — browser launch, DNS, connection, navigation
#:   timeout.
#: * `AUTH_FAILURE` — the run could not get past sign-in. The application was
#:   not judged, and the cause is the deployment or the credentials rather than
#:   the script.
#: * `SAFETY_BLOCKED` — an SSRF or safety rule refused the target.
#: * `PERFORMANCE_THRESHOLD_FAILURE`, `SECURITY_POLICY_FAILURE` — a declared
#:   threshold or policy the application did not meet. Not produced by this
#:   endpoint, mapped for totality.
#: * `NONE` — not a failure; absent from this table on purpose.
FAILURE_KIND_BY_CLASSIFICATION: Mapping[FailureClassification, FailureKind] = {
    FailureClassification.ASSERTION_FAILURE: FailureKind.ASSERTION_FAILED,
    FailureClassification.APPLICATION_FAILURE: FailureKind.ASSERTION_FAILED,
    FailureClassification.PERFORMANCE_THRESHOLD_FAILURE: FailureKind.ASSERTION_FAILED,
    FailureClassification.SECURITY_POLICY_FAILURE: FailureKind.ASSERTION_FAILED,
    FailureClassification.LOCATOR_FAILURE: FailureKind.AUTOMATION_ERROR,
    FailureClassification.TEST_CASE_ERROR: FailureKind.AUTOMATION_ERROR,
    FailureClassification.UNSUPPORTED_TEST: FailureKind.AUTOMATION_ERROR,
    FailureClassification.TEST_DATA_FAILURE: FailureKind.AUTOMATION_ERROR,
    FailureClassification.INFRASTRUCTURE_ERROR: FailureKind.ENVIRONMENT_ERROR,
    FailureClassification.AUTH_FAILURE: FailureKind.ENVIRONMENT_ERROR,
    FailureClassification.SAFETY_BLOCKED: FailureKind.ENVIRONMENT_ERROR,
    FailureClassification.SITE_BLOCKED: FailureKind.ENVIRONMENT_ERROR,
}

#: A stable slug per classification, for a reader that wants to branch on the
#: specific cause rather than the kind. Where an orchestrator already has a
#: vocabulary for a cause, its spelling is used: `locator_not_found`,
#: `missing_target`, `unsupported_action` and `unsupported_assertion` are the
#: established names for these four.
FAILURE_CODE_BY_CLASSIFICATION: Mapping[FailureClassification, str] = {
    FailureClassification.ASSERTION_FAILURE: "assertion_failed",
    FailureClassification.APPLICATION_FAILURE: "assertion_failed",
    FailureClassification.PERFORMANCE_THRESHOLD_FAILURE: "performance_threshold_failed",
    FailureClassification.SECURITY_POLICY_FAILURE: "security_policy_failed",
    FailureClassification.LOCATOR_FAILURE: "locator_not_found",
    FailureClassification.TEST_CASE_ERROR: "missing_target",
    # Narrowed to the action/assertion spelling by `failure_code_for`, which
    # can see which of the two failed.
    FailureClassification.UNSUPPORTED_TEST: "unsupported_action",
    FailureClassification.TEST_DATA_FAILURE: "test_data_unusable",
    FailureClassification.INFRASTRUCTURE_ERROR: "infrastructure_error",
    FailureClassification.AUTH_FAILURE: "auth_failed",
    FailureClassification.SAFETY_BLOCKED: "safety_blocked",
    FailureClassification.SITE_BLOCKED: "site_blocked",
}

#: The label prefix an expectation's step record carries. An orchestrator reads
#: `expected[]` results by this prefix, so it is part of the contract rather
#: than a cosmetic choice.
ASSERTION_LABEL_PREFIX = "Expected"


def assertion_step_label(index: int) -> str:
    """The label for the `index`-th (0-based) entry of `expected[]`."""
    return f"{ASSERTION_LABEL_PREFIX} {index + 1}"


def is_assertion_step(record: Optional[Mapping[str, Any]]) -> bool:
    """Whether a step record describes an expectation rather than an action."""
    if not record:
        return False
    label = record.get("step")
    return isinstance(label, str) and label.startswith(ASSERTION_LABEL_PREFIX)


def failure_kind_for(
    classification: FailureClassification,
    *,
    failed_step: Optional[Mapping[str, Any]] = None,
) -> Optional[FailureKind]:
    """The kind for a classification, or `None` when it cannot be established.

    `None` is a real answer and the safe one: an orchestrator that receives no
    kind records the case as inconclusive, which is correct when the runner
    cannot say what failed. Returning a kind we are not entitled to would turn
    an unrecognised error into a reported defect.

    That is exactly the risk with `APPLICATION_FAILURE`. It is Dev C's name for
    "the application failed" *and* `_classify_exception`'s fallback for an
    exception it does not recognise. Used as a kind unconditionally it would
    report every unrecognised error as the application being wrong. So it
    yields `ASSERTION_FAILED` only when an assertion is what failed — which is
    the one case it is raised for explicitly — and `None` otherwise.
    """
    if classification == FailureClassification.NONE:
        return None
    if classification == FailureClassification.APPLICATION_FAILURE and not is_assertion_step(
        failed_step
    ):
        return None
    return FAILURE_KIND_BY_CLASSIFICATION.get(classification)


def failure_code_for(
    classification: FailureClassification,
    *,
    failed_step: Optional[Mapping[str, Any]] = None,
) -> Optional[str]:
    """The slug for a classification, narrowed by what failed where.

    Two classifications cover two situations each, and the failing step record
    is what tells them apart:

    * `UNSUPPORTED_TEST` is raised both for an action and for an assertion
      type this runner does not implement.
    * `TEST_CASE_ERROR` is raised both for a step or assertion that named no
      usable target *and* by validation for a case with no verifiable
      assertions at all. The second never reaches a step, so calling it
      `missing_target` would describe a locator problem that does not exist.
    """
    if classification == FailureClassification.NONE:
        return None
    if classification == FailureClassification.UNSUPPORTED_TEST:
        return "unsupported_assertion" if is_assertion_step(failed_step) else "unsupported_action"
    if classification == FailureClassification.TEST_CASE_ERROR:
        return "missing_target" if failed_step is not None else "test_case_invalid"
    return FAILURE_CODE_BY_CLASSIFICATION.get(classification)


def build_failure(
    classification: FailureClassification,
    *,
    status: str,
    failed_step: Optional[Mapping[str, Any]] = None,
    selector: Optional[str] = None,
    candidates: Optional[int] = None,
    detail: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """The nested `failure` object, or `None` when there is nothing to report.

    `None` for a passing case: a result that carries failure metadata while
    reporting success contradicts itself, and a reader has to decide which half
    to believe.

    Every optional member is omitted rather than defaulted. A `selector` is
    present only when the case declared one, `candidates` only when a match
    count was actually observed, and `step` only when a step record identifies
    where it happened. An empty string or a zero here would read as evidence,
    and there is none.
    """
    if status == "passed":
        return None

    kind = failure_kind_for(classification, failed_step=failed_step)
    code = failure_code_for(classification, failed_step=failed_step)

    failure: Dict[str, Any] = {}
    if kind is not None:
        failure["kind"] = kind.value
    if code:
        failure["code"] = code
    if failed_step is not None:
        label = failed_step.get("step")
        if label is not None and str(label).strip():
            failure["step"] = str(label)
        action = failed_step.get("action")
        if action is not None and str(action).strip():
            failure["action"] = str(action)
    if selector and str(selector).strip():
        failure["selector"] = str(selector)
    # A count, not a list: it answers "how many elements matched", and is only
    # meaningful when something was actually counted.
    if isinstance(candidates, int) and not isinstance(candidates, bool):
        failure["candidates"] = candidates
    if detail and str(detail).strip():
        failure["detail"] = str(detail)
    # The classification is carried through unchanged, so nothing is lost by
    # the narrowing above and a reader can always recover the original cause.
    failure["classification"] = classification.value

    return failure


def declared_selector(locator: Any) -> Optional[str]:
    """The selector the test case itself named, if it named one.

    Only `primary` counts. The other `LocatorStrategy` signals (role, label,
    placeholder, text) are descriptions the runner turns into candidate
    queries, not selectors the case asked for, and reporting one as `selector`
    would misattribute it.
    """
    primary = getattr(locator, "primary", None)
    if isinstance(primary, str) and primary.strip():
        return primary.strip()
    return None
