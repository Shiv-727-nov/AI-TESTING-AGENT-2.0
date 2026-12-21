"""What kind of failure stopped a run, in one word an operator can act on.

Five outcomes reach a failed run or a failed checkpoint through the same
`AppError` channel, and until now they were distinguishable only by reading the
message:

    budget_refused      a ceiling said no. Nothing was sent; nothing was billed.
    output_truncated    the response hit `max_output_tokens` mid-JSON. It WAS
                        generated and billed - the most expensive outcome there
                        is - and a re-ask does not fix it: raise the stage's
                        ceiling or lower its thinking level.
    provider_error      the provider failed or declined: auth, quota, a block, a
                        transport fault. Usually retryable, possibly billed.
    validation_failed   a response arrived and the application rejected it -
                        traceability, completeness, the schema, the quality gate.
                        Billed, and a repair is what addresses it.
    retries_exhausted   the same as the above, after the last allowed repair.
                        `flow_repair_attempts` is the lever.

The distinction decides what to do next, and getting it wrong is expensive in
both directions: treating a truncation as retryable buys the same truncation
again, and treating a budget refusal as a provider fault sends someone to the
Google console to debug a number that lives in this repository.

Pure: no database, no provider, no network. Reads only an exception's own
`details`, never its message text.
"""

from typing import Any

from app.core.errors import (
    AppError,
    BudgetExceededError,
    CompletenessError,
    LLMError,
    TraceabilityError,
)

__all__ = [
    "BUDGET_REFUSED",
    "FAILURE_REASON",
    "OUTPUT_TRUNCATED",
    "PROVIDER_ERROR",
    "RETRIES_EXHAUSTED",
    "UNKNOWN_FAILURE",
    "VALIDATION_FAILED",
    "classify_failure",
    "failure_details",
]

BUDGET_REFUSED = "budget_refused"
OUTPUT_TRUNCATED = "output_truncated"
PROVIDER_ERROR = "provider_error"
VALIDATION_FAILED = "validation_failed"
RETRIES_EXHAUSTED = "retries_exhausted"
UNKNOWN_FAILURE = "unknown"

#: The key the kind is reported under, on a run's `error_details` and on a
#: checkpoint's. One spelling, so a query can group by it.
#:
#: Deliberately **not** `failure_kind`. That key already exists on a chunk's
#: diagnostic with a two-value vocabulary the resume path and its tests depend on
#: ("stopped_at_ceiling" / "execution_failed"), and quietly widening it to five
#: values would change what existing readers mean by it. This is a second,
#: additive field: finer, and safe to ignore.
FAILURE_REASON = "failure_reason"

#: What the provider reports when a response ran out of room mid-answer. The
#: same constant `app.llm.gemini` raises on; duplicated rather than imported so
#: this module stays free of the provider package.
_TRUNCATED_STOP_REASON = "MAX_TOKENS"

#: `details` keys that mean "the application rejected a response that arrived",
#: as opposed to "the call did not produce one".
#:
#: `output_problems` is the one the provider itself sets, and it was missing:
#: a schema rejection - the pydantic contract refusing the model's JSON - is the
#: application refusing an answer that arrived and was billed, not a transport
#: fault. Without it the real zero-actions failure was reported as
#: `provider_error`, which points at the wrong remedy entirely.
_VALIDATION_MARKERS = (
    "output_problems",
    "problems",
    "problem_count",
    "missing_refs",
    "unknown_refs",
)


def classify_failure(exc: BaseException, *, retries_exhausted: bool = False) -> str:
    """Which of the five kinds this failure is.

    `retries_exhausted` is the caller's own fact - only the repair loop knows
    whether it had an attempt left - and it only ever *refines* a validation
    failure. A truncation or a budget refusal is not reclassified by it: neither
    was going to be fixed by another attempt, which is precisely why one is not
    marked repairable and the other is never repairable at all.
    """
    if isinstance(exc, BudgetExceededError):
        return BUDGET_REFUSED
    details: dict[str, Any] = getattr(exc, "details", {}) or {}
    if isinstance(exc, LLMError):
        if details.get("stop_reason") == _TRUNCATED_STOP_REASON:
            return OUTPUT_TRUNCATED
        # An `LLMError` carrying validation findings is the application refusing
        # an answer it received, not the transport failing.
        if any(marker in details for marker in _VALIDATION_MARKERS):
            return RETRIES_EXHAUSTED if retries_exhausted else VALIDATION_FAILED
        return PROVIDER_ERROR
    if isinstance(exc, TraceabilityError | CompletenessError):
        return RETRIES_EXHAUSTED if retries_exhausted else VALIDATION_FAILED
    if isinstance(exc, AppError):
        # Everything else the application raised about its own inputs or
        # configuration: an unsatisfiable limit, an uncovered segment, a
        # catalogue over the bound. Not a provider fault and not a budget one.
        return VALIDATION_FAILED
    return UNKNOWN_FAILURE


def failure_details(exc: BaseException, *, retries_exhausted: bool = False) -> dict[str, Any]:
    """The kind, plus whether anything was spent, for a record of the failure.

    `billed` answers the question an operator actually asks of a failed run -
    "did that cost me anything?" - from the provider's own reported usage rather
    than from a guess. `None` means unknown, which is a real third answer: a
    timeout may well have been served and billed before the answer was lost, and
    that is exactly why the budget keeps such a call's reservation.
    """
    kind = classify_failure(exc, retries_exhausted=retries_exhausted)
    details: dict[str, Any] = getattr(exc, "details", {}) or {}
    usage = details.get("usage")
    if kind == BUDGET_REFUSED:
        billed: bool | None = False
    elif isinstance(usage, dict) and any(
        usage.get(key) for key in ("input_tokens", "output_tokens")
    ):
        billed = True
    elif kind in (OUTPUT_TRUNCATED, VALIDATION_FAILED, RETRIES_EXHAUSTED):
        # A response arrived, so it was generated - even where the counts did
        # not survive into `details`.
        billed = True
    else:
        billed = None
    return {FAILURE_REASON: kind, "billed": billed}
