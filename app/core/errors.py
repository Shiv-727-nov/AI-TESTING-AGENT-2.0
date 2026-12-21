"""Application error hierarchy.

Every failure raised by pipeline code derives from `AppError` and serializes
to a plain JSON-safe dict via `to_dict()`, shaped for later storage in
`processing_runs.error_details` (JSONB) and `llm_calls.error_type` /
`llm_calls.error_message`.

Never put credentials, API keys or raw document contents in `details`.
"""

from typing import Any


class AppError(Exception):
    """Base class for all application errors.

    `code` is the stable, machine-readable identifier written to stored error
    details; `details` carries structured context for debugging.
    """

    code: str = "app_error"

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details: dict[str, Any] = dict(details or {})

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe representation for `processing_runs.error_details`."""
        return {
            "code": self.code,
            "type": type(self).__name__,
            "message": self.message,
            "details": self.details,
        }

    def __repr__(self) -> str:
        return f"{type(self).__name__}(code={self.code!r}, message={self.message!r})"


class AdapterError(AppError):
    """An input adapter could not read or decode a source document (M2)."""

    code = "adapter_error"


class SegmentationError(AppError):
    """Normalized content could not be turned into valid source segments (M2)."""

    code = "segmentation_error"


class LLMError(AppError):
    """An LLM provider call failed, timed out, or returned unusable output.

    Raised by `app.llm` provider implementations so callers never need to
    catch vendor-specific SDK exceptions.

    `raw_output` carries the provider's rejected text when the failure was the
    model's *output* rather than the transport. A bounded repair round needs
    it: a schema failure is detected before any artifact exists, so without it
    the model is told what was wrong with output it cannot see.

    It is deliberately **not** part of `details`. `details` is serialized by
    `to_dict()` into `processing_runs.error_details`, and raw model output does
    not belong in stored diagnostics — see this module's header. `raw_output`
    lives in memory only, for the length of one repair round, and no
    persistence path reads it.
    """

    code = "llm_error"

    def __init__(
        self,
        message: str,
        *,
        details: dict[str, Any] | None = None,
        raw_output: str | None = None,
    ) -> None:
        super().__init__(message, details=details)
        self.raw_output = raw_output


class LLMNotSentError(LLMError):
    """The call was refused before any request left this process.

    A missing key, an unconfigured model, a setting the model does not accept.
    Nothing reached the provider, so nothing can have been billed, and the
    budget reserved for the call is released in full (review item R-08). Every
    other `LLMError` - a timeout, a dropped connection - may have been served
    and charged before the answer was lost, so its reservation is kept.

    A subclass, so every `except LLMError` still catches it.
    """


class BudgetExceededError(AppError):
    """A reconstruction reached its configured per-run spend ceiling.

    Raised by `app.flow.budget` *before* a provider call, so the call that would
    have exceeded the budget is never made. Deliberately a distinct type rather
    than an `LLMError`: nothing about the provider failed, and the service's
    repair logic must not treat it as bad output — re-asking is another call,
    which is the thing being refused. `details` carries the calls and tokens
    consumed, both limits, and which one was hit.
    """

    code = "budget_exceeded"


class NotFoundError(AppError):
    """A request names a project, document or version that does not exist.

    Raised by a service so a router can answer 404 by mapping the error,
    rather than repeating the lookup itself. Deliberately a distinct type:
    catching a bare `ValueError` at the boundary would also swallow
    `pydantic.ValidationError`, quietly reporting a corrupt stored artifact as
    "not found" instead of failing loudly.
    """

    code = "not_found"


class VersionConflictError(AppError):
    """A write targets an artifact version that is no longer current.

    Optimistic concurrency, using the version numbers the client already has:
    a reviewer who submits an edit against version 2 while someone else has
    already written version 3 is told so, rather than silently overwriting
    that work. `details` carries the version the caller expected and the one
    that is actually current, which is what the eventual 409 response needs.
    """

    code = "version_conflict"


class TraceabilityError(AppError):
    """An AI-generated artifact violates the source traceability contract.

    Raised when a meaningful AI-originated claim carries no `source_refs`, or
    cites a `segment_id` that does not exist for the project. See
    `docs/ARCHITECTURE.md` -> Traceability contract.
    """

    code = "traceability_error"


class TestSuiteValidationError(AppError):
    """A generated test suite is unusable against the flow it was written for (M5).

    The cross-artifact rules traceability cannot see. Traceability asks "does
    every case cite a real *segment*?"; this asks the questions that need the
    approved flow, or the suite as a whole, to answer:

    * a case whose `screen_id` names a screen the approved flow does not
      declare (`TestSuite.unknown_screen_ids`);
    * a suite missing one of the two kinds of case it was asked for.

    Deliberately a distinct type from `TraceabilityError`: a suite can be
    perfectly traceable and still test a screen that does not exist, and a
    router will eventually want to tell those two apart. Like a traceability
    failure this is bad model *output*, so the service treats it as repairable
    and re-asks within its bound.

    `problems` carries **every** problem found, as prompt-ready lines, for the
    repair round — the same split, and the same reason, as
    `CompletenessError.problems` and `LLMError.raw_output`: `details` is
    serialized into `processing_runs.error_details` and is a bounded sample,
    while a repair prompt wants the whole set.
    """

    code = "test_suite_validation_error"

    #: Not a pytest test class, despite the name — the guard keeps importing
    #: this error into a test module from raising a collection warning.
    __test__ = False

    def __init__(
        self,
        message: str,
        *,
        details: dict[str, Any] | None = None,
        problems: list[str] | None = None,
    ) -> None:
        super().__init__(message, details=details)
        self.problems: list[str] = list(problems or [])


class TestSuiteSizeError(TestSuiteValidationError):
    """A generated test suite is too large, or its cases are too long (M5).

    A `TestSuiteValidationError`, so every boundary that maps one maps this —
    but a **deliberately non-repairable** one, which is the whole reason it is a
    distinct type.

    Re-asking cannot be the answer here. A suite that overran its case caps is
    evidence the model was already writing more than was asked for, and the
    repair prompt is *larger* than the original: a real run spent a 16,000-token
    generation producing an oversized suite, then spent a second 16,000-token
    call "repairing" it and hit `MAX_TOKENS` again. Two full-price generations
    bought nothing. Under a fixed LLM budget that is the most expensive possible
    way to fail, so this class fails on the first call instead.

    The fix for an over-cap suite is a smaller request — lower caps, or a
    narrower approved flow — not another attempt at the same one.
    """

    code = "test_suite_size_error"

    __test__ = False


class TestSuiteQualityError(TestSuiteValidationError):
    """A generated test suite is not executable as written (M5.2).

    Structurally valid, fully traceable, correctly sized — and still unusable:
    a step claiming to enter a padded email whose `test_data` has no spaces, a
    lockout case whose only precondition is "use a locked account", an
    `expected_result` of "the system handles this correctly", a developer
    assertion comparing against an identifier the case never defines. A real
    run produced all four.

    A `TestSuiteValidationError`, so every boundary that maps one maps this —
    the API answers 422 with `code: "test_suite_quality_error"` through the
    branch that already existed.

    **Repairable once**, which `TestGenerationService._is_repairable` allows and
    `MAX_REPAIR_ATTEMPTS` bounds at a single re-ask. This reverses the original
    classification, which excluded the class alongside `TestSuiteSizeError` on
    the reasoning that its defects are judgement failures spread across a whole
    suite. Live runs did not bear that out: the failures came back as a handful
    of named cases out of fifty, each with an exact `path` and the offending
    sentence, and a third of them were validator false positives rather than
    defects. A re-ask carrying that list is a correction with something
    specific to fix.
    `TestSuiteSizeError` remains non-repairable, where the original reasoning
    does hold: asking a model that already wrote too much to try again, with a
    larger prompt, is how one truncation becomes two.

    `details` carries the per-case diagnosis (`path`, `test_id`, `kind`,
    `detail`) so a reviewer reading `processing_runs.error_details` knows which
    case to look at and why; `problems` carries the whole set as prompt-ready
    lines, the same split every other suite error here uses.

    Only decidable defects reach this class. `app.testgen.quality` documents
    what it deliberately does not judge, and that uncertainty is left to the
    prompt and to human review rather than being presented as validated.
    """

    code = "test_suite_quality_error"

    __test__ = False


class CompletenessError(AppError):
    """An AI-generated artifact leaves observed source evidence unrepresented.

    The converse of `TraceabilityError`, and deliberately a distinct type.
    Traceability asks "does every claim cite real evidence?" and can only
    inspect the claims that are present; completeness asks "is every piece of
    machine-recorded evidence claimed?" and is the only rule that can notice a
    claim is *missing*. A flow with no actions at all satisfies traceability
    perfectly — see `app.flow.completeness`.

    Like a traceability failure this is bad model *output*, so the service
    treats it as repairable and re-asks within the configured bound.

    `problems` carries **every** problem found, as prompt-ready lines, for the
    repair round. It is deliberately not part of `details`: `details` is
    serialized into `processing_runs.error_details` and caps its list at 50, so
    a run leaving 140 interactions unrepresented stored 50 and told the model
    about 50 — and the 90 it never mentioned could not be fixed. Storage wants a
    bounded sample; a repair prompt wants the whole set. Same split, and same
    reason, as `LLMError.raw_output`.
    """

    code = "completeness_error"

    def __init__(
        self,
        message: str,
        *,
        details: dict[str, Any] | None = None,
        problems: list[str] | None = None,
    ) -> None:
        super().__init__(message, details=details)
        self.problems: list[str] = list(problems or [])
