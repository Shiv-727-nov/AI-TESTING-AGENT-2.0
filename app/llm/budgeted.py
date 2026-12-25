"""The project budget, enforced at the provider seam.

A decorator implementing `app.llm.base.LLMProvider` around a real provider. It
reserves against `app.llm.ledger.ProjectBudgetLedger` immediately **before**
delegating, and reconciles afterwards — on success and on failure alike.

**Why here and not in the callers.** The per-run guard lives in
`FlowReconstructionService`, which means it guards exactly the one caller that
remembered to ask for it: audio transcription reaches Gemini through its own
client, and test generation has yet to be written. A guard each caller must opt
into is a guard the next milestone forgets. `app.llm.factory.get_provider`
returns a provider already wrapped in this, so every present and future caller
that goes through the factory is metered by construction, and the budget is
genuinely shared rather than allocated per modality.

**Why a failed call still pays.** A response that arrived and was then rejected —
a truncation, a schema violation — was generated and billed, and the provider
reports its token counts in `LLMError.details["usage"]`. Those are charged. A
failure with no counts at all (auth, timeout, a refused request) keeps its
reservation instead of releasing it: an unknown outcome may well have been
billed, and releasing it would let a run of timeouts reclaim budget it cannot
prove it did not spend. Either way a repair or a retry is a *new* call and makes
its own reservation, so neither can slip past the ceiling.

The wrapper adds no behaviour of its own: `name` is the wrapped provider's name,
every argument is passed through untouched, and the `LLMResult` is returned
unchanged. A provider is still free to be injected directly in a test, which is
how the suite drives the seam without a ledger.
"""

import json
from typing import TYPE_CHECKING, Any

from app.core.errors import LLMError, LLMNotSentError
from collections.abc import Sequence
from app.llm.base import LLMImagePart, LLMProvider, LLMResult, SchemaT
from app.llm.pricing import InputModality, estimate_text_tokens

if TYPE_CHECKING:  # pragma: no cover - typing only
    from app.llm.ledger import ProjectBudgetLedger


def usage_from_error(exc: LLMError) -> dict[str, int] | None:
    """Token counts a provider attached to a failure, if it reported any.

    Returns the counts when the provider did — the call produced output and was
    billed, so it must be charged — or `None` when it did not.

    Shared with `app.transcription.gemini`, which reports the same shape from its
    own direct call, so both paths charge a failed call the same way.
    """
    usage = exc.details.get("usage")
    if not isinstance(usage, dict):
        return None

    def count(value: Any) -> int:
        return value if isinstance(value, int) and not isinstance(value, bool) else 0

    return {
        "input_tokens": count(usage.get("input_tokens")),
        "output_tokens": count(usage.get("output_tokens")),
        "thinking_tokens": count(exc.details.get("thoughts_token_count")),
    }


def is_unbilled_rejection(exc: LLMError) -> bool:
    """Whether the provider rejected the request without generating anything.

    Google does not charge for a request it answers with a 4xx or a 5xx: no
    tokens were produced, so no tokens are billed. When `details` carries such a
    status code the reservation can be released in full and nothing charged.

    The absence of a status code is **not** read as "not billed". A timeout, a
    dropped connection or a cancellation leaves no status and no usage, and the
    request may well have been served and charged before the answer was lost — so
    the caller keeps the reservation instead. Failing closed about money is the
    whole point; releasing speculatively would let a run of timeouts reclaim
    budget it cannot prove it did not spend.
    """
    status_code = exc.details.get("status_code")
    if not isinstance(status_code, int) or isinstance(status_code, bool):
        return False
    return 400 <= status_code < 600


class BudgetedProvider:
    """An `LLMProvider` that cannot exceed the project's cumulative budget."""

    def __init__(self, inner: LLMProvider, ledger: "ProjectBudgetLedger") -> None:
        self._inner = inner
        self._ledger = ledger

    @property
    def name(self) -> str:
        """The wrapped provider's name, so `llm_calls.provider` is unchanged."""
        return self._inner.name

    @property
    def inner(self) -> LLMProvider:
        """The wrapped provider, for a caller that needs the unmetered seam."""
        return self._inner

    def generate_structured(
        self,
        *,
        schema: type[SchemaT],
        prompt: str,
        system: str | None = None,
        model: str | None = None,
        max_output_tokens: int | None = None,
        purpose: str | None = None,
        thinking_level: str | None = None,
        images: Sequence[LLMImagePart] | None = None,
    ) -> LLMResult[SchemaT]:
        """Reserve the worst-case cost, delegate, then reconcile with the real one.

        The reservation prices the ceiling this call may reach — an estimate of
        the prompt's input tokens at the text-input rate, plus the full output
        allowance at the output rate — which is what makes the guard preventive: a
        call is refused when it *could* exceed the budget, not once it has.

        The input estimate is deliberately generous and is admission control
        only; `record` charges the provider's own counts immediately afterwards,
        so an imprecise estimate costs headroom rather than accuracy.
        """
        ceiling = max_output_tokens or self._ledger.default_max_output_tokens
        img_list = tuple(images or ())
        estimated_in = self._estimated_input_tokens(prompt, system, schema) + (len(img_list) * 350)
        reservation = self._ledger.reserve(
            purpose=purpose,
            max_output_tokens=ceiling,
            estimated_input_tokens=estimated_in,
            # Text by default; inline screenshot attachments add an explicit
            # per-image reservation above.
            modality=InputModality.TEXT,
            model=model,
        )
        try:
            call_kwargs: dict[str, Any] = {
                "schema": schema,
                "prompt": prompt,
                "system": system,
                "model": model,
                "max_output_tokens": max_output_tokens,
                "purpose": purpose,
                "thinking_level": thinking_level,
            }
            if img_list:
                call_kwargs["images"] = img_list
            result = self._inner.generate_structured(**call_kwargs)
        except LLMError as exc:
            reported = usage_from_error(exc)
            if isinstance(exc, LLMNotSentError):
                # Refused before any request left this process (a missing key,
                # an unsupported setting): nothing can have been billed. Before
                # R-08 this kept the reservation for ever, so a misconfiguration
                # retried ~80 times used up the whole ceiling.
                self._ledger.record(reservation, usage_known=False, billable=False, sent=False)
            elif reported is not None:
                # A 200 the application then rejected — a truncation, a schema
                # violation. It was generated and billed, so it is charged.
                self._ledger.record(reservation, **reported)
            elif is_unbilled_rejection(exc):
                # A 4xx/5xx: the provider produced nothing and charges nothing.
                self._ledger.record(reservation, usage_known=False, billable=False)
            else:
                # Unknown outcome. The reservation stands: nothing says this call
                # was not served and charged before the answer was lost.
                self._ledger.record(reservation, usage_known=False)
            raise
        except BaseException:
            # A cancellation or a non-`LLMError` fault: the call may have been
            # billed and nothing says otherwise, so the reservation stands.
            self._ledger.record(reservation, usage_known=False)
            raise

        self._ledger.record(
            reservation,
            input_tokens=result.usage.input_tokens,
            output_tokens=result.usage.output_tokens,
            thinking_tokens=int(result.response_metadata.get("thoughts_token_count") or 0),
        )
        return result

    def _estimated_input_tokens(
        self, prompt: str, system: str | None, schema: type | None = None
    ) -> int:
        """Input exposure for the reservation, from everything being sent.

        Including the response schema (R-11): structured output sends it with
        the request and it is billed as input, and for the flow and test
        schemas it is thousands of characters.
        """
        schema_text = ""
        if schema is not None and hasattr(schema, "model_json_schema"):
            try:
                schema_text = json.dumps(schema.model_json_schema(), separators=(",", ":"))
            except (TypeError, ValueError):  # an exotic schema must not block the call
                schema_text = ""
        return estimate_text_tokens(
            f"{system or ''}{prompt}{schema_text}",
            chars_per_token=self._ledger.estimated_chars_per_token,
        )
