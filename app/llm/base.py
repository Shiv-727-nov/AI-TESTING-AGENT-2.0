"""Provider-agnostic LLM interfaces.

This module is the seam that flow reconstruction (M3) and test generation (M5)
call through. It defines *only* types and a Protocol — there is no vendor SDK
import, no network call, and no credential handling here. A concrete provider
arrives in a later milestone and must:

* accept a Pydantic model class as the output schema and return a validated
  instance of it (the provider owns schema-constrained decoding),
* raise `app.core.errors.LLMError` instead of vendor exceptions,
* leave retries and timeouts to its SDK client, configured from
  `app.config.Settings` (`llm_timeout_seconds`, `llm_max_retries`).

`LLMResult` deliberately mirrors the `llm_calls` table so a caller can record
an audit row without reshaping anything.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Generic, Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel

#: The structured output contract, e.g. `app.schemas.Flow` or `TestSuite`.
SchemaT = TypeVar("SchemaT", bound=BaseModel)

#: Key a provider sets in `LLMError.details` when the failure is the model's
#: *output* — a schema violation, an unexpected type, or no structured block —
#: rather than an infrastructure failure. Callers use it to decide whether
#: re-prompting could possibly help.
#:
#: Providers must NOT set it for authentication, rate limiting, timeouts,
#: connection failures, a refusal, or a `max_tokens` truncation: none of those
#: is fixed by asking again, and a repair prompt is larger than the original.
REPAIRABLE_OUTPUT = "repairable"


@dataclass(frozen=True)
class LLMImagePart:
    """Provider-agnostic inline image attachment for multimodal calls."""

    data: bytes
    mime_type: str
    label: str = ""


@dataclass(frozen=True)
class LLMUsage:
    """Token accounting for one provider call."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0

    def to_dict(self) -> dict[str, int]:
        """JSON-safe representation for `llm_calls.response_metadata`."""
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_input_tokens": self.cache_read_input_tokens,
            "cache_creation_input_tokens": self.cache_creation_input_tokens,
        }


@dataclass(frozen=True)
class LLMResult(Generic[SchemaT]):
    """A validated structured response, plus what the audit log needs."""

    parsed: SchemaT
    provider: str
    model: str
    usage: LLMUsage = field(default_factory=LLMUsage)
    latency_ms: int | None = None
    stop_reason: str | None = None
    #: Non-sensitive provider echo (request id, effort, ...). Never prompts or keys.
    response_metadata: dict[str, Any] = field(default_factory=dict)
    #: Non-sensitive facts about the request the provider actually made —
    #: endpoint, auth *mode*, project, location, model, output ceiling, thinking
    #: level. Never a prompt, never a key. A caller records it so the audit log
    #: can answer "which endpoint and which limits did this call use?", which it
    #: previously could not: a run believed to be on one endpoint and billed on
    #: another left no trace. Empty for a provider that reports nothing.
    request_metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class LLMProvider(Protocol):
    """What every LLM provider must offer the pipeline."""

    #: Stable provider name recorded in `llm_calls.provider`, e.g. "anthropic".
    name: str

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
        """Generate output validated against `schema`.

        `purpose` is a short label recorded in `llm_calls.purpose`, e.g.
        "flow_reconstruction". Implementations raise `LLMError` on failure,
        including when the response cannot be validated against `schema`.

        `max_output_tokens` and `thinking_level` are per-call budget controls.
        Left unset, each falls back to configuration or to the model's own
        default. `thinking_level` is one of "minimal", "low", "medium", "high";
        a provider whose models expose no such control accepts the argument and
        ignores it, so a caller can pass it without knowing which provider is
        configured. Where a provider *does* honour it, thinking tokens normally
        bill as output and count inside `max_output_tokens` — which is why the
        two are chosen together, per purpose, by the caller.
        """
        ...
