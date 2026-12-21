"""Anthropic implementation of the `LLMProvider` seam.

The **only** vendor-aware module in the codebase. Everything specific to the
Anthropic SDK stops here: callers depend on `app.llm.base` and never learn
which provider answered.

The SDK is imported inside `_build_client`, not at module scope, so
`import app.llm` stays free of the vendor package (a test asserts this).

Structured output uses `client.messages.parse(output_format=...)`, which is
the SDK's schema-constrained path: it derives a JSON schema from the Pydantic
model, sends it as `output_config.format`, and returns a `ParsedMessage` whose
`parsed_output` is already validated against that model. We do not hand-build
the schema payload and we do not parse free text.

Retries and timeouts belong to the SDK client (`max_retries`, `timeout`), so
there is no retry loop here. Sampling parameters are deliberately not set:
`temperature`, `top_p` and `top_k` are rejected with a 400 on the configured
default model (`claude-opus-5`), where thinking is on by default.
"""

import time
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from app.config import Settings, get_settings
from app.core.errors import LLMError, LLMNotSentError
from app.llm.base import REPAIRABLE_OUTPUT, LLMResult, LLMUsage, SchemaT
from app.llm.provider_auth import AUTH_FAILURE_CAUSES, classify_rejection

if TYPE_CHECKING:  # pragma: no cover - typing only, never imported at runtime
    from anthropic import Anthropic

#: Recorded in `llm_calls.provider`.
PROVIDER_NAME = "anthropic"


class AnthropicProvider:
    """`LLMProvider` backed by the Anthropic Messages API.

    The SDK client is built on first use, not in `__init__`, so the provider
    can be constructed (and injected) in an environment with no API key — the
    same contract `app.config` documents for `llm_api_key`.

    `client` is injectable so tests can drive the SDK boundary without a
    network, a key, or monkeypatching.
    """

    name = PROVIDER_NAME

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        client: "Anthropic | None" = None,
    ) -> None:
        self._settings = settings if settings is not None else get_settings()
        self._client = client

    # --- SDK boundary ---------------------------------------------------------

    def _build_client(self) -> "Anthropic":
        """Construct the SDK client from settings.

        The SDK is imported here rather than at module scope to keep `app.llm`
        vendor-free at import time, and the key is validated *before* that
        import: a misconfigured environment should fail without paying for the
        import, and nothing should load the vendor package merely to report a
        missing setting.
        """
        api_key = self._settings.llm_api_key
        if api_key is None:
            raise LLMNotSentError(
                "no API key is configured for the anthropic provider",
                details={"provider": self.name, "setting": "LLM_API_KEY"},
            )

        from anthropic import Anthropic

        return Anthropic(
            api_key=api_key.get_secret_value(),
            # The SDK owns retries and timeouts; see the module docstring.
            timeout=self._settings.llm_timeout_seconds,
            max_retries=self._settings.llm_max_retries,
        )

    @property
    def client(self) -> "Anthropic":
        if self._client is None:
            self._client = self._build_client()
        return self._client

    # --- the Protocol ----------------------------------------------------------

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
    ) -> LLMResult[SchemaT]:
        """Generate output validated against `schema`.

        `thinking_level` is accepted for the Protocol and deliberately ignored:
        Anthropic has no equivalent level control, and inventing a mapping onto
        a thinking *budget* would silently change behaviour on a model where
        thinking is already on by default. A caller can therefore pass the
        argument without knowing which provider is configured.

        Raises `LLMError` for every failure — SDK exceptions, a refusal, a
        truncated response, or output the SDK could not validate.
        """
        _ = thinking_level
        model_id = model or self._settings.llm_model_flow
        max_tokens = max_output_tokens or self._settings.llm_max_output_tokens
        context: dict[str, Any] = {
            "provider": self.name,
            "model": model_id,
            "purpose": purpose,
        }

        kwargs: dict[str, Any] = {
            "model": model_id,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
            "output_format": schema,
        }
        if system is not None:
            kwargs["system"] = system

        started = time.perf_counter()
        try:
            response = self.client.messages.parse(**kwargs)
        except LLMError:
            # Raised by `_build_client`; already in the right shape.
            raise
        except Exception as exc:
            raise self._as_llm_error(exc, context) from exc
        latency_ms = int((time.perf_counter() - started) * 1000)
        # Once a response exists the call was served, and any tokens it
        # produced are billed even if what follows rejects it. The counts ride
        # on every error raised from here on, so the budget charges them
        # (review item R-09: these failures used to be charged nothing).
        if getattr(response, "usage", None) is not None:
            context = {**context, "usage": self._usage(response.usage).to_dict()}

        parsed = getattr(response, "parsed_output", None)
        stop_reason = getattr(response, "stop_reason", None)

        if parsed is None:
            # A refusal or a truncation is not fixed by asking again, so only a
            # plain missing structured block is marked repairable.
            details: dict[str, Any] = {**context, "stop_reason": stop_reason}
            if stop_reason not in ("refusal", "max_tokens"):
                details[REPAIRABLE_OUTPUT] = True
            raise LLMError(self._no_output_message(stop_reason), details=details)
        if not isinstance(parsed, schema):
            raise LLMError(
                "provider returned output of an unexpected type",
                details={**context, "expected": schema.__name__, REPAIRABLE_OUTPUT: True},
            )

        return LLMResult(
            parsed=parsed,
            provider=self.name,
            model=getattr(response, "model", model_id) or model_id,
            usage=self._usage(getattr(response, "usage", None)),
            latency_ms=latency_ms,
            stop_reason=stop_reason,
            response_metadata=self._response_metadata(response),
        )

    # --- mapping ----------------------------------------------------------------

    @staticmethod
    def _no_output_message(stop_reason: str | None) -> str:
        if stop_reason == "refusal":
            return "provider declined the request"
        if stop_reason == "max_tokens":
            return "provider response hit max_tokens before completing the output"
        return "provider returned no structured output"

    @staticmethod
    def _usage(usage: object) -> LLMUsage:
        """Map the SDK `Usage` object onto the audit-log contract.

        Cache counters are absent on responses that neither read nor wrote the
        cache, so each is coerced to 0.
        """
        if usage is None:
            return LLMUsage()
        return LLMUsage(
            input_tokens=getattr(usage, "input_tokens", 0) or 0,
            output_tokens=getattr(usage, "output_tokens", 0) or 0,
            cache_read_input_tokens=getattr(usage, "cache_read_input_tokens", 0) or 0,
            cache_creation_input_tokens=getattr(usage, "cache_creation_input_tokens", 0) or 0,
        )

    @staticmethod
    def _response_metadata(response: object) -> dict[str, Any]:
        """Non-sensitive provider echo for `llm_calls.response_metadata`.

        Never prompts, never output, never credentials.
        """
        metadata: dict[str, Any] = {}
        request_id = getattr(response, "_request_id", None)
        if request_id is not None:
            metadata["request_id"] = request_id
        return metadata

    @classmethod
    def _as_llm_error(cls, exc: Exception, context: dict[str, Any]) -> LLMError:
        """Turn any SDK failure into `LLMError` without leaking secrets.

        Attributes are read defensively rather than by exception class, so the
        mapping does not depend on the SDK's exception constructor signatures.
        The API key is never read here, and the SDK does not echo it in error
        messages.
        """
        details: dict[str, Any] = {**context, "error_type": type(exc).__name__}

        if isinstance(exc, ValidationError):
            # The SDK validates the response against the requested schema, so a
            # ValidationError means the *model's output* was unusable, not that
            # the provider failed. That is the one SDK-raised failure worth
            # re-prompting. Keyed on the pydantic type rather than on SDK
            # exception names, which would break on an SDK upgrade.
            details[REPAIRABLE_OUTPUT] = True
            details["output_problems"] = cls._validation_problems(exc)

        status_code = getattr(exc, "status_code", None)
        if isinstance(status_code, int):
            details["status_code"] = status_code

        request_id = getattr(exc, "request_id", None)
        if isinstance(request_id, str):
            details["request_id"] = request_id

        # **The cause is shared; the sentence may be provider-specific.**
        # `app.llm.provider_auth` decides what a refusal *means* for every
        # provider, so a 403 is never read as a credential problem and
        # `app.diagnostics` can branch on one vocabulary. The message below
        # stays this provider's own, because it knows things the shared
        # classifier should not - see `app.llm.provider_auth` for why the
        # three clients previously disagreed about the same status codes.
        cause = classify_rejection(
            status_code=status_code,
            status=None,
            provider_message=None,
            exception_names={klass.__name__ for klass in type(exc).__mro__},
            credential_configured=cls.credential_configured(get_settings()),
        )
        details["rejection_cause"] = cause.value
        details["auth_failure"] = cause in AUTH_FAILURE_CAUSES

        return LLMError(cls._failure_message(exc, status_code), details=details)

    @staticmethod
    def _validation_problems(exc: ValidationError, *, limit: int = 20) -> list[dict[str, Any]]:
        """Schema problems as location/type/message only.

        Pydantic's `input` field is deliberately dropped: it echoes the model's
        output, which does not belong in a stored error.
        """
        return [
            {
                "path": ".".join(str(part) for part in error["loc"]),
                "type": error["type"],
                "message": error["msg"],
            }
            for error in exc.errors()[:limit]
        ]

    @staticmethod
    def credential_configured(settings: Settings) -> bool:
        """Whether a credential is configured for this provider.

        The one input `classify_rejection` cannot get from a response: it
        separates "no credential is configured" from "the provider did not
        recognise the one we sent". Reads whether the key is set, never its
        value.
        """
        # `llm_api_key`, which is the name `app.config` documents for this
        # provider's credential - see `_build_client`, which reads the same one.
        return settings.llm_api_key is not None

    @staticmethod
    def _failure_message(exc: Exception, status_code: int | None) -> str:
        name = type(exc).__name__
        if isinstance(exc, ValidationError):
            return "provider output did not match the requested schema"
        if name == "APITimeoutError":
            return "provider request timed out"
        if name == "APIConnectionError":
            return "could not connect to the provider"
        if status_code == 401 or name == "AuthenticationError":
            return "provider rejected the credentials"
        if status_code == 429 or name == "RateLimitError":
            return "provider rate limit exceeded"
        if isinstance(status_code, int) and status_code >= 500:
            return "provider returned a server error"
        if isinstance(status_code, int):
            return f"provider rejected the request ({status_code})"
        return "provider call failed"
