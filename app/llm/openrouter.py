"""OpenRouter implementation of the `LLMProvider` seam.

OpenRouter exposes an OpenAI-compatible Chat Completions API in front of many
vendors, so this provider drives it with the official OpenAI Python SDK
(`openai`) pointed at `OPENROUTER_BASE_URL`. Everything specific to that SDK
stops here: callers depend on `app.llm.base` and never learn which provider —
or which upstream vendor — answered.

The SDK is imported inside `_build_client`, not at module scope, so
`import app.llm` stays free of the vendor package (a test asserts this).

**Structured output.** Every request sets `response_format` to
`{"type": "json_schema", ...}` carrying the output model's JSON schema, and
asks OpenRouter to `require_parameters`, so it routes only to upstream
endpoints that honour `response_format` rather than silently dropping it.
`strict` is **off**: OpenAI-style strict mode demands that every property be
required, which `Flow` (with its optional, defaulted fields) is not, and
OpenRouter's upstreams disagree on what strict even permits. The schema is
therefore a firm hint rather than a guarantee, and the returned text is
turned into the model with `schema.model_validate_json` — the same step the
Gemini provider takes and the Anthropic SDK takes inside `parse`, because the
seam's contract is that `parsed` is an instance of `schema`. Invalid JSON or a
schema violation is marked repairable, so the flow service's own re-check,
traceability validation, bounded repair and persistence rules apply exactly
as they do for the other providers.

**Errors in a 200.** OpenRouter can report a failure inside a successful HTTP
response — an `error` body with no `choices`, or a choice whose
`finish_reason` is `"error"`. Both are raised as non-repairable `LLMError`s.

Retries and timeouts belong to the SDK client (`max_retries`, `timeout`), so
there is no retry loop here. Sampling parameters are not set, matching the
other providers.
"""

import re
import time
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from app.config import Settings, get_settings
from app.core.errors import LLMError, LLMNotSentError
from app.llm.base import REPAIRABLE_OUTPUT, LLMResult, LLMUsage, SchemaT
from app.llm.provider_auth import AUTH_FAILURE_CAUSES, classify_rejection

if TYPE_CHECKING:  # pragma: no cover - typing only, never imported at runtime
    from openai import OpenAI

#: Recorded in `llm_calls.provider`.
PROVIDER_NAME = "openrouter"

#: OpenRouter's OpenAI-compatible endpoint.
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

#: Recorded as the model when none is configured, so the failed call's audit
#: row never names a model that was not asked for.
_UNCONFIGURED_MODEL = "unconfigured"

#: A whole response wrapped in one Markdown code fence, e.g. ```json ... ```.
_CODE_FENCE = re.compile(r"^```[A-Za-z]*\s*\n(.*)\n\s*```$", re.DOTALL)


class OpenRouterProvider:
    """`LLMProvider` backed by OpenRouter's OpenAI-compatible API.

    The SDK client is built on first use, not in `__init__`, so the provider
    can be constructed (and injected) in an environment with no API key.

    `client` is injectable so tests can drive the SDK boundary without a
    network, a key, or monkeypatching.
    """

    name = PROVIDER_NAME

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        client: "OpenAI | None" = None,
    ) -> None:
        self._settings = settings if settings is not None else get_settings()
        self._client = client

    # --- SDK boundary ---------------------------------------------------------

    def _build_client(self) -> "OpenAI":
        """Construct the SDK client from settings.

        The key is validated *before* the SDK import, so a misconfigured
        environment fails without loading the vendor package. It is passed
        explicitly, so the SDK never falls back to `OPENAI_API_KEY`. A blank
        value — what `.env.example` ships — counts as missing.
        """
        api_key = self._settings.openrouter_api_key
        if api_key is None or not api_key.get_secret_value().strip():
            raise LLMNotSentError(
                "no API key is configured for the openrouter provider",
                details={"provider": self.name, "setting": "OPENROUTER_API_KEY"},
            )

        from openai import OpenAI

        return OpenAI(
            api_key=api_key.get_secret_value(),
            base_url=OPENROUTER_BASE_URL,
            # The SDK owns retries and timeouts; see the module docstring.
            timeout=self._settings.llm_timeout_seconds,
            max_retries=self._settings.llm_max_retries,
        )

    @property
    def client(self) -> "OpenAI":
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
        OpenRouter fronts many vendors with incompatible reasoning controls, so
        there is no one parameter to map it onto. A caller can therefore pass
        the argument without knowing which provider is configured.

        Raises `LLMError` for every failure — no model configured, SDK
        exceptions, an error reported inside the response, a refusal or
        content filter, a truncated response, or output that does not validate
        against `schema`.
        """
        _ = thinking_level
        model_id = (model or self._settings.openrouter_model_flow or "").strip()
        context: dict[str, Any] = {
            "provider": self.name,
            "model": model_id or _UNCONFIGURED_MODEL,
            "purpose": purpose,
        }
        if not model_id:
            raise LLMNotSentError(
                "no model is configured for the openrouter provider",
                details={**context, "setting": "OPENROUTER_MODEL_FLOW"},
            )

        messages: list[dict[str, str]] = []
        if system is not None:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        kwargs: dict[str, Any] = {
            "model": model_id,
            "messages": messages,
            "max_tokens": max_output_tokens or self._settings.llm_max_output_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": schema.__name__,
                    "strict": False,
                    "schema": schema.model_json_schema(),
                },
            },
            # OpenRouter-specific routing: never send the request to an
            # upstream that would ignore `response_format`.
            "extra_body": {"provider": {"require_parameters": True}},
        }

        started = time.perf_counter()
        try:
            response = self.client.chat.completions.create(**kwargs)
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

        choices = getattr(response, "choices", None) or []
        if not choices:
            raise self._embedded_error(response, context)

        choice = choices[0]
        stop_reason = getattr(choice, "finish_reason", None)
        message = getattr(choice, "message", None)
        details: dict[str, Any] = {**context, "stop_reason": stop_reason}

        if stop_reason == "error":
            raise self._embedded_error(response, context, stop_reason=stop_reason)
        if stop_reason == "content_filter" or getattr(message, "refusal", None):
            raise LLMError("provider declined the request", details=details)
        if stop_reason == "length":
            raise LLMError(
                "provider response hit max_tokens before completing the output",
                details=details,
            )

        text = self._text(getattr(message, "content", None))
        if not text:
            raise LLMError(
                "provider returned no structured output",
                details={**details, REPAIRABLE_OUTPUT: True},
            )

        try:
            parsed = schema.model_validate_json(text)
        except ValidationError as exc:
            # The model's *output* was unusable — invalid JSON or a schema
            # violation — which is the one failure worth re-prompting.
            raise LLMError(
                "provider output did not match the requested schema",
                details={
                    **details,
                    "error_type": type(exc).__name__,
                    REPAIRABLE_OUTPUT: True,
                    "output_problems": self._validation_problems(exc),
                },
            ) from exc

        return LLMResult(
            parsed=parsed,
            provider=self.name,
            model=getattr(response, "model", None) or model_id,
            usage=self._usage(getattr(response, "usage", None)),
            latency_ms=latency_ms,
            stop_reason=stop_reason,
            response_metadata=self._response_metadata(response),
        )

    # --- response reading ----------------------------------------------------------

    @staticmethod
    def _text(content: object) -> str | None:
        """The message text, without a Markdown code fence around it.

        With `strict` off some upstream models wrap JSON in a ```json fence.
        Removing that wrapper is extraction, not validation: what is inside is
        still judged by `model_validate_json`.
        """
        if not isinstance(content, str):
            return None
        text = content.strip()
        fenced = _CODE_FENCE.match(text)
        return fenced.group(1).strip() if fenced else text

    @staticmethod
    def _extra(response: object, key: str) -> Any:
        """A field OpenRouter adds beyond the OpenAI response model.

        The SDK's models keep unknown fields; they are read by attribute first
        and then from `model_extra`, whichever the SDK version exposes.
        """
        value = getattr(response, key, None)
        if value is None:
            extra = getattr(response, "model_extra", None)
            if isinstance(extra, dict):
                value = extra.get(key)
        return value

    @classmethod
    def _embedded_error(
        cls, response: object, context: dict[str, Any], *, stop_reason: str | None = None
    ) -> LLMError:
        """An error OpenRouter reported inside an HTTP 200.

        Only the numeric code is kept; the upstream message is not copied.
        """
        details: dict[str, Any] = {**context, "stop_reason": stop_reason}
        error = cls._extra(response, "error")
        code = error.get("code") if isinstance(error, dict) else getattr(error, "code", None)
        if isinstance(code, int) and not isinstance(code, bool):
            details["status_code"] = code
            return LLMError(cls._failure_message(set(), code), details=details)
        if error is None and stop_reason is None:
            return LLMError(
                "provider returned no structured output",
                details={**details, REPAIRABLE_OUTPUT: True},
            )
        return LLMError("provider call failed", details=details)

    @staticmethod
    def _usage(usage: object) -> LLMUsage:
        """Map the OpenAI-shaped `usage` object onto the audit-log contract.

        `completion_tokens` already includes any reasoning tokens. Cache
        counters live under `prompt_tokens_details` and are absent unless the
        upstream reports them.
        """
        if usage is None:
            return LLMUsage()
        details = getattr(usage, "prompt_tokens_details", None)
        return LLMUsage(
            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(usage, "completion_tokens", 0) or 0,
            cache_read_input_tokens=getattr(details, "cached_tokens", 0) or 0,
            cache_creation_input_tokens=getattr(details, "cache_write_tokens", 0) or 0,
        )

    @classmethod
    def _response_metadata(cls, response: object) -> dict[str, Any]:
        """Non-sensitive provider echo for `llm_calls.response_metadata`.

        The generation id and the upstream vendor OpenRouter routed to. Never
        prompts, never output, never credentials.
        """
        metadata: dict[str, Any] = {}
        response_id = getattr(response, "id", None)
        if isinstance(response_id, str):
            metadata["response_id"] = response_id
        upstream = cls._extra(response, "provider")
        if isinstance(upstream, str):
            metadata["upstream_provider"] = upstream
        return metadata

    # --- failure mapping ----------------------------------------------------------

    @classmethod
    def _as_llm_error(cls, exc: Exception, context: dict[str, Any]) -> LLMError:
        """Turn any SDK failure into `LLMError` without leaking secrets.

        As in the other providers, attributes are read defensively and classes
        are matched by name, so the mapping does not depend on SDK constructor
        signatures. The exception's own message is never copied: it can echo
        the upstream response, and the key is never read here.
        """
        details: dict[str, Any] = {**context, "error_type": type(exc).__name__}

        status_code = getattr(exc, "status_code", None)
        if not isinstance(status_code, int) or isinstance(status_code, bool):
            status_code = None
        else:
            details["status_code"] = status_code

        request_id = getattr(exc, "request_id", None)
        if isinstance(request_id, str):
            details["request_id"] = request_id

        names = {klass.__name__ for klass in type(exc).__mro__}

        # **The cause is shared; the sentence stays this provider's own.**
        # OpenRouter distinguishes things the shared classifier cannot - "no
        # provider endpoint is available" at 503, "insufficient credits" at 402 -
        # and those messages are better than a generic one, so they are kept.
        # What is shared is the *cause*, so `app.diagnostics` branches on one
        # vocabulary across providers and a 403 is never read as a credential
        # problem. See `app.llm.provider_auth`.
        cause = classify_rejection(
            status_code=status_code,
            status=None,
            provider_message=None,
            exception_names=names,
            credential_configured=cls.credential_configured(get_settings()),
        )
        details["rejection_cause"] = cause.value
        details["auth_failure"] = cause in AUTH_FAILURE_CAUSES

        return LLMError(cls._failure_message(names, status_code), details=details)

    @staticmethod
    def credential_configured(settings: Settings) -> bool:
        """Whether a credential is configured for this provider.

        See the Gemini and Anthropic providers' methods of the same name: one
        question, asked the same way of each, so `classify_rejection` can tell
        a missing credential from a rejected one.
        """
        return settings.openrouter_api_key is not None

    @staticmethod
    def _failure_message(names: set[str], status_code: int | None) -> str:
        # Timeout first: the SDK's `APITimeoutError` subclasses
        # `APIConnectionError`.
        if names & {"APITimeoutError", "TimeoutError"} or status_code == 408:
            return "provider request timed out"
        if names & {"APIConnectionError", "ConnectionError"}:
            return "could not connect to the provider"
        if status_code == 401 or "AuthenticationError" in names:
            return "provider rejected the credentials"
        if status_code == 402:
            return "provider account has insufficient credits"
        if status_code == 403 or "PermissionDeniedError" in names:
            return "provider refused the request (permissions or moderation)"
        if status_code == 429 or "RateLimitError" in names:
            return "provider rate limit exceeded"
        if status_code == 503:
            return "no provider endpoint is available for the request"
        if isinstance(status_code, int) and status_code >= 500:
            return "provider returned a server error"
        if isinstance(status_code, int):
            return f"provider rejected the request ({status_code})"
        return "provider call failed"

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
