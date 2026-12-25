"""Gemini implementation of the `LLMProvider` seam.

The second vendor-aware module, alongside `app.llm.anthropic`. Everything
specific to the Google GenAI SDK (`google-genai`) stops here: callers depend on
`app.llm.base` and never learn which provider answered.

The SDK is imported inside `_build_client`, not at module scope, so
`import app.llm` stays free of the vendor package (a test asserts this). The
request config and HTTP options are passed as plain dicts, which the SDK
accepts in place of its own types, so nothing but client construction needs
the package.

**Structured output.** The request sets `response_mime_type` to
`application/json` and `response_json_schema` to the output model's JSON
schema, which is Gemini's schema-constrained decoding path. Gemini supports
only a subset of JSON Schema, so `gemini_response_schema` sends a copy trimmed
to that subset: constraints it cannot express (`pattern`, string lengths, array
bounds, defaults) are removed from what the *model* sees, never from what is
*accepted*. The subset is narrower than the keywords the SDK's `JSONSchema` will
parse, because a keyword can be accepted by the parser and then rejected by
constrained decoding — see `_SUPPORTED_SCHEMA_KEYS`. The
returned text is validated with `schema.model_validate_json` against the full
Pydantic model, which stays the final authority — exactly as the Anthropic
SDK's `parse` path validates before handing back `parsed_output`. A response
that fails validation is marked repairable, the same as in the Anthropic
provider, so bounded repair and traceability validation behave identically
whichever provider is configured.

**Failure reporting.** Every SDK or transport failure becomes an `LLMError`
whose message is a fixed, readable classification. For a request the API
rejected, the provider's own structured reason is attached to `details` —
`error.message` and each `fieldViolations` entry's `field` and `description`,
and nothing else from the body. A `400 INVALID_ARGUMENT` otherwise arrives as a
bare status code, which is how an unsupported response-schema keyword once went
unexplained for a whole debugging session. Credentials do not travel in that
structure, and a credential rejection skips it entirely.

Retries and timeouts belong to the SDK client (`http_options.retry_options`,
`http_options.timeout`), so there is no retry loop here. Sampling parameters
are not set, matching the Anthropic provider.
"""

import hashlib
import json
import re
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ValidationError

from app.config import Settings, get_settings
from app.core.errors import LLMError, LLMNotSentError
from app.llm.base import REPAIRABLE_OUTPUT, LLMImagePart, LLMResult, LLMUsage, SchemaT
from app.llm.capabilities import supports_thinking
from app.llm.provider_auth import (
    AUTH_FAILURE_CAUSES,
    RejectionCause,
    classify_rejection,
    mentions_credential,
    message_for,
    redact,
)
from app.llm.truncation import salvage_truncated_json

if TYPE_CHECKING:  # pragma: no cover - typing only, never imported at runtime
    from google.genai import Client

#: Recorded in `llm_calls.provider`.
PROVIDER_NAME = "gemini"

#: The JSON Schema keywords Gemini's `response_json_schema` supports, mirroring
#: the fields of `google.genai.types.JSONSchema` — the SDK's own model of that
#: surface, and the authority `tests/test_provider_schema.py` checks against.
#: Anything else is dropped from the copy sent to the model; Pydantic still
#: enforces it on the response.
#:
#: `prefixItems` was listed here on the strength of a passing mention in the
#: SDK's `items` docstring. It is not a field of `JSONSchema`, and a positional
#: tuple must not be sent; see `app.flow.staged.build_stage1_model`.
#:
#: **`minItems` / `maxItems` are deliberately absent.** Being a field of
#: `JSONSchema` is necessary but not sufficient: the array-length keywords parse
#: and are then rejected *semantically* by schema-constrained decoding once the
#: bound is large. Every stage-1 request carrying `minItems: 15` was refused with
#: a bare `400 INVALID_ARGUMENT` — no `fieldViolations`, because nothing was
#: malformed — while `minItems: 1` and `minItems: 2` had always been accepted by
#: the same model on the same endpoint. The audit log
#: (`llm_calls.request_metadata`) shows the split cleanly: every success was a 5-
#: or 14-segment catalogue, and no larger one ever succeeded.
#:
#: Length bounds therefore join `pattern` and the string lengths as constraints
#: removed from what the *model* sees and kept in what is *accepted* — Pydantic
#: still enforces `min_length`, so a short list is a repairable output failure
#: rather than a request the provider will not take.
_SUPPORTED_SCHEMA_KEYS = frozenset(
    {
        "$id",
        "$defs",
        "$ref",
        "$anchor",
        "type",
        "format",
        "title",
        "description",
        "enum",
        "items",
        "minimum",
        "maximum",
        "anyOf",
        "oneOf",
        "properties",
        "additionalProperties",
        "required",
    }
)
#: Keys whose value is a map of *names* to sub-schemas, not a schema itself.
_SCHEMA_MAPS = frozenset({"$defs", "properties"})

#: Finish reasons meaning the model declined to answer. Asking again with a
#: larger prompt does not fix any of them, so none is repairable.
_DECLINED = frozenset(
    {"SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "LANGUAGE"}
)
_TRUNCATED = "MAX_TOKENS"

#: The one failure message whose error must stay bare. Named so the redaction
#: below is tied to the classification rather than repeating its conditions.
_CREDENTIALS_REJECTED = "provider rejected the credentials"

#: "Not given": fall back to the process-wide settings. Distinct from `None`,
#: which means "this provider holds no key" (the ADC path).
_GLOBAL_SECRET: object = object()

#: Caps on what is copied out of a provider error body. The body is provider
#: prose about *our* request, so it is bounded rather than trusted to stay
#: short or stay on topic.
_MAX_REASON_CHARS = 1024
_MAX_FIELD_VIOLATIONS = 10


#: `llm_calls.request_metadata` / error-detail labels for the endpoint in use.
#: Recorded on every call because a run that silently reached the wrong
#: endpoint is otherwise indistinguishable from one that reached the right
#: one — which is exactly what happened: a reconstruction believed to be on
#: Vertex went to AI Studio, and nothing in the audit log could say so.
ENDPOINT_AI_STUDIO = "ai_studio"
ENDPOINT_VERTEX = "vertex"

#: How the call authenticated. A label, never a credential.
AUTH_API_KEY = "api_key"
AUTH_ADC = "adc"


@dataclass(frozen=True)
class GeminiEndpoint:
    """Which endpoint and credential model a client was built for.

    Carries no secret: the API key is never stored here, only the *fact* that
    one was used. Reported in `llm_calls.request_metadata` and in the details
    of a failed call, so an operator can confirm from the audit log alone which
    endpoint a run actually used.
    """

    endpoint: str
    auth: str
    project: str | None = None
    location: str | None = None

    def to_metadata(self) -> dict[str, Any]:
        return {
            "endpoint": self.endpoint,
            "auth": self.auth,
            "project": self.project,
            "location": self.location,
        }


def resolve_gemini_endpoint(settings: Settings, *, caller: str = PROVIDER_NAME) -> GeminiEndpoint:
    """Decide the endpoint and credential model, and validate that choice.

    Pure: reads settings, raises on a combination that cannot work, and loads
    no SDK. Separated from client construction so the decision can be reported
    and tested without a vendor package or a network.

    Three valid configurations, and **no fall-back between them** — a silent
    fall-back from Vertex to an API key is what sent a run believed to be on
    Vertex to AI Studio instead:

    * `gemini_use_vertex` off — Google AI Studio, which requires a key.
    * Vertex with `gemini_vertex_auth="adc"` — Application Default Credentials.
      No key is read and none is required; a key that happens to be set is
      **not** used, because mixing the two is how the endpoint becomes
      ambiguous. Requires `gemini_project`.
    * Vertex with `gemini_vertex_auth="api_key"` — a Google Cloud API key.
      Requires both `gemini_project` and `gemini_api_key`.
    """
    if not settings.gemini_use_vertex:
        if settings.gemini_api_key is None:
            raise LLMNotSentError(
                f"no API key is configured for the {caller} provider",
                details={"provider": caller, "setting": "GEMINI_API_KEY"},
            )
        return GeminiEndpoint(endpoint=ENDPOINT_AI_STUDIO, auth=AUTH_API_KEY)

    if settings.gemini_vertex_express:
        if settings.gemini_vertex_auth != AUTH_API_KEY:
            raise LLMNotSentError(
                f"{caller} Vertex Express Mode requires GEMINI_VERTEX_AUTH='api_key'",
                details={
                    "provider": caller,
                    "setting": "GEMINI_VERTEX_AUTH",
                    "auth": settings.gemini_vertex_auth,
                },
            )
        if settings.gemini_api_key is None:
            raise LLMNotSentError(
                f"{caller} is configured for Vertex AI Express Mode but no key is set",
                details={
                    "provider": caller,
                    "setting": "GEMINI_API_KEY",
                    "auth": AUTH_API_KEY,
                },
            )
        return GeminiEndpoint(
            endpoint=ENDPOINT_VERTEX,
            auth=AUTH_API_KEY,
            project=None,
            location=None,
        )

    if not settings.gemini_project:
        raise LLMNotSentError(
            f"{caller} is configured for Vertex AI but no project is set",
            details={"provider": caller, "setting": "GEMINI_PROJECT"},
        )

    if settings.gemini_vertex_auth == AUTH_API_KEY and settings.gemini_api_key is None:
        raise LLMNotSentError(
            f"{caller} is configured for Vertex AI with API-key authentication but no key is set",
            details={
                "provider": caller,
                "setting": "GEMINI_API_KEY",
                "auth": AUTH_API_KEY,
            },
        )

    return GeminiEndpoint(
        endpoint=ENDPOINT_VERTEX,
        auth=settings.gemini_vertex_auth,
        project=settings.gemini_project,
        location=settings.gemini_location,
    )


def build_gemini_client(settings: Settings, *, caller: str = PROVIDER_NAME) -> "Client":
    """Construct the Gemini SDK client from settings.

    `resolve_gemini_endpoint` makes and validates the endpoint/credential
    decision first, so a misconfigured environment fails *before* the vendor
    package is imported. This function only turns that decision into SDK
    keyword arguments.

    On the ADC path no `api_key` is passed, which is what lets the SDK use
    Application Default Credentials — the same construction as a bare
    `Client(vertexai=True, project=..., location=...)`. On either key path the
    key is passed explicitly so the SDK never reads some other environment
    variable for it.

    Shared with `app.transcription.gemini` so the project has exactly one
    Gemini credential mechanism. `caller` only labels the error.
    """
    chosen = resolve_gemini_endpoint(settings, caller=caller)

    # The SDK owns retries and timeouts; see the module docstring. Its timeout
    # is in milliseconds, and `attempts` counts the original request, so N
    # retries is N + 1 attempts.
    kwargs: dict[str, Any] = {
        "http_options": {
            "timeout": int(settings.llm_timeout_seconds * 1000),
            "retry_options": {"attempts": settings.llm_max_retries + 1},
        }
    }
    if chosen.endpoint == ENDPOINT_VERTEX:
        kwargs["vertexai"] = True
        if chosen.project:
            kwargs["project"] = chosen.project
        if chosen.location:
            kwargs["location"] = chosen.location
    if chosen.auth == AUTH_API_KEY:
        # Checked by `resolve_gemini_endpoint` on every path that reaches here.
        assert settings.gemini_api_key is not None
        kwargs["api_key"] = settings.gemini_api_key.get_secret_value()

    from google.genai import Client

    return Client(**kwargs)


#: A model may name keywords it wants kept in the copy sent to the provider,
#: by declaring `provider_schema_keep` as a `ClassVar` tuple. Everything in
#: `_SUPPORTED_SCHEMA_KEYS` is kept for every model; this is how one schema asks
#: for a keyword the default reduction drops, **without changing what any other
#: schema sends**.
#:
#: It exists because the reduction is deliberately conservative for a reason
#: that does not generalize. `minItems: 15` was refused by constrained decoding
#: with a bare 400, so the array and string length bounds were all dropped
#: together — but the evidence was only ever about a *large* bound, and
#: `minItems: 1` had always been accepted. A model that needs `minLength: 1` on
#: a field whose empty string a live run actually produced can therefore opt in
#: and carry the risk for its own request alone. See
#: `app.testgen.schemas.GeneratedTestSuite`.
SCHEMA_KEEP_ATTR = "provider_schema_keep"


def schema_fingerprint(sent: dict[str, Any]) -> str:
    """A short, stable digest of the schema a request carried.

    Twelve hex characters of SHA-256 over the canonical JSON form, so two runs
    that sent the same schema produce the same value and a schema that drifted
    produces a different one. The point is comparison, not secrecy: a stored
    failure can be matched against a later success without keeping the whole
    schema, which for a narrowed per-screen model is far larger than the
    diagnostic it would sit in.

    Computed over the **reduced** schema - what the provider was actually sent,
    not what Pydantic would emit - because that is the artifact a provider-side
    rejection is about.
    """
    canonical = json.dumps(sent, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def gemini_response_schema(schema: type[BaseModel]) -> dict[str, Any]:
    """The model's JSON schema, reduced to what Gemini accepts.

    Two adaptations beyond dropping unsupported keywords: `const` becomes a
    one-value `enum` (it pins `Flow.schema_version`), and a sub-schema holding
    `$ref` keeps only `$`-prefixed keys, because Gemini rejects siblings of a
    `$ref` (Pydantic emits a `description` beside one).

    A model may keep extra keywords through `provider_schema_keep`; a model that
    declares none gets a byte-identical copy to the one it got before that
    existed.
    """
    keep = frozenset(getattr(schema, SCHEMA_KEEP_ATTR, ()))
    return _reduce(schema.model_json_schema(), keep=keep)


def _reduce(node: Any, keep: frozenset[str] = frozenset()) -> Any:
    if isinstance(node, list):
        return [_reduce(item, keep) for item in node]
    if not isinstance(node, dict):
        return node

    if "$ref" in node:
        return {key: value for key, value in node.items() if key.startswith("$")}

    reduced: dict[str, Any] = {}
    for key, value in node.items():
        if key == "const":
            if isinstance(value, str | int | float) and not isinstance(value, bool):
                reduced.setdefault("enum", [value])
            continue
        if key == "oneOf":
            # Sent as `anyOf`. Both describe the same values for the unions this
            # project builds — Pydantic emits `oneOf` only for a *discriminated*
            # union, whose members are mutually exclusive by construction, so
            # "exactly one" and "at least one" cannot differ. `anyOf` is the one
            # the whole SDK surface accepts: `google.genai.types.Schema` has an
            # `any_of` field and no `one_of`, and refuses the latter outright
            # (`tests/test_provider_schema.py` judges every schema through that
            # converter). The `response_json_schema` path we actually post on has
            # taken `oneOf` successfully, so this is widening what is compatible,
            # not repairing a live break.
            #
            # Narrowing is never lost: Pydantic validates the response against
            # the real discriminated union, so a value `oneOf` would have refused
            # is still refused on parse.
            reduced.setdefault("anyOf", _reduce(value, keep))
            continue
        if key not in _SUPPORTED_SCHEMA_KEYS and key not in keep:
            continue
        if key in _SCHEMA_MAPS and isinstance(value, dict):
            reduced[key] = {name: _reduce(sub, keep) for name, sub in value.items()}
        else:
            reduced[key] = _reduce(value, keep)
    return reduced


def _safe_context(ctx: Any, *, limit: int = 20) -> dict[str, Any] | None:
    """A validator's `ctx`, reduced to bounded JSON-safe scalars.

    Pydantic puts a validator's own context here, and a built-in one puts the
    bound it checked (`ge`, `max_length`). Both are useful and neither is
    provider text. It is still filtered rather than trusted: only scalars, one
    level of list or dict beneath them, and a cap on each, so a context added
    upstream later cannot grow a stored error without bound. Anything else is
    stringified and clipped.
    """
    if not isinstance(ctx, dict) or not ctx:
        return None

    def scalar(value: Any) -> Any:
        if value is None or isinstance(value, bool | int | float):
            return value
        return str(value)[:200]

    kept: dict[str, Any] = {}
    for key, value in list(ctx.items())[:limit]:
        if isinstance(value, list):
            kept[str(key)] = [
                {str(k): scalar(v) for k, v in item.items()}
                if isinstance(item, dict)
                else scalar(item)
                for item in value[:limit]
            ]
        elif isinstance(value, dict):
            kept[str(key)] = {str(k): scalar(v) for k, v in list(value.items())[:limit]}
        else:
            kept[str(key)] = scalar(value)
    return kept


class GeminiProvider:
    """`LLMProvider` backed by Gemini, on either of its two endpoints.

    `gemini_use_vertex` selects between the Google AI Studio endpoint (the
    default) and Vertex AI; both authenticate with an API key, and everything
    after client construction is identical.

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
        client: "Client | None" = None,
    ) -> None:
        self._settings = settings if settings is not None else get_settings()
        self._client = client

    # --- SDK boundary ---------------------------------------------------------

    def _build_client(self) -> "Client":
        """Construct the SDK client from settings.

        Delegates to `build_gemini_client`, which `app.transcription.gemini`
        also uses, so both capabilities read one set of credentials.
        """
        return build_gemini_client(self._settings, caller=self.name)

    @property
    def client(self) -> "Client":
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
        images: Sequence[LLMImagePart] | None = None,
    ) -> LLMResult[SchemaT]:
        """Generate output validated against `schema`.

        `thinking_level` is Gemini 3's thinking control, sent as
        `thinking_config.thinking_level`. Left unset the model uses its own
        default, which is unbounded and on Gemini 3 consumed 70-97% of the
        output ceiling in this project's own audit log — thinking bills as
        output and is counted *inside* `max_output_tokens`, so an unbounded
        default is both the truncation risk and the bulk of the cost. Callers
        choose it per purpose; `thinking_budget` is deliberately not offered.

        Raises `LLMError` for every failure — SDK exceptions, a blocked or
        declined response, a truncated response, or output that does not
        validate against `schema`.
        """
        model_id = model or self._settings.gemini_model_flow
        ceiling = max_output_tokens or self._settings.llm_max_output_tokens
        # Resolved before the call so a failure reports the same endpoint facts
        # a success does, and so a misconfiguration fails without an SDK import.
        chosen = resolve_gemini_endpoint(self._settings, caller=self.name)
        img_list = tuple(images or ())
        request_metadata = {
            **chosen.to_metadata(),
            "model": model_id,
            "max_output_tokens": ceiling,
            "thinking_level": thinking_level,
            **({"image_count": len(img_list)} if img_list else {}),
        }
        context: dict[str, Any] = {
            "provider": self.name,
            "model": model_id,
            "purpose": purpose,
            "request": request_metadata,
            # Also flat, beside `request`, and not only inside it. `request` is
            # a nested map, which `app.diagnostics` withholds wholesale: its
            # allowlist passes one level of scalars, so a UI-facing diagnostic
            # could never say *which* endpoint refused a call. That is the one
            # fact `GeminiEndpoint` exists to make visible, and a 403 is exactly
            # where it decides the remedy - a Vertex refusal is an IAM grant, an
            # AI Studio refusal is the API key's own restrictions. Closed labels
            # ("vertex"/"ai_studio", "adc"/"api_key"); no credential, no project.
            "endpoint": chosen.endpoint,
            "auth": chosen.auth,
        }

        sent_schema = gemini_response_schema(schema)
        # Which contract this call asked for, and a digest of it. A narrowed
        # per-screen or per-batch model is built at runtime, so "the stage-1
        # schema" is not one fixed thing and a stored failure could not say
        # which shape it had been refused against.
        request_metadata["response_schema"] = schema.__name__
        request_metadata["response_schema_fingerprint"] = schema_fingerprint(sent_schema)
        context["response_schema"] = schema.__name__
        context["response_schema_fingerprint"] = request_metadata["response_schema_fingerprint"]
        config: dict[str, Any] = {
            "max_output_tokens": ceiling,
            "response_mime_type": "application/json",
            "response_json_schema": sent_schema,
        }
        if thinking_level is not None:
            if not supports_thinking(model_id):
                # The capability table says this model has no thinking control
                # at all - an empty tuple, not an unknown - so the field would
                # be rejected or ignored. Refused rather than dropped: a caller
                # that chose a level must not be told nothing happened.
                # `thinking_budget` is deliberately never sent alongside, so
                # the two can never conflict.
                raise LLMNotSentError(
                    f"model {model_id!r} does not support a thinking level, "
                    f"but {thinking_level!r} was requested for purpose "
                    f"{purpose!r}",
                    details={**context, "thinking_level": thinking_level},
                )
            # A plain dict: the SDK validates it into `ThinkingConfig` and
            # accepts the level case-insensitively, so nothing here needs the
            # vendor enum at import time.
            config["thinking_config"] = {"thinking_level": thinking_level}
        if system is not None:
            config["system_instruction"] = system

        contents: Any = prompt
        if img_list:
            from google.genai import types

            parts: list[Any] = [prompt]
            for img in img_list:
                if img.label:
                    parts.append(f"[Attached execution screenshot: {img.label}]")
                parts.append(types.Part.from_bytes(data=img.data, mime_type=img.mime_type))
            contents = parts

        started = time.perf_counter()
        try:
            response = self.client.models.generate_content(
                model=model_id, contents=contents, config=config
            )
        except LLMError:
            # Raised by `_build_client`; already in the right shape.
            raise
        except Exception as exc:
            raise self._as_llm_error(
                exc,
                context,
                credential_configured=self.credential_configured(self._settings),
                # R-R5: this provider's own key, not the process-wide one.
                secret=self._configured_secret(self._settings),
            ) from exc
        latency_ms = int((time.perf_counter() - started) * 1000)

        stop_reason = self._finish_reason(response)
        block_reason = self._block_reason(response)
        text = self._text(response)
        usage = self._usage(getattr(response, "usage_metadata", None))
        # A response that arrives and is then rejected was still generated and
        # still billed. Its token counts go into `details` — plain integers, no
        # prompt and no output — so the audit log can record what a failed call
        # cost. Without this a `MAX_TOKENS` failure, the most expensive outcome
        # there is, records nothing at all.
        spent: dict[str, Any] = {
            "usage": usage.to_dict(),
            "thoughts_token_count": self._thoughts(response),
        }

        if block_reason is not None or stop_reason in _DECLINED:
            raise LLMError(
                "provider declined the request",
                details={
                    **context,
                    **spent,
                    "stop_reason": stop_reason,
                    "block_reason": block_reason,
                },
            )
        if stop_reason == _TRUNCATED:
            # Deliberately NOT marked repairable: see `app.llm.base`. Asking
            # again costs another full generation and the repair prompt is
            # larger than the original, so truncation is a configuration
            # problem — the stage's ceiling or its thinking level — not
            # something a re-ask fixes.
            #
            # **The partial output is no longer thrown away.** This is the most
            # expensive outcome a call has — generated and billed in full — and
            # it used to record only that it happened. `salvage_truncated_json`
            # measures what arrived (which sections completed, how many
            # elements of the one in progress), so "raise the ceiling" comes
            # with a number and a targeted continuation knows where to resume.
            # Nothing is repaired or accepted: the call still fails, because a
            # short collection made syntactically valid is still short.
            #
            # The text itself travels as `raw_output`, outside `details`, for
            # the same reason a schema rejection's does: a repair prompt and
            # the rejected-attempt capture need it and a stored diagnostic must
            # not have it. See `app.core.errors.LLMError`.
            salvaged = salvage_truncated_json(text)
            raise LLMError(
                "provider response hit max_tokens before completing the output",
                details={
                    **context,
                    **spent,
                    "stop_reason": stop_reason,
                    **salvaged.to_metrics(),
                },
                raw_output=text or None,
            )
        if not text:
            raise LLMError(
                "provider returned no structured output",
                details={
                    **context,
                    **spent,
                    "stop_reason": stop_reason,
                    REPAIRABLE_OUTPUT: True,
                },
            )

        try:
            parsed = schema.model_validate_json(text)
        except ValidationError as exc:
            # The model's *output* was unusable — invalid JSON or a schema
            # violation — which is the one failure worth re-prompting.
            raise LLMError(
                "provider output did not match the requested schema",
                details={
                    **context,
                    **spent,
                    "error_type": type(exc).__name__,
                    "stop_reason": stop_reason,
                    REPAIRABLE_OUTPUT: True,
                    "output_problems": self._validation_problems(exc),
                },
                # Outside `details` on purpose: the rejected text is what a
                # repair prompt needs and exactly what a stored error must not
                # contain. See `app.core.errors.LLMError`.
                raw_output=text,
            ) from exc

        return LLMResult(
            parsed=parsed,
            provider=self.name,
            model=getattr(response, "model_version", None) or model_id,
            usage=usage,
            latency_ms=latency_ms,
            stop_reason=stop_reason,
            response_metadata=self._response_metadata(response),
            request_metadata=request_metadata,
        )

    # --- response reading ----------------------------------------------------------

    @staticmethod
    def _enum_name(value: object) -> str | None:
        """An SDK enum (or its string form) as its bare name, e.g. `"STOP"`."""
        if value is None:
            return None
        name = getattr(value, "name", None)
        return name if isinstance(name, str) else str(value)

    @classmethod
    def _finish_reason(cls, response: object) -> str | None:
        candidates = getattr(response, "candidates", None) or []
        if not candidates:
            return None
        return cls._enum_name(getattr(candidates[0], "finish_reason", None))

    @classmethod
    def _block_reason(cls, response: object) -> str | None:
        """Set when the *prompt* was blocked, in which case there is no candidate."""
        feedback = getattr(response, "prompt_feedback", None)
        return cls._enum_name(getattr(feedback, "block_reason", None))

    @staticmethod
    def _text(response: object) -> str | None:
        """The response's text parts (thought parts excluded by the SDK)."""
        text = getattr(response, "text", None)
        return text.strip() if isinstance(text, str) else None

    @staticmethod
    def _usage(usage: object) -> LLMUsage:
        """Map `usage_metadata` onto the audit-log contract.

        Thinking tokens are billed as output, so they are counted in
        `output_tokens`. Gemini reports no cache-write counter.
        """
        if usage is None:
            return LLMUsage()
        output = (getattr(usage, "candidates_token_count", 0) or 0) + (
            getattr(usage, "thoughts_token_count", 0) or 0
        )
        return LLMUsage(
            input_tokens=getattr(usage, "prompt_token_count", 0) or 0,
            output_tokens=output,
            cache_read_input_tokens=getattr(usage, "cached_content_token_count", 0) or 0,
        )

    @staticmethod
    def _thoughts(response: object) -> int | None:
        """`thoughts_token_count`, the cost signal, read defensively.

        Reported separately from `usage` as well as inside it: `output_tokens`
        sums content and thinking because both bill as output, and the split is
        what tells an operator whether a stage is paying for reasoning it does
        not need.
        """
        usage = getattr(response, "usage_metadata", None)
        thoughts = getattr(usage, "thoughts_token_count", None)
        return thoughts if isinstance(thoughts, int) else None

    @staticmethod
    def _response_metadata(response: object) -> dict[str, Any]:
        """Non-sensitive provider echo for `llm_calls.response_metadata`.

        Never prompts, never output, never credentials.
        """
        metadata: dict[str, Any] = {}
        response_id = getattr(response, "response_id", None)
        if isinstance(response_id, str):
            metadata["response_id"] = response_id
        usage = getattr(response, "usage_metadata", None)
        thoughts = getattr(usage, "thoughts_token_count", None)
        if isinstance(thoughts, int):
            metadata["thoughts_token_count"] = thoughts
        return metadata

    # --- failure mapping ----------------------------------------------------------

    @classmethod
    def _as_llm_error(
        cls,
        exc: Exception,
        context: dict[str, Any],
        *,
        credential_configured: bool = True,
        secret: str | None | object = _GLOBAL_SECRET,
    ) -> LLMError:
        """Turn any SDK or transport failure into `LLMError` without leaking secrets.

        As in the Anthropic provider, attributes are read defensively and
        classes are matched by name, so the mapping does not depend on SDK
        constructor signatures. The exception's own message is never copied:
        it can echo the request, and the key is never read here.

        The *parsed* error body is a different thing: `_provider_reason` lifts
        an allowlist of three fields out of it, so a rejected request can say
        which field was rejected.

        **It used to be skipped whenever the message was a credential
        rejection, and that hid a real failure for a whole debugging session.**
        Every 403 was called a credential rejection, so every 403 also lost its
        explanation - and a 30-page PDF reconstruction was refused with "provider
        rejected the credentials" when what Vertex had actually said was `Spend
        cap breached for project: … for service: aiplatform.googleapis.com`. The
        credential was valid: ADC loaded, a token refresh was accepted, and a
        call had succeeded one second earlier in the same run.

        So the body is now always read, and `app.llm.provider_auth.redact`
        passes over it first. That is strictly safer than the skip it replaces:
        the skip protected only the one message it recognised, while redaction
        covers every message, including the ones that were already being
        stored.
        """
        details: dict[str, Any] = {**context, "error_type": type(exc).__name__}

        # `google.genai.errors.APIError` carries the HTTP status as `code` and
        # the gRPC-style status name as `status`, e.g. "RESOURCE_EXHAUSTED".
        status_code = getattr(exc, "code", None)
        if not isinstance(status_code, int) or isinstance(status_code, bool):
            status_code = None
        else:
            details["status_code"] = status_code

        status = getattr(exc, "status", None)
        if isinstance(status, str):
            details["status"] = status

        reason = cls._provider_reason(exc, secret=secret)
        provider_message = reason.get("provider_message")

        # One decision, shared with every other provider: what this refusal
        # actually means. `credential_configured` is the one input the provider
        # cannot supply - it is a fact about our settings, not about the
        # response - and it is what separates "missing" from "invalid".
        cause = cls._cause(
            exc,
            status_code=status_code,
            status=status,
            provider_message=provider_message,
            credential_configured=credential_configured,
        )
        details["rejection_cause"] = cause.value
        details["auth_failure"] = cause in AUTH_FAILURE_CAUSES

        # **The body is withheld when it is about the credential, and only
        # then.** The old rule was "withhold when the message is a credential
        # rejection", and since every 403 was called one, every 403 also lost
        # its explanation - which is how `Spend cap breached` never reached an
        # operator. The rule is now semantic: an authentication cause can echo
        # the key, so its body stays out; a billing, permission, service or
        # model refusal is about the *project* and is reported. Prose that
        # names a credential is withheld whatever the cause, so a provider that
        # echoes one into an unrelated refusal still cannot leak it.
        if cause not in AUTH_FAILURE_CAUSES and not mentions_credential(provider_message):
            details.update(reason)

        # **The reason code is the one part of the body kept whatever the
        # cause.** The rule above withholds a credential refusal's body because
        # prose can echo a key; `provider_reason_code` cannot, being a token
        # from Google's closed `google.rpc.ErrorInfo` vocabulary, checked
        # against `[A-Z][A-Z0-9_]*` before it is stored. Keeping it is how an
        # operator tells `API_KEY_INVALID` from `ACCESS_TOKEN_EXPIRED` - the
        # two refusals a withheld body makes indistinguishable, and which need
        # a new key and a re-authentication respectively.
        if "provider_reason_code" in reason:
            details["provider_reason_code"] = reason["provider_reason_code"]

        return LLMError(message_for(cause, status_code), details=details)

    @staticmethod
    def credential_configured(settings: Settings) -> bool:
        """Whether a credential exists for this configuration to be wrong about.

        True on the ADC path without reading anything: the identity is ambient,
        so "missing" is not a state that path can be in - what it can be is
        unauthorised, which is a different cause with a different fix. On a key
        path it is whether the key is set, never its value.

        **Takes the settings rather than calling `get_settings()`.** The
        provider may have been constructed with its own, and reading the global
        one here reported "no credential is configured" for every refusal such
        a provider received - turning one wrong diagnosis into another.
        """
        if not settings.gemini_use_vertex:
            return settings.gemini_api_key is not None
        if settings.gemini_vertex_auth == AUTH_API_KEY:
            return settings.gemini_api_key is not None
        return True

    @staticmethod
    def _class_names(exc: Exception) -> set[str]:
        """Every class name in the exception's MRO, so a subclass matches too."""
        return {klass.__name__ for klass in type(exc).__mro__}

    @classmethod
    def _failure_message(
        cls,
        exc: Exception,
        status_code: int | None,
        status: str | None,
        *,
        credential_configured: bool = True,
    ) -> str:
        """The operator-facing sentence for one refusal.

        **Kept, and no longer the classifier.** It used to decide the meaning
        of a status code itself, which is how 401 and 403 came to share an
        answer; the decision now belongs to `app.llm.provider_auth` so all
        three providers give one. This remains because the Gemini SDK reports a
        bad *key* as `400 INVALID_ARGUMENT` with reason `API_KEY_INVALID` -
        provider-specific knowledge the shared classifier should not carry -
        and because existing callers and tests name this method.
        """
        cause = cls._cause(
            exc,
            status_code=status_code,
            status=status,
            provider_message=cls._provider_reason(exc).get("provider_message"),
            credential_configured=credential_configured,
        )
        return message_for(cause, status_code)

    @classmethod
    def _cause(
        cls,
        exc: Exception,
        *,
        status_code: int | None,
        status: str | None,
        provider_message: str | None,
        credential_configured: bool,
    ) -> RejectionCause:
        """The shared classification, plus the one thing only Gemini knows.

        Google AI Studio reports a bad *key* as `400 INVALID_ARGUMENT` with
        reason `API_KEY_INVALID` - a provider-specific shape the shared
        classifier should not carry, because no other provider has it.

        **One method, used by both the error path and the message helper.** The
        refinement first lived only in `_failure_message`, which is not the path
        a real call takes, so an invalid key was reported as an ordinary bad
        request by the code that actually runs and as a credential rejection by
        the code that did not.
        """
        cause = classify_rejection(
            status_code=status_code,
            status=status,
            provider_message=provider_message,
            exception_names=cls._class_names(exc),
            credential_configured=credential_configured,
        )
        if cause is RejectionCause.BAD_REQUEST and cls._is_invalid_key(exc):
            return RejectionCause.INVALID_CREDENTIAL
        return cause

    @staticmethod
    def _error_body(exc: Exception) -> dict[str, Any] | None:
        """The `error` object of a structured provider error body, if any.

        `google.genai.errors.APIError` parses the response JSON onto `details`.
        Google wraps the useful part in `{"error": {...}}`; some transports hand
        back the inner object directly, so both shapes resolve here.
        """
        body = getattr(exc, "details", None)
        if not isinstance(body, dict):
            return None
        error = body.get("error")
        return error if isinstance(error, dict) else body

    @staticmethod
    def _configured_secret(settings: Settings | None = None) -> str | None:
        """The key this deployment holds, for redaction only.

        Read so that an exact echo can be removed from provider prose, and
        never stored, logged or returned. `None` on the ADC path, where there
        is no key to echo.
        """
        key = (settings if settings is not None else get_settings()).gemini_api_key
        return key.get_secret_value() if key is not None else None

    @classmethod
    def _is_invalid_key(cls, exc: Exception) -> bool:
        """Whether the structured error body names `API_KEY_INVALID`.

        Only the error's `reason` fields are inspected — never the message.
        """
        error = cls._error_body(exc)
        entries = error.get("details") if error is not None else None
        if not isinstance(entries, Iterable) or isinstance(entries, str | bytes):
            return False
        return any(
            isinstance(entry, dict) and entry.get("reason") == "API_KEY_INVALID"
            for entry in entries
        )

    @staticmethod
    def _clip(text: str) -> str:
        """Bound one copied string, so a chatty body cannot fill a stored error."""
        collapsed = text.strip()
        if len(collapsed) <= _MAX_REASON_CHARS:
            return collapsed
        return f"{collapsed[:_MAX_REASON_CHARS]}…"

    @staticmethod
    def _field_violations(error: dict[str, Any]) -> list[dict[str, Any]]:
        """`fieldViolations` from every `google.rpc` entry in the error body."""
        entries = error.get("details")
        if not isinstance(entries, list):
            return []
        found: list[dict[str, Any]] = []
        for entry in entries:
            violations = entry.get("fieldViolations") if isinstance(entry, dict) else None
            if isinstance(violations, list):
                found += [item for item in violations if isinstance(item, dict)]
        return found

    @staticmethod
    def _error_info_reason(error: dict[str, Any]) -> str | None:
        """`reason` from the `google.rpc.ErrorInfo` entry of the error body.

        Google puts a machine-readable token there - `API_KEY_SERVICE_BLOCKED`,
        `SERVICE_DISABLED`, `API_KEY_INVALID`, `BILLING_DISABLED` - beside the
        prose, and this provider read only the prose. On 2026-12-20 a
        `flow_reconstruction_document_screens` call was refused with 403 and
        `reason: API_KEY_SERVICE_BLOCKED`; nothing in the message matched a
        phrase, so the cause fell back to the generic "lacks permission for it",
        while the body had said precisely which permission and for which
        consumer project.

        A closed vocabulary of SCREAMING_SNAKE tokens: not prose, so a provider
        rewording a sentence cannot change it, and it carries no credential.
        Clipped and character-checked anyway, because it is still a field of a
        response body rather than something this project wrote.
        """
        entries = error.get("details")
        if not isinstance(entries, list):
            return None
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            if not str(entry.get("@type", "")).endswith("google.rpc.ErrorInfo"):
                continue
            reason = entry.get("reason")
            if isinstance(reason, str) and re.fullmatch(r"[A-Z][A-Z0-9_]{0,63}", reason.strip()):
                return reason.strip()
        return None

    @classmethod
    def _provider_reason(
        cls, exc: Exception, *, secret: str | None | object = _GLOBAL_SECRET
    ) -> dict[str, Any]:
        """The provider's own account of why it rejected the request.

        Without this a `400 INVALID_ARGUMENT` arrives as nothing but its status
        code, and a response schema the API will not accept is
        indistinguishable from any other bad request — a real failure that cost
        a debugging session, because the one thing that identified it (`Unknown
        name "prefixItems"`) was thrown away here.

        Only the *structured* body is read, never `str(exc)` and never
        `exc.message`: what is copied is provider prose naming a field of our
        request (`error.message`) and the paths it objected to
        (`fieldViolations[].field` / `.description`). Credentials, headers,
        cookies and request bodies do not appear in this structure — the key
        travels in a header the SDK never reflects into an error — and both
        strings are clipped, so nothing unbounded reaches
        `processing_runs.error_details`.

        `_as_llm_error` skips this entirely for a credential rejection.
        """
        error = cls._error_body(exc)
        if error is None:
            return {}

        # The provider's own key when the caller passed it (R-R5); the global
        # settings only for a caller that has no provider instance.
        chosen = cls._configured_secret() if secret is _GLOBAL_SECRET else secret
        key = chosen if isinstance(chosen, str) else None

        reason: dict[str, Any] = {}
        message = error.get("message")
        if isinstance(message, str) and message.strip():
            # Redacted before it is clipped or stored. The body is not believed
            # to carry credentials - the key travels in a header the SDK never
            # reflects - and this is the belt to that braces, now that the
            # message is kept for *every* refusal rather than only the ones
            # previously thought safe.
            reason["provider_message"] = cls._clip(redact(message, key) or "")

        violations = []
        for entry in cls._field_violations(error)[:_MAX_FIELD_VIOLATIONS]:
            # Redacted too: `description` is provider prose like `message`.
            violation = {
                name: cls._clip(redact(entry[name], key) or "")
                for name in ("field", "description")
                if isinstance(entry.get(name), str) and entry[name].strip()
            }
            if violation:
                violations.append(violation)
        if violations:
            reason["field_violations"] = violations

        code = cls._error_info_reason(error)
        if code is not None:
            reason["provider_reason_code"] = code

        return reason

    @staticmethod
    def _validation_problems(exc: ValidationError, *, limit: int = 20) -> list[dict[str, Any]]:
        """Schema problems as location, type, message and a validator's context.

        Pydantic's `input` field is deliberately dropped: it echoes the model's
        output, which does not belong in a stored error.

        `ctx` is kept, which `input` is not, and the difference is who wrote it.
        `input` is the provider's text; `ctx` is the *validator's* own summary
        of what it refused, written by this project - for instance the
        per-screen shortfall `app.flow.staged.build_stage1_model` raises when a
        draft declares fewer elements than the capture recorded controls. That
        turned a diagnosis which existed only inside a 2,000-character sentence
        into data a UI and a repair prompt can both read. Bounded like
        everything else here, and dropped entirely when a validator supplied
        none, so the shape for every other error is unchanged.
        """
        problems: list[dict[str, Any]] = []
        for error in exc.errors()[:limit]:
            problem: dict[str, Any] = {
                "path": ".".join(str(part) for part in error["loc"]),
                "type": error["type"],
                "message": error["msg"],
            }
            context = _safe_context(error.get("ctx"))
            if context:
                problem["ctx"] = context
            problems.append(problem)
        return problems
