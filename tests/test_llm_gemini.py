"""Gemini provider tests.

No real API call is made anywhere: the SDK boundary is injected as a fake
client, so these tests need neither a key nor a network.

**This module never imports `google.genai` in-process**, for the same reason
`tests/test_llm_anthropic.py` never imports `anthropic`: `sys.modules` is
shared across the pytest session, and `import app.llm` is promised to load no
vendor SDK. Everything that needs the real SDK runs in a subprocess. The
provider maps failures by class name and duck-typed `code` / `status`, so a
locally-built exception drives the identical code path;
`test_real_sdk_errors_map_in_a_clean_interpreter` covers the genuine classes.
"""

import json
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.config import Settings
from app.core.errors import LLMError
from app.llm.base import REPAIRABLE_OUTPUT, LLMProvider
from app.llm.budgeted import BudgetedProvider
from app.llm.factory import get_provider
from app.llm.gemini import (
    _MAX_FIELD_VIOLATIONS,
    _MAX_REASON_CHARS,
    GeminiProvider,
    gemini_response_schema,
    resolve_gemini_endpoint,
    schema_fingerprint,
)
from app.schemas.flow import Flow
from tests.flow_fixtures import canonical_flow, without_stage_provenance

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SECRET = "AIza-gemini-super-secret-value"


class Answer(BaseModel):
    value: str


class Constrained(BaseModel):
    """Constraints Gemini's schema subset cannot carry, but Pydantic enforces."""

    code: str = Field(pattern=r"^[A-Z]{3}$", min_length=3, max_length=3)
    note: str = "default"


def run_python(code: str) -> str:
    """Run `code` in a clean interpreter and return its stdout."""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def settings(**overrides: Any) -> Settings:
    """Settings built explicitly, never from the developer's .env."""
    base: dict[str, Any] = {
        "llm_provider": "gemini",
        "gemini_api_key": SECRET,
        "gemini_model_flow": "gemini-3.8-flash",
        "llm_timeout_seconds": 123.5,
        "llm_max_retries": 4,
        "llm_max_output_tokens": 4321,
        # Single-call: these tests script one whole `Flow` per call. The
        # staged default is exercised by `tests/test_flow_staged.py`.
        "flow_staged_generation": False,
    }
    return Settings(_env_file=None, **(base | overrides))  # type: ignore[arg-type]


def sdk_error(
    name: str,
    *,
    code: int | None = None,
    status: str | None = None,
    details: Any = None,
    bases: tuple[type, ...] = (Exception,),
) -> Exception:
    """An exception shaped like `google.genai.errors.APIError`, SDK-free."""
    exc = type(name, bases, {})(f"{code} {status}. leaked-server-text")
    if code is not None:
        exc.code = code  # type: ignore[attr-defined]
    if status is not None:
        exc.status = status  # type: ignore[attr-defined]
    if details is not None:
        exc.details = details  # type: ignore[attr-defined]
    return exc


class FakeEnum:
    """Stands in for the SDK's `FinishReason` / `BlockedReason` enums."""

    def __init__(self, name: str) -> None:
        self.name = name


class FakeUsage:
    def __init__(self, **kwargs: Any) -> None:
        self.prompt_token_count = kwargs.get("prompt_token_count", 1200)
        self.candidates_token_count = kwargs.get("candidates_token_count", 800)
        self.thoughts_token_count = kwargs.get("thoughts_token_count", 50)
        self.cached_content_token_count = kwargs.get("cached_content_token_count", 64)


class FakeCandidate:
    def __init__(self, finish_reason: str | None) -> None:
        self.finish_reason = FakeEnum(finish_reason) if finish_reason else None


class FakeFeedback:
    def __init__(self, block_reason: str | None) -> None:
        self.block_reason = FakeEnum(block_reason) if block_reason else None


class FakeResponse:
    def __init__(
        self,
        text: str | None,
        *,
        finish_reason: str | None = "STOP",
        block_reason: str | None = None,
        model_version: str | None = "gemini-3.8-flash",
        response_id: str | None = "resp_abc123",
        usage: Any = None,
    ) -> None:
        self.text = text
        self.candidates = [FakeCandidate(finish_reason)] if finish_reason else []
        self.prompt_feedback = FakeFeedback(block_reason) if block_reason else None
        self.model_version = model_version
        self.response_id = response_id
        self.usage_metadata = usage if usage is not None else FakeUsage()


class FakeModels:
    """Records `generate_content` kwargs and returns (or raises) what was scripted."""

    def __init__(self, result: Any) -> None:
        self.result = result
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class FakeClient:
    def __init__(self, result: Any) -> None:
        self.models = FakeModels(result)


def ok(payload: Any = None, **response_kwargs: Any) -> FakeResponse:
    body = payload if payload is not None else {"value": "hello"}
    return FakeResponse(json.dumps(body), **response_kwargs)


def provider_for(result: Any, **setting_overrides: Any) -> GeminiProvider:
    return GeminiProvider(settings=settings(**setting_overrides), client=FakeClient(result))


def call(provider: GeminiProvider, schema: type[BaseModel] = Answer, **kwargs: Any) -> Any:
    return provider.generate_structured(schema=schema, prompt=kwargs.pop("prompt", "p"), **kwargs)


def sent(provider: GeminiProvider) -> dict[str, Any]:
    return provider.client.models.calls[-1]  # type: ignore[attr-defined]


# --- 1. the seam and configuration --------------------------------------------------------


def test_provider_satisfies_the_protocol() -> None:
    assert isinstance(GeminiProvider(settings=settings()), LLMProvider)


def test_provider_name_is_stable() -> None:
    assert GeminiProvider(settings=settings()).name == "gemini"


def test_constructing_the_provider_makes_no_sdk_client() -> None:
    """A provider must be constructible with no key and no network."""
    provider = GeminiProvider(settings=settings(gemini_api_key=None))
    assert provider._client is None


def test_factory_returns_gemini_when_configured() -> None:
    """Metered by default, so the provider arrives wrapped.

    The project-wide ledger is enforced at the seam rather than in each caller,
    which is what makes transcript, audio and test generation share one budget.
    `metered=False` is the escape hatch for a test that wants the bare provider.
    """
    configured = settings()
    provider = get_provider(configured)
    assert isinstance(provider, BudgetedProvider)
    assert isinstance(provider.inner, GeminiProvider)
    assert provider.name == "gemini", "the wrapper reports the wrapped name"
    assert provider.inner._settings is configured

    bare = get_provider(configured, metered=False)
    assert isinstance(bare, GeminiProvider)


def test_factory_still_returns_anthropic_by_default() -> None:
    provider = get_provider(Settings(_env_file=None))  # type: ignore[call-arg]
    assert provider.name == "anthropic"


def test_client_is_built_with_the_configured_timeout_retries_and_key() -> None:
    """Timeout is sent in milliseconds; `attempts` counts the original request."""
    code = """
import google.genai
recorded = {}
class Client:
    def __init__(self, **kwargs):
        recorded.update(kwargs)
        recorded['calls'] = recorded.get('calls', 0) + 1
google.genai.Client = Client
from app.config import Settings
from app.llm.gemini import GeminiProvider
provider = GeminiProvider(settings=Settings(
    _env_file=None, gemini_api_key='__SECRET__', llm_timeout_seconds=123.5, llm_max_retries=4,
))
provider.client
provider.client
options = recorded['http_options']
print(options['timeout'], options['retry_options']['attempts'],
      recorded['api_key'] == '__SECRET__', recorded['calls'])
""".replace("__SECRET__", SECRET)
    assert run_python(code) == "123500 5 True 1", "and built exactly once"


def test_zero_retries_means_a_single_attempt() -> None:
    code = """
import google.genai
recorded = {}
google.genai.Client = lambda **kwargs: recorded.update(kwargs)
from app.config import Settings
from app.llm.gemini import GeminiProvider
GeminiProvider(settings=Settings(_env_file=None, gemini_api_key='k', llm_max_retries=0))._build_client()
print(recorded['http_options']['retry_options']['attempts'])
"""
    assert run_python(code) == "1"


def test_the_default_path_sends_no_vertex_arguments() -> None:
    """Google AI Studio stays the default: no `vertexai`, no project, no location."""
    code = """
import google.genai
recorded = {}
google.genai.Client = lambda **kwargs: recorded.update(kwargs)
from app.config import Settings
from app.llm.gemini import GeminiProvider
GeminiProvider(settings=Settings(_env_file=None, gemini_api_key='k'))._build_client()
print(sorted(k for k in recorded if k in ('vertexai', 'project', 'location')))
"""
    assert run_python(code) == "[]"


def test_vertex_client_is_built_with_the_project_location_and_key() -> None:
    """Vertex with explicit API-key auth pins project and location, and passes the key."""
    code = """
import google.genai
recorded = {}
google.genai.Client = lambda **kwargs: recorded.update(kwargs)
from app.config import Settings
from app.llm.gemini import GeminiProvider
GeminiProvider(settings=Settings(
    _env_file=None,
    gemini_api_key='__SECRET__',
    gemini_use_vertex=True,
    gemini_vertex_auth='api_key',
    gemini_project='ai-testing-agent-509802',
    gemini_location='global',
    llm_timeout_seconds=123.5,
    llm_max_retries=4,
))._build_client()
print(recorded['vertexai'], recorded['project'], recorded['location'],
      recorded['api_key'] == '__SECRET__',
      recorded['http_options']['timeout'],
      recorded['http_options']['retry_options']['attempts'])
""".replace("__SECRET__", SECRET)
    expected = "True ai-testing-agent-509802 global True 123500 5"
    assert run_python(code) == expected, "retry and timeout are shared by both endpoints"


def test_vertex_express_mode_omits_project_and_location() -> None:
    """Vertex Express Mode sends only vertexai=True and api_key=..., matching Google's Express SDK pattern."""
    code = """
import google.genai
recorded = {}
google.genai.Client = lambda **kwargs: recorded.update(kwargs)
from app.config import Settings
from app.llm.gemini import GeminiProvider
GeminiProvider(settings=Settings(
    _env_file=None,
    gemini_api_key='__SECRET__',
    gemini_use_vertex=True,
    gemini_vertex_auth='api_key',
    gemini_vertex_express=True,
    gemini_project='ignored-project',
    gemini_location='global',
))._build_client()
print(recorded.get('vertexai'), recorded.get('api_key') == '__SECRET__', 'project' in recorded, 'location' in recorded)
""".replace("__SECRET__", SECRET)
    assert run_python(code) == "True True False False"


def test_vertex_express_mode_requires_api_key_auth() -> None:
    provider = GeminiProvider(
        settings=settings(
            gemini_use_vertex=True,
            gemini_vertex_express=True,
            gemini_vertex_auth="adc",
        )
    )
    with pytest.raises(LLMError, match="GEMINI_VERTEX_AUTH='api_key'") as exc:
        call(provider)
    assert exc.value.details["setting"] == "GEMINI_VERTEX_AUTH"


def test_the_vertex_adc_path_passes_no_api_key() -> None:
    """ADC is the default Vertex credential model, and it must stay keyless.

    The SDK only uses Application Default Credentials when no `api_key` is
    passed, so passing one is what silently turned ADC off. This is the same
    construction as a bare `Client(vertexai=True, project=..., location=...)`.
    """
    code = """
import google.genai
recorded = {}
google.genai.Client = lambda **kwargs: recorded.update(kwargs)
from app.config import Settings
from app.llm.gemini import GeminiProvider
GeminiProvider(settings=Settings(
    _env_file=None, gemini_use_vertex=True, gemini_project='p', gemini_location='asia-south1',
))._build_client()
print('api_key' in recorded, 'credentials' in recorded,
      recorded['vertexai'], recorded['project'], recorded['location'])
"""
    assert run_python(code) == "False False True p asia-south1"


def test_vertex_adc_ignores_a_key_that_happens_to_be_set() -> None:
    """No silent fall-back: on the ADC path a configured key is not used.

    An operator with a leftover `GEMINI_API_KEY` must still get ADC, because a
    key quietly taking precedence is how a run believed to be on one credential
    model ran on another.
    """
    code = """
import google.genai
recorded = {}
google.genai.Client = lambda **kwargs: recorded.update(kwargs)
from app.config import Settings
from app.llm.gemini import GeminiProvider
GeminiProvider(settings=Settings(
    _env_file=None, gemini_api_key='leftover', gemini_use_vertex=True,
    gemini_vertex_auth='adc', gemini_project='p',
))._build_client()
print('api_key' in recorded)
"""
    assert run_python(code) == "False"


def test_vertex_adc_needs_no_key_at_all() -> None:
    """Constructing the ADC client with no key configured must not raise."""
    provider = GeminiProvider(
        settings=settings(gemini_api_key=None, gemini_use_vertex=True, gemini_project="p")
    )
    chosen = resolve_gemini_endpoint(provider._settings)

    assert (chosen.endpoint, chosen.auth) == ("vertex", "adc")
    assert chosen.project == "p"


def test_vertex_api_key_mode_without_a_key_names_the_setting() -> None:
    """The explicit key mode fails loudly rather than falling back to ADC."""
    provider = GeminiProvider(
        settings=settings(
            gemini_api_key=None,
            gemini_use_vertex=True,
            gemini_vertex_auth="api_key",
            gemini_project="p",
        )
    )
    with pytest.raises(LLMError, match="API-key authentication but no key is set") as exc:
        call(provider)
    assert exc.value.details["setting"] == "GEMINI_API_KEY"
    assert exc.value.details["auth"] == "api_key"


def test_vertex_location_defaults_to_global() -> None:
    code = """
import google.genai
recorded = {}
google.genai.Client = lambda **kwargs: recorded.update(kwargs)
from app.config import Settings
from app.llm.gemini import GeminiProvider
GeminiProvider(settings=Settings(
    _env_file=None, gemini_use_vertex=True, gemini_project='p',
))._build_client()
print(recorded['location'])
"""
    assert run_python(code) == "global"


def test_vertex_without_a_project_raises_llm_error_naming_the_setting() -> None:
    provider = GeminiProvider(settings=settings(gemini_use_vertex=True, gemini_project=None))
    with pytest.raises(LLMError, match="no project is set") as exc:
        call(provider)
    assert exc.value.details == {"provider": "gemini", "setting": "GEMINI_PROJECT"}


def test_vertex_without_a_project_fails_without_loading_the_sdk() -> None:
    code = """
import sys
from app.config import Settings
from app.core.errors import LLMError
from app.llm.gemini import GeminiProvider
try:
    GeminiProvider(settings=Settings(
        _env_file=None, gemini_api_key='k', gemini_use_vertex=True,
    ))._build_client()
except LLMError:
    pass
print('google.genai' in sys.modules)
"""
    assert run_python(code) == "False"


# --- thinking level and per-call ceilings ---------------------------------------
#
# Thinking bills as output and is counted inside `max_output_tokens`, so these
# two controls are what keep a stage's cost bounded. A real run truncated
# because neither was set: one global 16,000 ceiling, and thinking at the
# model's own unbounded default taking 70-97% of it.


def sent_config(provider: GeminiProvider) -> dict[str, Any]:
    return provider.client.models.calls[-1]["config"]  # type: ignore[attr-defined]


def test_no_thinking_config_is_sent_when_no_level_is_asked_for() -> None:
    """Absent means "the model's default": the key is not sent at all."""
    provider = provider_for(ok())
    call(provider)

    assert "thinking_config" not in sent_config(provider)


def test_thinking_level_reaches_the_request_config() -> None:
    provider = provider_for(ok())
    call(provider, thinking_level="low")

    assert sent_config(provider)["thinking_config"] == {"thinking_level": "low"}


@pytest.mark.parametrize("level", ["minimal", "low", "medium", "high"])
def test_every_thinking_level_is_passed_through_verbatim(level: str) -> None:
    provider = provider_for(ok())
    call(provider, thinking_level=level)

    assert sent_config(provider)["thinking_config"]["thinking_level"] == level


def test_thinking_budget_is_never_sent() -> None:
    """The levels are the control; a token budget is the older interface."""
    provider = provider_for(ok())
    call(provider, thinking_level="low")

    assert "thinking_budget" not in sent_config(provider)["thinking_config"]


def test_the_sdk_accepts_the_thinking_config_dict_we_build() -> None:
    """The dict is validated by the real SDK, in a subprocess so no SDK is imported here."""
    code = """
from google.genai import types
config = types.GenerateContentConfig.model_validate(
    {"max_output_tokens": 10, "thinking_config": {"thinking_level": "low"}}
)
print(config.thinking_config.thinking_level.name, config.max_output_tokens)
"""
    assert run_python(code) == "LOW 10"


def test_the_per_call_ceiling_overrides_the_configured_default() -> None:
    provider = provider_for(ok())
    call(provider, max_output_tokens=777)

    assert sent_config(provider)["max_output_tokens"] == 777


def test_request_metadata_reports_the_endpoint_and_the_limits() -> None:
    """What the audit log needs to answer "which endpoint, under which ceiling?"."""
    provider = provider_for(ok())
    result = call(provider, max_output_tokens=9000, thinking_level="low")

    assert result.request_metadata == {
        "endpoint": "ai_studio",
        "auth": "api_key",
        "project": None,
        "location": None,
        "model": "gemini-3.8-flash",
        "max_output_tokens": 9000,
        "thinking_level": "low",
        # And which response contract was asked for. The staged paths build
        # theirs at runtime, so the purpose alone does not identify the shape.
        "response_schema": "Answer",
        "response_schema_fingerprint": result.request_metadata["response_schema_fingerprint"],
    }


def test_request_metadata_fingerprints_the_schema_that_was_sent() -> None:
    """Stable for one schema, different for another, and over the sent copy."""
    first = provider_for(ok())
    call(first, schema=Answer)
    again = provider_for(ok())
    call(again, schema=Answer)
    other = provider_for(ok({"code": "ABC"}))
    call(other, schema=Constrained)

    one = sent(first)["config"]["response_json_schema"]
    assert schema_fingerprint(one) == schema_fingerprint(
        sent(again)["config"]["response_json_schema"]
    ), "the same schema fingerprints the same way"
    assert schema_fingerprint(one) != schema_fingerprint(
        sent(other)["config"]["response_json_schema"]
    ), "a different schema does not"
    assert len(schema_fingerprint(one)) == 12
    # Computed over the reduced copy that was actually posted, not over
    # Pydantic's own schema, because that is the artifact a provider refuses.
    assert schema_fingerprint(one) == schema_fingerprint(gemini_response_schema(Answer))


def test_the_schema_fingerprint_carries_no_schema_body() -> None:
    """A digest, not a copy: nothing of the request's contents crosses."""
    provider = provider_for(ok())
    result = call(provider)
    fingerprint = result.request_metadata["response_schema_fingerprint"]

    assert set(fingerprint) <= set("0123456789abcdef")
    assert "value" not in fingerprint and "Answer" not in fingerprint


def test_request_metadata_never_carries_the_key() -> None:
    provider = provider_for(ok())
    result = call(provider, thinking_level="low")

    assert SECRET not in json.dumps(result.request_metadata)
    assert SECRET not in json.dumps(result.response_metadata)


def test_vertex_request_metadata_names_the_project_and_location() -> None:
    provider = GeminiProvider(
        settings=settings(
            gemini_api_key=None,
            gemini_use_vertex=True,
            gemini_project="ai-testing-agent-509802",
            gemini_location="asia-south1",
        ),
        client=FakeClient(ok()),
    )
    result = call(provider)

    assert result.request_metadata["endpoint"] == "vertex"
    assert result.request_metadata["auth"] == "adc"
    assert result.request_metadata["project"] == "ai-testing-agent-509802"
    assert result.request_metadata["location"] == "asia-south1"


# --- what a failed call must still record ---------------------------------------


def test_a_truncated_response_records_what_it_spent() -> None:
    """MAX_TOKENS is the most expensive outcome there is, and it was recording nothing."""
    usage = FakeUsage(
        prompt_token_count=2324, candidates_token_count=1660, thoughts_token_count=14340
    )
    provider = provider_for(FakeResponse('{"value": "cut', finish_reason="MAX_TOKENS", usage=usage))

    with pytest.raises(LLMError, match="hit max_tokens") as exc:
        call(provider, purpose="flow_transcript_extract", thinking_level="low")

    details = exc.value.details
    assert details["stop_reason"] == "MAX_TOKENS"
    assert details["usage"]["input_tokens"] == 2324
    assert details["usage"]["output_tokens"] == 1660 + 14340, "thinking bills as output"
    assert details["thoughts_token_count"] == 14340
    assert details["request"]["thinking_level"] == "low"
    assert REPAIRABLE_OUTPUT not in details, "truncation is never repairable"


def test_a_schema_violation_records_what_it_spent() -> None:
    provider = provider_for(ok({"wrong": "shape"}, usage=FakeUsage(candidates_token_count=900)))

    with pytest.raises(LLMError, match="did not match the requested schema") as exc:
        call(provider)

    assert exc.value.details["usage"]["output_tokens"] == 900 + 50
    assert exc.value.details[REPAIRABLE_OUTPUT] is True


def test_the_missing_project_is_reported_on_the_keyless_vertex_path() -> None:
    """With ADC a key is irrelevant, so the project is the only thing missing."""
    provider = GeminiProvider(
        settings=settings(gemini_api_key=None, gemini_use_vertex=True, gemini_project=None)
    )
    with pytest.raises(LLMError, match="no project is set") as exc:
        call(provider)
    assert exc.value.details["setting"] == "GEMINI_PROJECT"


def test_the_ai_studio_path_still_requires_a_key() -> None:
    """ADC is a Vertex-only credential model; the default endpoint is unchanged."""
    provider = GeminiProvider(settings=settings(gemini_api_key=None))
    with pytest.raises(LLMError, match="no API key is configured") as exc:
        call(provider)
    assert exc.value.details == {"provider": "gemini", "setting": "GEMINI_API_KEY"}


def test_google_api_key_is_accepted_as_an_alias(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Vertex key is a Google Cloud key, which operators export as GOOGLE_API_KEY."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", SECRET)
    configured = Settings(_env_file=None)
    assert configured.gemini_api_key is not None
    assert configured.gemini_api_key.get_secret_value() == SECRET
    assert SECRET not in repr(configured)


def test_the_anthropic_key_is_never_read_as_a_google_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", SECRET)
    assert Settings(_env_file=None).gemini_api_key is None


def test_no_hand_rolled_retry_loop_exists() -> None:
    source = (PROJECT_ROOT / "app" / "llm" / "gemini.py").read_text(encoding="utf-8")
    for banned in ("for attempt in", "while True", "time.sleep", "backoff"):
        assert banned not in source, f"{banned!r} suggests a hand-rolled retry loop"


# --- 2. missing and secret API key ---------------------------------------------------------


def test_missing_api_key_raises_llm_error_naming_the_setting() -> None:
    provider = GeminiProvider(settings=settings(gemini_api_key=None))
    with pytest.raises(LLMError, match="no API key is configured for the gemini provider") as exc:
        call(provider)
    assert exc.value.details == {"provider": "gemini", "setting": "GEMINI_API_KEY"}


def test_an_anthropic_key_is_never_used_for_gemini() -> None:
    """Switching provider must not send one vendor's credential to another."""
    provider = GeminiProvider(settings=settings(gemini_api_key=None, llm_api_key=SECRET))
    with pytest.raises(LLMError, match="no API key"):
        call(provider)


def test_missing_key_fails_without_loading_the_sdk() -> None:
    code = """
import sys
from app.config import Settings
from app.core.errors import LLMError
from app.llm.gemini import GeminiProvider
try:
    GeminiProvider(settings=Settings(_env_file=None, gemini_api_key=None))._build_client()
except LLMError:
    pass
print('google.genai' in sys.modules)
"""
    assert run_python(code) == "False"


def test_settings_keep_the_key_secret() -> None:
    configured = settings()
    assert SECRET not in repr(configured)
    assert SECRET not in str(configured.model_dump())
    assert configured.gemini_api_key is not None
    assert configured.gemini_api_key.get_secret_value() == SECRET


def test_the_api_key_never_appears_in_an_error() -> None:
    provider = provider_for(sdk_error("ClientError", code=400, status="INVALID_ARGUMENT"))
    with pytest.raises(LLMError) as exc:
        call(provider)
    rendered = json.dumps(exc.value.to_dict()) + str(exc.value)
    assert SECRET not in rendered
    assert "leaked-server-text" not in rendered, "the SDK's own message is never copied"


# --- 3. the request -----------------------------------------------------------------------------


def test_prompt_system_and_json_mode_are_sent() -> None:
    provider = provider_for(ok())
    call(provider, prompt="the prompt", system="the system")

    request = sent(provider)
    assert request["contents"] == "the prompt"
    assert request["config"]["system_instruction"] == "the system"
    assert request["config"]["response_mime_type"] == "application/json"
    assert request["config"]["response_json_schema"] == gemini_response_schema(Answer)


def test_system_is_omitted_when_not_given() -> None:
    provider = provider_for(ok())
    call(provider)
    assert "system_instruction" not in sent(provider)["config"]


def test_model_and_max_tokens_default_from_the_gemini_settings() -> None:
    provider = provider_for(ok(), gemini_model_flow="gemini-3.7-flash")
    call(provider)
    assert sent(provider)["model"] == "gemini-3.7-flash"
    assert sent(provider)["config"]["max_output_tokens"] == 4321


def test_the_anthropic_model_setting_is_never_used() -> None:
    provider = provider_for(ok(), llm_model_flow="claude-opus-5")
    call(provider)
    assert sent(provider)["model"] == "gemini-3.8-flash"


def test_model_and_max_tokens_can_be_overridden_per_call() -> None:
    provider = provider_for(ok())
    call(provider, model="gemini-3.6-flash", max_output_tokens=99)
    assert sent(provider)["model"] == "gemini-3.6-flash"
    assert sent(provider)["config"]["max_output_tokens"] == 99


@pytest.mark.parametrize("sampling", ["temperature", "top_p", "top_k"])
def test_no_sampling_parameters_are_sent(sampling: str) -> None:
    provider = provider_for(ok())
    call(provider)
    assert sampling not in sent(provider)["config"]


# --- 4. the schema sent to Gemini ------------------------------------------------------------


def _keys(node: Any) -> set[str]:
    if isinstance(node, dict):
        return set(node) | {k for value in node.values() for k in _keys(value)}
    if isinstance(node, list):
        return {k for item in node for k in _keys(item)}
    return set()


def test_unsupported_keywords_are_removed_from_the_sent_schema() -> None:
    reduced = gemini_response_schema(Constrained)
    assert not _keys(reduced) & {"pattern", "minLength", "maxLength", "default", "const"}
    assert set(reduced["properties"]) == {"code", "note"}, "property names are never filtered"


def test_ref_subschemas_carry_no_siblings() -> None:
    def refs(node: Any) -> list[dict[str, Any]]:
        if isinstance(node, dict):
            own = [node] if "$ref" in node else []
            return own + [r for value in node.values() for r in refs(value)]
        if isinstance(node, list):
            return [r for item in node for r in refs(item)]
        return []

    found = refs(gemini_response_schema(Flow))
    assert found, "the Flow schema uses $ref"
    assert all(all(key.startswith("$") for key in ref) for ref in found)


def test_const_becomes_a_one_value_enum() -> None:
    reduced = gemini_response_schema(Flow)
    assert reduced["properties"]["schema_version"]["enum"] == [1]


def test_the_flow_schema_keeps_its_structure() -> None:
    reduced = gemini_response_schema(Flow)
    original = Flow.model_json_schema()
    assert set(reduced["$defs"]) == set(original["$defs"])
    assert reduced["required"] == original["required"]


def test_pydantic_still_enforces_what_gemini_cannot() -> None:
    """Trimming the sent schema never loosens what is accepted."""
    provider = provider_for(ok({"code": "not-three-uppercase"}))
    with pytest.raises(LLMError, match="did not match the requested schema") as exc:
        call(provider, Constrained)
    assert exc.value.details[REPAIRABLE_OUTPUT] is True


# --- 5. successful generation and structured JSON ------------------------------------------


def test_successful_call_returns_the_validated_model() -> None:
    result = call(provider_for(ok({"value": "hello"})))

    assert isinstance(result.parsed, Answer)
    assert result.parsed.value == "hello"
    assert result.provider == "gemini"
    assert result.model == "gemini-3.8-flash"
    assert result.stop_reason == "STOP"
    assert result.latency_ms is not None and result.latency_ms >= 0


def test_the_reported_model_version_wins_over_the_requested_id() -> None:
    result = call(provider_for(ok(model_version="gemini-3.8-flash-002")))
    assert result.model == "gemini-3.8-flash-002"


def test_a_missing_model_version_falls_back_to_the_requested_id() -> None:
    assert call(provider_for(ok(model_version=None))).model == "gemini-3.8-flash"


def test_a_full_flow_round_trips() -> None:
    """The M3 contract: the canonical flow comes back as an equal `Flow`."""
    flow = canonical_flow()
    result = call(provider_for(ok(flow.model_dump(mode="json"))), Flow)
    assert result.parsed == flow


def test_surrounding_whitespace_is_tolerated() -> None:
    response = FakeResponse('\n  {"value": "x"}  \n')
    assert call(provider_for(response)).parsed.value == "x"


def test_usage_is_mapped_onto_the_audit_contract() -> None:
    usage = call(provider_for(ok())).usage
    assert usage.input_tokens == 1200
    assert usage.output_tokens == 850, "thinking tokens are billed as output"
    assert usage.cache_read_input_tokens == 64
    assert usage.cache_creation_input_tokens == 0


def test_absent_usage_counters_become_zero() -> None:
    usage_object = FakeUsage(
        prompt_token_count=None,
        candidates_token_count=None,
        thoughts_token_count=None,
        cached_content_token_count=None,
    )
    usage = call(provider_for(ok(usage=usage_object))).usage
    assert usage.to_dict() == {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 0,
    }


def test_response_metadata_holds_ids_and_counts_only() -> None:
    result = call(provider_for(ok()))
    assert result.response_metadata == {"response_id": "resp_abc123", "thoughts_token_count": 50}
    assert "hello" not in json.dumps(result.response_metadata)


# --- 6. unusable output --------------------------------------------------------------------------


def test_invalid_json_is_repairable() -> None:
    provider = provider_for(FakeResponse('{"value": '))
    with pytest.raises(LLMError, match="did not match the requested schema") as exc:
        call(provider)
    assert exc.value.details[REPAIRABLE_OUTPUT] is True
    assert exc.value.details["output_problems"][0]["type"] == "json_invalid"


def test_schema_violation_is_repairable_with_structured_problems() -> None:
    provider = provider_for(ok({"wrong": "shape"}))
    with pytest.raises(LLMError) as exc:
        call(provider)

    details = exc.value.details
    assert details[REPAIRABLE_OUTPUT] is True
    assert details["error_type"] == "ValidationError"
    problems = {(p["path"], p["type"]) for p in details["output_problems"]}
    assert ("value", "missing") in problems
    assert all(set(p) == {"path", "type", "message"} for p in details["output_problems"])


def test_validation_problems_drop_the_echoed_model_output() -> None:
    provider = provider_for(ok({"value": 12345678}))
    with pytest.raises(LLMError) as exc:
        call(provider)
    assert "12345678" not in json.dumps(exc.value.details)


def test_a_schema_violation_carries_the_rejected_text() -> None:
    """A repair round needs the output itself; a problem list cannot convey it."""
    provider = provider_for(ok({"wrong": "shape"}))
    with pytest.raises(LLMError) as exc:
        call(provider)
    assert exc.value.raw_output == '{"wrong": "shape"}'


def test_invalid_json_carries_the_rejected_text() -> None:
    """The malformed text is exactly what needs correcting, so it is kept verbatim."""
    provider = provider_for(FakeResponse('{"value": '))
    with pytest.raises(LLMError) as exc:
        call(provider)
    assert exc.value.raw_output == '{"value":'


def test_the_rejected_text_never_reaches_the_stored_error() -> None:
    """`details` is written to processing_runs.error_details; raw output is not."""
    provider = provider_for(ok({"value": ["marker-9f3c21"]}))
    with pytest.raises(LLMError) as exc:
        call(provider)

    assert "marker-9f3c21" in str(exc.value.raw_output), "the repair path can see it"
    assert "marker-9f3c21" not in json.dumps(exc.value.details), "but storage cannot"
    assert "marker-9f3c21" not in json.dumps(exc.value.to_dict())
    assert "marker-9f3c21" not in str(exc.value)


@pytest.mark.parametrize(
    "response",
    [
        FakeResponse(""),
        FakeResponse(None),
        FakeResponse(None, finish_reason=None, block_reason="SAFETY"),
    ],
    ids=["empty", "missing", "blocked"],
)
def test_a_failure_with_no_output_carries_no_rejected_text(response: Any) -> None:
    """Nothing arrived, so there is nothing to keep.

    `truncated` used to be in this list on the grounds that only a validation
    failure has output worth re-showing the model. That is still true of the
    *repair* path — a truncation is not repairable — but `raw_output` has a
    second reader: `app.flow.capture` writes it to the rejected-attempt file,
    and a response that ran out of room is the one whose partial output is most
    worth looking at. See
    `test_a_truncated_response_keeps_what_it_did_produce`.
    """
    with pytest.raises(LLMError) as exc:
        call(provider_for(response))
    assert exc.value.raw_output is None


def test_a_truncated_response_keeps_what_it_did_produce() -> None:
    """The most expensive outcome there is, no longer recorded as a bare fact.

    A `MAX_TOKENS` response is generated and billed in full. Discarding its
    text meant a failure could say only that it had happened — not how far it
    got — so "raise the stage's ceiling" was advice with no number attached.
    """
    provider = provider_for(
        FakeResponse('{"value": ["a", "b", "c"], "next', finish_reason="MAX_TOKENS")
    )
    with pytest.raises(LLMError, match="max_tokens") as exc:
        call(provider)

    assert exc.value.raw_output == '{"value": ["a", "b", "c"], "next'
    details = exc.value.details
    assert details["salvage_complete"] is False
    assert details["salvage_completed_items"]["value"] == 3, "three elements finished"
    assert details["salvage_text_length"] == 32


def test_a_truncated_response_is_measured_but_never_accepted() -> None:
    """Preserving the partial output is not the same as using it.

    Two things must stay true, and they pull in opposite directions: the call
    still fails, and it still is not repairable — re-asking buys the same
    truncation. Only the *description* of the failure got richer.
    """
    provider = provider_for(FakeResponse('{"value": ["a"]}', finish_reason="MAX_TOKENS"))
    with pytest.raises(LLMError) as exc:
        call(provider)

    assert REPAIRABLE_OUTPUT not in exc.value.details
    assert exc.value.details["stop_reason"] == "MAX_TOKENS"


def test_a_truncated_response_s_text_still_never_reaches_storage() -> None:
    """`details` is written to processing_runs.error_details; the text is not."""
    provider = provider_for(
        FakeResponse('{"value": ["marker-7b1e04", "x', finish_reason="MAX_TOKENS")
    )
    with pytest.raises(LLMError) as exc:
        call(provider)

    assert "marker-7b1e04" in str(exc.value.raw_output), "the capture file can see it"
    assert "marker-7b1e04" not in json.dumps(exc.value.details), "but storage cannot"
    assert "marker-7b1e04" not in json.dumps(exc.value.to_dict())
    assert "marker-7b1e04" not in str(exc.value)


def test_sdk_failures_carry_no_rejected_text() -> None:
    provider = provider_for(sdk_error("ClientError", code=429, status="RESOURCE_EXHAUSTED"))
    with pytest.raises(LLMError) as exc:
        call(provider)
    assert exc.value.raw_output is None


def test_empty_output_is_repairable() -> None:
    with pytest.raises(LLMError, match="no structured output") as exc:
        call(provider_for(FakeResponse("")))
    assert exc.value.details[REPAIRABLE_OUTPUT] is True


def test_missing_text_is_repairable() -> None:
    with pytest.raises(LLMError, match="no structured output") as exc:
        call(provider_for(FakeResponse(None)))
    assert exc.value.details[REPAIRABLE_OUTPUT] is True


def test_truncation_is_not_repairable_even_with_partial_text() -> None:
    response = FakeResponse('{"value": "cut', finish_reason="MAX_TOKENS")
    with pytest.raises(LLMError, match="hit max_tokens") as exc:
        call(provider_for(response))
    assert REPAIRABLE_OUTPUT not in exc.value.details
    assert exc.value.details["stop_reason"] == "MAX_TOKENS"


@pytest.mark.parametrize("reason", ["SAFETY", "RECITATION", "PROHIBITED_CONTENT", "BLOCKLIST"])
def test_a_declined_response_is_not_repairable(reason: str) -> None:
    with pytest.raises(LLMError, match="declined") as exc:
        call(provider_for(FakeResponse(None, finish_reason=reason)))
    assert REPAIRABLE_OUTPUT not in exc.value.details
    assert exc.value.details["stop_reason"] == reason


def test_a_blocked_prompt_is_not_repairable() -> None:
    response = FakeResponse(None, finish_reason=None, block_reason="SAFETY")
    with pytest.raises(LLMError, match="declined") as exc:
        call(provider_for(response))
    assert REPAIRABLE_OUTPUT not in exc.value.details
    assert exc.value.details["block_reason"] == "SAFETY"


# --- 7. SDK and transport failures --------------------------------------------------------------


@pytest.mark.parametrize(
    ("exc", "message"),
    [
        (sdk_error("ClientError", code=401, status="UNAUTHENTICATED"), "rejected the credentials"),
        # **A 403 is not a credential rejection.** It used to be reported as
        # one, and a 30-page PDF reconstruction was refused with "provider
        # rejected the credentials" when Vertex had said `Spend cap breached
        # for project: …`. The credential was valid - ADC loaded, a token
        # refresh was accepted, a call had succeeded one second earlier in the
        # same run - so the operator was sent to check the one thing that was
        # not wrong. With no prose to narrow it, the honest answer is that the
        # caller was identified and is not permitted; see
        # `app.llm.provider_auth`.
        (
            sdk_error("ClientError", code=403, status="PERMISSION_DENIED"),
            "lacks permission",
        ),
        (
            sdk_error(
                "ClientError",
                code=403,
                status="PERMISSION_DENIED",
                details={"error": {"message": "Spend cap breached for project: projects/1"}},
            ),
            "spending limit or billing",
        ),
        (
            sdk_error(
                "ClientError",
                code=400,
                status="INVALID_ARGUMENT",
                details={"error": {"details": [{"reason": "API_KEY_INVALID"}]}},
            ),
            "rejected the credentials",
        ),
        (sdk_error("ClientError", code=429, status="RESOURCE_EXHAUSTED"), "rate limit exceeded"),
        (sdk_error("ServerError", code=503, status="UNAVAILABLE"), "server error"),
        (sdk_error("ServerError", code=504, status="DEADLINE_EXCEEDED"), "timed out"),
        (
            sdk_error("ClientError", code=400, status="INVALID_ARGUMENT"),
            r"rejected the request \(400\)",
        ),
        (
            sdk_error("ReadTimeout", bases=(type("TimeoutException", (Exception,), {}),)),
            "timed out",
        ),
        (TimeoutError("slow"), "timed out"),
        (
            sdk_error("ConnectError", bases=(type("NetworkError", (Exception,), {}),)),
            "could not connect",
        ),
        (RuntimeError("anything else"), "provider call failed"),
    ],
)
def test_sdk_failures_map_to_readable_messages(exc: Exception, message: str) -> None:
    with pytest.raises(LLMError, match=message):
        call(provider_for(exc))


@pytest.mark.parametrize(
    "exc",
    [
        sdk_error("ClientError", code=401, status="UNAUTHENTICATED"),
        sdk_error("ClientError", code=429, status="RESOURCE_EXHAUSTED"),
        sdk_error("ServerError", code=500, status="INTERNAL"),
        sdk_error("ReadTimeout", bases=(type("TimeoutException", (Exception,), {}),)),
    ],
)
def test_infrastructure_failures_are_not_repairable(exc: Exception) -> None:
    with pytest.raises(LLMError) as err:
        call(provider_for(exc))
    assert REPAIRABLE_OUTPUT not in err.value.details


def test_sdk_error_details_carry_status_and_context() -> None:
    provider = provider_for(sdk_error("ClientError", code=429, status="RESOURCE_EXHAUSTED"))
    with pytest.raises(LLMError) as exc:
        call(provider, purpose="flow_reconstruction")

    assert exc.value.code == "llm_error"
    assert exc.value.details == {
        "provider": "gemini",
        "model": "gemini-3.8-flash",
        "purpose": "flow_reconstruction",
        "error_type": "ClientError",
        # What the refusal *means*, and whether it is about the credential at
        # all. Carried so a reader and `app.diagnostics` branch on the cause
        # rather than re-deriving it from a status code - which is how 403 came
        # to share an answer with 401.
        "rejection_cause": "rate_limited",
        "auth_failure": False,
        "status_code": 429,
        "status": "RESOURCE_EXHAUSTED",
        # The endpoint and the limits the call used, so a failure says which
        # endpoint was actually reached and under what ceiling.
        "request": {
            "endpoint": "ai_studio",
            "auth": "api_key",
            "project": None,
            "location": None,
            "model": "gemini-3.8-flash",
            "max_output_tokens": 4321,
            "thinking_level": None,
            "response_schema": "Answer",
            "response_schema_fingerprint": schema_fingerprint(gemini_response_schema(Answer)),
        },
        # Also at the top level, where `app.diagnostics` reads it: a refusal
        # that cannot say which schema shape it was given cannot be compared
        # with the run that later succeeded.
        "response_schema": "Answer",
        "response_schema_fingerprint": schema_fingerprint(gemini_response_schema(Answer)),
        # The endpoint and auth mode, flat, for the same reason and by the same
        # convention: `app.diagnostics` withholds the nested `request` map
        # wholesale, so a 403 could not say whether it came from Vertex or from
        # AI Studio - and those two have different remedies (an IAM grant
        # against the key's own API restrictions). Closed labels, no secret.
        "endpoint": "ai_studio",
        "auth": "api_key",
    }
    assert isinstance(exc.value.__cause__, Exception)


def test_error_details_are_json_safe() -> None:
    provider = provider_for(sdk_error("ServerError", code=500, status="INTERNAL"))
    with pytest.raises(LLMError) as exc:
        call(provider)
    json.dumps(exc.value.to_dict())


def test_real_sdk_errors_map_in_a_clean_interpreter() -> None:
    """The genuine SDK and transport exception classes, where importing is safe."""
    code = """
import httpx
from google.genai import errors
from pydantic import BaseModel
from app.config import Settings
from app.core.errors import LLMError
from app.llm.gemini import GeminiProvider

class Answer(BaseModel):
    value: str

class Client:
    def __init__(self, exc):
        self.models = self
        self._exc = exc
    def generate_content(self, **kwargs):
        raise self._exc

def body(code, status, reason=None):
    error = {'code': code, 'status': status, 'message': 'server says no'}
    if reason:
        error['details'] = [{'reason': reason}]
    return {'error': error}

cases = [
    errors.ClientError(400, body(400, 'INVALID_ARGUMENT', 'API_KEY_INVALID')),
    errors.ClientError(429, body(429, 'RESOURCE_EXHAUSTED')),
    errors.ServerError(503, body(503, 'UNAVAILABLE')),
    httpx.ReadTimeout('slow'),
    httpx.ConnectError('down'),
]
for exc in cases:
    provider = GeminiProvider(
        settings=Settings(_env_file=None, gemini_api_key='k'), client=Client(exc)
    )
    try:
        provider.generate_structured(schema=Answer, prompt='p')
    except LLMError as err:
        print(type(exc).__name__, err.details.get('status_code'), '->', err.message)
"""
    assert run_python(code).splitlines() == [
        "ClientError 400 -> provider rejected the credentials",
        "ClientError 429 -> provider rate limit exceeded",
        "ServerError 503 -> provider returned a server error",
        "ReadTimeout None -> provider request timed out",
        "ConnectError None -> could not connect to the provider",
    ]


def test_the_real_sdk_accepts_the_request_config() -> None:
    """The dict config, including the reduced Flow schema, is valid to the SDK."""
    code = """
from google.genai import types
from app.llm.gemini import gemini_response_schema
from app.schemas.flow import Flow
types.GenerateContentConfig(
    max_output_tokens=16000,
    response_mime_type='application/json',
    response_json_schema=gemini_response_schema(Flow),
    system_instruction='system',
)
types.HttpOptions(timeout=600000, retry_options={'attempts': 3})
print('ok')
"""
    assert run_python(code) == "ok"


# --- 7b. what a 400 INVALID_ARGUMENT now says ---------------------------------------------------
#
# A real stage-1 run died on `400 INVALID_ARGUMENT` and the stored error said
# only "provider rejected the request (400)". The reason — an unsupported schema
# keyword, named exactly in the response body — was read off `code` and `status`
# and then thrown away, so a malformed request looked like any other bad one.
#
# What is copied is an allowlist of three fields: `error.message` and each
# violation's `field` and `description`. Anything else in the body, sensitive or
# not, is structurally excluded rather than filtered out.

#: The body Gemini returns for the schema that caused the outage.
SCHEMA_REJECTION: dict[str, Any] = {
    "error": {
        "code": 400,
        "status": "INVALID_ARGUMENT",
        "message": (
            'Invalid JSON payload received. Unknown name "prefixItems" at '
            "'generation_config.response_json_schema.properties[4].value': Cannot find field."
        ),
        "details": [
            {
                "@type": "type.googleapis.com/google.rpc.BadRequest",
                "fieldViolations": [
                    {
                        "field": "generation_config.response_json_schema.properties[4].value",
                        "description": 'Unknown name "prefixItems": Cannot find field.',
                    }
                ],
            }
        ],
    }
}

#: The subprocess that drives the genuine SDK exception class.
REAL_ERROR_SCRIPT = '\nimport json\nfrom google.genai import errors\nfrom pydantic import BaseModel\nfrom app.config import Settings\nfrom app.core.errors import LLMError\nfrom app.llm.gemini import GeminiProvider\n\n\nclass Answer(BaseModel):\n    value: str\n\n\nclass Client:\n    def __init__(self, exc):\n        self.models = self\n        self._exc = exc\n\n    def generate_content(self, **kwargs):\n        raise self._exc\n\n\nprovider = GeminiProvider(\n    settings=Settings(_env_file=None, gemini_api_key="k"),\n    client=Client(errors.ClientError(400, json.loads(BODY))),\n)\ntry:\n    provider.generate_structured(schema=Answer, prompt="p")\nexcept LLMError as err:\n    print(\n        json.dumps(\n            {\n                "message": err.message,\n                "provider_message": err.details.get("provider_message"),\n                "field_violations": err.details.get("field_violations"),\n            }\n        )\n    )\n'


def invalid_argument(body: Any = None) -> Exception:
    return sdk_error(
        "ClientError",
        code=400,
        status="INVALID_ARGUMENT",
        details=SCHEMA_REJECTION if body is None else body,
    )


def details_of(exc: Exception, **kwargs: Any) -> dict[str, Any]:
    with pytest.raises(LLMError) as err:
        call(provider_for(exc), **kwargs)
    return err.value.details


def test_an_invalid_argument_names_the_rejected_field() -> None:
    """The one thing that would have identified the outage in seconds."""
    details = details_of(invalid_argument())

    assert "prefixItems" in details["provider_message"]
    assert details["field_violations"] == [
        {
            "field": "generation_config.response_json_schema.properties[4].value",
            "description": 'Unknown name "prefixItems": Cannot find field.',
        }
    ]


def test_the_classification_of_an_invalid_argument_is_unchanged() -> None:
    """The message and status keys other code reads stay exactly as they were."""
    with pytest.raises(LLMError, match=r"rejected the request \(400\)") as exc:
        call(provider_for(invalid_argument()))

    assert exc.value.details["status_code"] == 400
    assert exc.value.details["status"] == "INVALID_ARGUMENT"
    assert REPAIRABLE_OUTPUT not in exc.value.details, "a bad request is ours to fix"


def test_the_exceptions_own_text_is_never_copied() -> None:
    """`str(exc)` can echo the request, so only the parsed body is read."""
    assert "leaked-server-text" not in json.dumps(details_of(invalid_argument()))


def test_only_the_allowlisted_fields_are_copied() -> None:
    """Three fields are read by name, so nothing else can get through.

    The guarantee is structural rather than a filter: a body carrying a header
    echo, a cookie or a request dump contributes nothing.
    """
    details = details_of(
        invalid_argument(
            {
                "error": {
                    "code": 400,
                    "status": "INVALID_ARGUMENT",
                    "message": "Invalid JSON payload received.",
                    "authorization": f"Bearer {SECRET}",
                    "cookie": f"session={SECRET}",
                    "request": {"contents": "the whole prompt", "api_key": SECRET},
                    "details": [
                        {
                            "fieldViolations": [
                                {
                                    "field": "generation_config",
                                    "description": "bad",
                                    "rawRequest": SECRET,
                                }
                            ]
                        }
                    ],
                }
            }
        )
    )

    assert details["provider_message"] == "Invalid JSON payload received."
    assert details["field_violations"] == [{"field": "generation_config", "description": "bad"}]
    serialized = json.dumps(details)
    for leaked in (SECRET, "Bearer", "session=", "the whole prompt", "rawRequest"):
        assert leaked not in serialized


def test_an_invalid_key_is_still_redacted() -> None:
    """Pre-existing behaviour, unchanged: nothing is copied from that body."""
    body = {
        "error": {
            "code": 400,
            "status": "INVALID_ARGUMENT",
            "message": f"API key not valid: {SECRET}. Please pass a valid API key.",
            "details": [{"reason": "API_KEY_INVALID"}],
        }
    }
    with pytest.raises(LLMError, match="rejected the credentials") as exc:
        call(provider_for(invalid_argument(body)))

    assert "provider_message" not in exc.value.details
    assert "field_violations" not in exc.value.details
    assert SECRET not in json.dumps(exc.value.details)


def test_an_authentication_failure_still_carries_no_provider_reason() -> None:
    """A body that may be about the key is withheld, as it always was.

    The rule is now the *cause* rather than the message string: an
    authentication failure can echo the credential, so its prose stays out of
    `processing_runs.error_details`. What changed is that a 403 is no longer
    one of those causes, which is what used to take the explanation away from
    every permission, billing, service and model refusal as well.
    """
    body = {"error": {"code": 401, "status": "UNAUTHENTICATED", "message": f"bad key {SECRET}"}}
    details = details_of(sdk_error("ClientError", code=401, status="UNAUTHENTICATED", details=body))

    assert details["rejection_cause"] == "invalid_credential"
    assert details["auth_failure"] is True
    assert "provider_message" not in details
    assert SECRET not in json.dumps(details)


def test_a_permission_refusal_keeps_a_redacted_reason() -> None:
    """The fix, and the safety property it must not cost.

    A 403 is reported with its explanation - that is the whole point - and the
    explanation passes through `app.llm.provider_auth.redact` first, so a
    provider that echoed the deployment's own key into an unrelated refusal
    still could not put it in a stored error. Prose that *names* a credential
    after redaction is withheld entirely, so the two guards compose.
    """
    body = {
        "error": {
            "code": 403,
            "status": "PERMISSION_DENIED",
            "message": f"bad key {SECRET}",
        }
    }
    details = details_of(
        sdk_error("ClientError", code=403, status="PERMISSION_DENIED", details=body)
    )

    assert details["rejection_cause"] == "insufficient_permission"
    assert details["auth_failure"] is False
    assert SECRET not in json.dumps(details)
    assert "AIza" not in json.dumps(details), "not even the key's recognisable prefix"
    assert "[redacted]" in details["provider_message"]


def test_a_spend_cap_refusal_reaches_the_operator_intact() -> None:
    """**The reported failure, as a test.**

    Nothing in this message is about a credential, so nothing is withheld and
    nothing is redacted: the operator reads the sentence that names the actual
    remedy. This is the assertion whose absence cost the debugging session.
    """
    message = (
        "Spend cap breached for project: projects/118508277519 for service: "
        "aiplatform.googleapis.com. Correlation id: -3550793228035774639"
    )
    body = {"error": {"code": 403, "status": "PERMISSION_DENIED", "message": message}}
    details = details_of(
        sdk_error("ClientError", code=403, status="PERMISSION_DENIED", details=body)
    )

    assert details["rejection_cause"] == "billing_blocked"
    assert details["auth_failure"] is False, "a spend cap is not an authentication problem"
    assert details["provider_message"] == message
    assert SECRET not in json.dumps(details)


@pytest.mark.parametrize(
    ("code", "status", "message"),
    [(429, "RESOURCE_EXHAUSTED", "rate limit exceeded"), (503, "UNAVAILABLE", "server error")],
)
def test_other_statuses_keep_their_message_and_gain_the_reason(
    code: int, status: str, message: str
) -> None:
    """Compatibility: the classification is untouched, the body is now readable."""
    body = {"error": {"code": code, "status": status, "message": "quota exceeded for model"}}
    with pytest.raises(LLMError, match=message) as exc:
        call(provider_for(sdk_error("ClientError", code=code, status=status, details=body)))

    assert exc.value.details["provider_message"] == "quota exceeded for model"


def test_a_chatty_message_is_clipped() -> None:
    details = details_of(invalid_argument({"error": {"message": "x" * (_MAX_REASON_CHARS + 500)}}))

    assert len(details["provider_message"]) == _MAX_REASON_CHARS + 1
    assert details["provider_message"].endswith("\u2026")


def test_the_violation_list_is_capped() -> None:
    violations = [
        {"field": f"field_{index}", "description": "bad"}
        for index in range(_MAX_FIELD_VIOLATIONS + 5)
    ]
    details = details_of(
        invalid_argument({"error": {"details": [{"fieldViolations": violations}]}})
    )

    assert len(details["field_violations"]) == _MAX_FIELD_VIOLATIONS


@pytest.mark.parametrize(
    "body",
    [
        None,
        "not a dict",
        [],
        {},
        {"error": "a string"},
        {"error": {"message": ""}},
        {"error": {"message": 17}},
        {"error": {"details": "not a list"}},
        {"error": {"details": [1, 2, 3]}},
        {"error": {"details": [{"fieldViolations": "not a list"}]}},
        {"error": {"details": [{"fieldViolations": [None, 4]}]}},
    ],
)
def test_a_malformed_body_never_raises(body: Any) -> None:
    """Every read is defensive: an unexpected body degrades, it does not crash."""
    details = details_of(
        sdk_error("ClientError", code=400, status="INVALID_ARGUMENT", details=body)
    )

    assert details["status_code"] == 400
    assert json.dumps(details), "still serializable for error_details"


def test_an_unwrapped_body_is_read_too() -> None:
    """Some transports hand back the inner error object directly."""
    assert (
        details_of(invalid_argument({"message": "no wrapper here"}))["provider_message"]
        == "no wrapper here"
    )


def test_the_real_sdk_error_surfaces_the_schema_reason() -> None:
    """Against the genuine `google.genai.errors.ClientError`, in a subprocess."""
    reported = json.loads(
        run_python(f"BODY = {json.dumps(SCHEMA_REJECTION)!r}\n{REAL_ERROR_SCRIPT}")
    )

    assert reported["message"] == "provider rejected the request (400)"
    assert "prefixItems" in reported["provider_message"]
    assert reported["field_violations"][0]["field"].startswith("generation_config")


# --- 8. the lazy import boundary ------------------------------------------------------------


@pytest.mark.parametrize("module", ["app.llm", "app.llm.factory", "app.llm.gemini", "app.config"])
def test_importing_does_not_pull_in_the_gemini_sdk(module: str) -> None:
    assert run_python(f"import sys; import {module}; print('google.genai' in sys.modules)") == (
        "False"
    )


def test_resolving_the_provider_attribute_does_not_load_the_sdk() -> None:
    code = (
        "import sys, app.llm; "
        "app.llm.GeminiProvider; "
        "print('google.genai' in sys.modules, 'anthropic' in sys.modules)"
    )
    assert run_python(code) == "False False"


def test_building_a_client_is_what_loads_the_sdk() -> None:
    code = f"""
import sys
from app.config import Settings
from app.llm.gemini import GeminiProvider
before = 'google.genai' in sys.modules
GeminiProvider(settings=Settings(_env_file=None, gemini_api_key='{SECRET}'))._build_client()
print(before, 'google.genai' in sys.modules, 'anthropic' in sys.modules)
"""
    assert run_python(code) == "False True False"


def test_the_package_exposes_the_provider_lazily() -> None:
    from app import llm

    assert "GeminiProvider" in llm.__all__
    assert llm.GeminiProvider is GeminiProvider


def test_this_session_has_not_loaded_the_sdk() -> None:
    assert "google.genai" not in sys.modules


# --- 9. through the real M3 service ----------------------------------------------------------


def test_flow_reconstruction_runs_unchanged_through_gemini(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """M3 end to end: prompt -> Gemini -> Flow -> traceability -> FlowVersion.

    Only the provider differs from `test_flow_service`; the service, its
    validators and its audit rows are the real ones.
    """
    from app.flow.service import FlowReconstructionService
    from app.models import FlowVersion, LLMCall
    from tests.test_flow_service import seed_document

    seed_document(db_session, project_id)
    provider = provider_for(ok(canonical_flow().model_dump(mode="json")))

    FlowReconstructionService(provider=provider, settings=settings()).reconstruct(
        db_session, project_id=project_id
    )

    version = db_session.execute(
        sa.select(FlowVersion).where(FlowVersion.project_id == project_id)
    ).scalar_one()
    # The flow survives the provider unchanged, apart from the stage
    # history the run records on every citation.
    assert Flow.model_validate(without_stage_provenance(version.artifact)) == canonical_flow()
    assert any(
        ref.asserted_by for ref in Flow.model_validate(version.artifact).iter_source_refs()
    ), "provenance was recorded"
    assert version.created_by == "ai:gemini-3.8-flash"

    audited = db_session.execute(
        sa.select(LLMCall).where(LLMCall.project_id == project_id)
    ).scalar_one()
    assert (audited.provider, audited.model) == ("gemini", "gemini-3.8-flash")

    request = sent(provider)
    assert request["config"]["response_json_schema"] == gemini_response_schema(Flow)
    assert "system_instruction" in request["config"]


def test_an_untraceable_gemini_flow_is_still_rejected(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Traceability stays the authority whichever provider answered."""
    from app.core.errors import TraceabilityError
    from app.flow.service import FlowReconstructionService
    from app.models import FlowVersion
    from tests.flow_fixtures import flow_unknown_ref
    from tests.test_flow_service import seed_document

    seed_document(db_session, project_id)
    provider = provider_for(ok(flow_unknown_ref().model_dump(mode="json")))

    with pytest.raises(TraceabilityError):
        FlowReconstructionService(
            provider=provider, settings=settings(flow_repair_attempts=0)
        ).reconstruct(db_session, project_id=project_id)

    assert (
        db_session.execute(
            sa.select(FlowVersion).where(FlowVersion.project_id == project_id)
        ).first()
        is None
    )


def test_redaction_uses_the_provider_s_own_key_and_covers_field_violations() -> None:
    """R-R5: a provider built with its own settings redacts *its* key.

    The secret here is not key-shaped, so only the exact-echo rule can remove
    it, and that rule only works if it is given this provider's key rather
    than whatever the process-wide settings hold.
    """
    own = "plain-words-provider-only-credential"
    body = {
        "error": {
            "code": 400,
            "status": "INVALID_ARGUMENT",
            "message": f"bad request near {own}",
            "details": [
                {
                    "@type": "type.googleapis.com/google.rpc.BadRequest",
                    "fieldViolations": [
                        {"field": "contents", "description": f"value {own} rejected"}
                    ],
                }
            ],
        }
    }
    exc = sdk_error("ClientError", code=400, status="INVALID_ARGUMENT", details=body)
    with pytest.raises(LLMError) as err:
        call(provider_for(exc, gemini_api_key=own))

    stored = json.dumps(err.value.details)
    assert own not in stored
    assert err.value.details.get("field_violations"), "the violation itself is kept"
