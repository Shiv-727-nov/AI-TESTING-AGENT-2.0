"""OpenRouter provider tests.

No real API call is made anywhere. Most tests inject a fake client; the few
that exercise the genuine OpenAI SDK do so in a subprocess, against an
in-memory mock transport, so they still need no key and no network.

**This module never imports `openai` in-process**, for the same reason the
Anthropic and Gemini tests never import their SDKs: `sys.modules` is shared
across the pytest session, and `import app.llm` is promised to load no vendor
SDK. The provider maps failures by class name and a duck-typed `status_code`,
so a locally-built exception drives the identical code path.
"""

import json
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.config import Settings
from app.core.errors import LLMError
from app.llm.base import REPAIRABLE_OUTPUT, LLMProvider
from app.llm.budgeted import BudgetedProvider
from app.llm.factory import PROVIDER_BUILDERS, get_provider
from app.llm.openrouter import OPENROUTER_BASE_URL, OpenRouterProvider
from app.schemas.flow import Flow
from tests.flow_fixtures import canonical_flow, without_stage_provenance

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SECRET = "sk-or-v1-super-secret-value"
MODEL = "vendor/some-model"


class Answer(BaseModel):
    value: str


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
        "llm_provider": "openrouter",
        "openrouter_api_key": SECRET,
        "openrouter_model_flow": MODEL,
        "llm_timeout_seconds": 123.5,
        "llm_max_retries": 4,
        "llm_max_output_tokens": 4321,
        # Single-call: these tests script one whole `Flow` per call. The
        # staged default is exercised by `tests/test_flow_staged.py`.
        "flow_staged_generation": False,
    }
    return Settings(_env_file=None, **(base | overrides))  # type: ignore[arg-type]


def sdk_error(
    name: str, *, status_code: int | None = None, bases: tuple[type, ...] = (Exception,)
) -> Exception:
    """An exception shaped like the OpenAI SDK's, SDK-free."""
    exc = type(name, bases, {})("leaked-upstream-text")
    if status_code is not None:
        exc.status_code = status_code  # type: ignore[attr-defined]
    return exc


class FakeUsage:
    def __init__(self, **kwargs: Any) -> None:
        self.prompt_tokens = kwargs.get("prompt_tokens", 1200)
        self.completion_tokens = kwargs.get("completion_tokens", 850)
        self.prompt_tokens_details = type(
            "Details", (), {"cached_tokens": kwargs.get("cached_tokens", 64)}
        )()


class FakeMessage:
    def __init__(self, content: str | None, refusal: str | None = None) -> None:
        self.content = content
        self.refusal = refusal


class FakeChoice:
    def __init__(self, content: str | None, finish_reason: str | None, refusal: str | None) -> None:
        self.message = FakeMessage(content, refusal)
        self.finish_reason = finish_reason


class FakeResponse:
    def __init__(
        self,
        content: str | None,
        *,
        finish_reason: str | None = "stop",
        refusal: str | None = None,
        choices: bool = True,
        error: Any = None,
        model: str | None = MODEL,
        response_id: str | None = "gen-abc123",
        upstream: str | None = "SomeUpstream",
        usage: Any = None,
    ) -> None:
        self.choices = [FakeChoice(content, finish_reason, refusal)] if choices else []
        self.model = model
        self.id = response_id
        self.usage = usage if usage is not None else FakeUsage()
        # OpenRouter-only fields arrive as extras on the SDK model.
        self.model_extra = {"provider": upstream, "error": error}


class FakeCompletions:
    """Records `create` kwargs and returns (or raises) what the test scripted."""

    def __init__(self, result: Any) -> None:
        self.result = result
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class FakeClient:
    def __init__(self, result: Any) -> None:
        self.chat = type("Chat", (), {})()
        self.chat.completions = FakeCompletions(result)


def ok(payload: Any = None, **response_kwargs: Any) -> FakeResponse:
    body = payload if payload is not None else {"value": "hello"}
    return FakeResponse(json.dumps(body), **response_kwargs)


def provider_for(result: Any, **setting_overrides: Any) -> OpenRouterProvider:
    return OpenRouterProvider(settings=settings(**setting_overrides), client=FakeClient(result))


def call(provider: OpenRouterProvider, schema: type[BaseModel] = Answer, **kwargs: Any) -> Any:
    return provider.generate_structured(schema=schema, prompt=kwargs.pop("prompt", "p"), **kwargs)


def sent(provider: OpenRouterProvider) -> dict[str, Any]:
    return provider.client.chat.completions.calls[-1]  # type: ignore[attr-defined]


# --- 1. the seam, the factory and configuration -----------------------------------------


def test_provider_satisfies_the_protocol() -> None:
    assert isinstance(OpenRouterProvider(settings=settings()), LLMProvider)


def test_provider_name_is_stable() -> None:
    assert OpenRouterProvider(settings=settings()).name == "openrouter"


def test_constructing_the_provider_makes_no_sdk_client() -> None:
    provider = OpenRouterProvider(settings=settings(openrouter_api_key=None))
    assert provider._client is None


def test_factory_returns_openrouter_when_configured() -> None:
    """Wrapped for the project budget, like every other provider."""
    configured = settings()
    provider = get_provider(configured)
    assert isinstance(provider, BudgetedProvider)
    assert isinstance(provider.inner, OpenRouterProvider)
    assert provider.inner._settings is configured


def test_factory_keeps_the_other_providers() -> None:
    # `offline-fake` is the development-only stand-in (`app.llm.offline`); the
    # factory refuses it unless APP_ENV is development.
    assert set(PROVIDER_BUILDERS) == {
        "anthropic",
        "gemini",
        "offline-fake",
        "openrouter",
    }
    assert get_provider(Settings(_env_file=None)).name == "anthropic"  # type: ignore[call-arg]
    assert get_provider(settings(llm_provider="gemini")).name == "gemini"


def test_client_is_built_against_openrouter_with_the_configured_limits() -> None:
    code = """
import openai
recorded = {}
class Client:
    def __init__(self, **kwargs):
        recorded.update(kwargs)
        recorded['calls'] = recorded.get('calls', 0) + 1
openai.OpenAI = Client
from app.config import Settings
from app.llm.openrouter import OpenRouterProvider
provider = OpenRouterProvider(settings=Settings(
    _env_file=None, openrouter_api_key='__SECRET__', llm_timeout_seconds=123.5, llm_max_retries=4,
))
provider.client
provider.client
print(recorded['base_url'], recorded['timeout'], recorded['max_retries'],
      recorded['api_key'] == '__SECRET__', recorded['calls'])
""".replace("__SECRET__", SECRET)
    assert run_python(code) == f"{OPENROUTER_BASE_URL} 123.5 4 True 1"


def test_no_hand_rolled_retry_loop_exists() -> None:
    source = (PROJECT_ROOT / "app" / "llm" / "openrouter.py").read_text(encoding="utf-8")
    for banned in ("for attempt in", "while True", "time.sleep", "backoff"):
        assert banned not in source, f"{banned!r} suggests a hand-rolled retry loop"


# --- 2. missing configuration and secrecy ---------------------------------------------------


@pytest.mark.parametrize("key", [None, "", "   "])
def test_missing_api_key_raises_llm_error_naming_the_setting(key: str | None) -> None:
    provider = OpenRouterProvider(settings=settings(openrouter_api_key=key))
    with pytest.raises(
        LLMError, match="no API key is configured for the openrouter provider"
    ) as exc:
        call(provider)
    assert exc.value.details == {"provider": "openrouter", "setting": "OPENROUTER_API_KEY"}


def test_other_vendors_keys_are_never_used() -> None:
    provider = OpenRouterProvider(
        settings=settings(openrouter_api_key=None, llm_api_key=SECRET, gemini_api_key=SECRET)
    )
    with pytest.raises(LLMError, match="no API key"):
        call(provider)


def test_missing_key_fails_without_loading_the_sdk() -> None:
    code = """
import sys
from app.config import Settings
from app.core.errors import LLMError
from app.llm.openrouter import OpenRouterProvider
try:
    OpenRouterProvider(settings=Settings(_env_file=None))._build_client()
except LLMError:
    pass
print('openai' in sys.modules)
"""
    assert run_python(code) == "False"


@pytest.mark.parametrize("model", [None, "", "  "])
def test_missing_model_raises_before_any_call(model: str | None) -> None:
    provider = provider_for(ok(), openrouter_model_flow=model)
    with pytest.raises(LLMError, match="no model is configured") as exc:
        call(provider)
    assert exc.value.details["setting"] == "OPENROUTER_MODEL_FLOW"
    assert exc.value.details["model"] == "unconfigured"
    assert REPAIRABLE_OUTPUT not in exc.value.details
    assert provider.client.chat.completions.calls == []  # type: ignore[attr-defined]


def test_settings_keep_the_key_secret() -> None:
    configured = settings()
    assert SECRET not in repr(configured)
    assert SECRET not in str(configured.model_dump())


def test_the_api_key_and_upstream_text_never_appear_in_an_error() -> None:
    provider = provider_for(sdk_error("BadRequestError", status_code=400))
    with pytest.raises(LLMError) as exc:
        call(provider)
    rendered = json.dumps(exc.value.to_dict()) + str(exc.value)
    assert SECRET not in rendered
    assert "leaked-upstream-text" not in rendered


# --- 3. the request -------------------------------------------------------------------------------


def test_messages_carry_system_then_user() -> None:
    provider = provider_for(ok())
    call(provider, prompt="the prompt", system="the system")
    assert sent(provider)["messages"] == [
        {"role": "system", "content": "the system"},
        {"role": "user", "content": "the prompt"},
    ]


def test_system_is_omitted_when_not_given() -> None:
    provider = provider_for(ok())
    call(provider)
    assert sent(provider)["messages"] == [{"role": "user", "content": "p"}]


def test_structured_json_is_requested_with_the_full_schema() -> None:
    provider = provider_for(ok(canonical_flow().model_dump(mode="json")))
    call(provider, Flow)

    response_format = sent(provider)["response_format"]
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"] == {
        "name": "Flow",
        "strict": False,
        "schema": Flow.model_json_schema(),
    }


def test_routing_requires_response_format_support() -> None:
    provider = provider_for(ok())
    call(provider)
    assert sent(provider)["extra_body"] == {"provider": {"require_parameters": True}}


def test_model_and_max_tokens_default_from_settings() -> None:
    provider = provider_for(ok())
    call(provider)
    assert sent(provider)["model"] == MODEL
    assert sent(provider)["max_tokens"] == 4321


def test_model_and_max_tokens_can_be_overridden_per_call() -> None:
    provider = provider_for(ok())
    call(provider, model="other/model", max_output_tokens=99)
    assert sent(provider)["model"] == "other/model"
    assert sent(provider)["max_tokens"] == 99


def test_the_other_providers_model_settings_are_never_used() -> None:
    provider = provider_for(ok(), llm_model_flow="claude-opus-5", gemini_model_flow="g")
    call(provider)
    assert sent(provider)["model"] == MODEL


@pytest.mark.parametrize("sampling", ["temperature", "top_p", "top_k"])
def test_no_sampling_parameters_are_sent(sampling: str) -> None:
    provider = provider_for(ok())
    call(provider)
    assert sampling not in sent(provider)


# --- 4. successful call and structured JSON ---------------------------------------------------


def test_successful_call_returns_the_parsed_model() -> None:
    result = call(provider_for(ok({"value": "hello"})))

    assert isinstance(result.parsed, Answer)
    assert result.parsed.value == "hello"
    assert result.provider == "openrouter"
    assert result.model == MODEL
    assert result.stop_reason == "stop"
    assert result.latency_ms is not None and result.latency_ms >= 0


def test_the_routed_model_is_reported() -> None:
    assert call(provider_for(ok(model="vendor/some-model-2026"))).model == "vendor/some-model-2026"
    assert call(provider_for(ok(model=None))).model == MODEL


def test_a_full_flow_round_trips() -> None:
    flow = canonical_flow()
    assert call(provider_for(ok(flow.model_dump(mode="json"))), Flow).parsed == flow


@pytest.mark.parametrize(
    "content",
    [
        '```json\n{"value": "x"}\n```',
        '```\n{"value": "x"}\n```',
        '  \n{"value": "x"}\n  ',
    ],
)
def test_a_code_fence_or_whitespace_around_the_json_is_tolerated(content: str) -> None:
    assert call(provider_for(FakeResponse(content))).parsed.value == "x"


def test_usage_is_mapped_onto_the_audit_contract() -> None:
    usage = call(provider_for(ok())).usage
    assert usage.to_dict() == {
        "input_tokens": 1200,
        "output_tokens": 850,
        "cache_read_input_tokens": 64,
        "cache_creation_input_tokens": 0,
    }


def test_missing_usage_is_tolerated() -> None:
    response = ok()
    response.usage = None
    assert call(provider_for(response)).usage.to_dict()["input_tokens"] == 0


def test_response_metadata_holds_ids_only() -> None:
    result = call(provider_for(ok()))
    assert result.response_metadata == {
        "response_id": "gen-abc123",
        "upstream_provider": "SomeUpstream",
    }


# --- 5. unusable output ---------------------------------------------------------------------------


def test_invalid_json_is_repairable() -> None:
    with pytest.raises(LLMError, match="did not match the requested schema") as exc:
        call(provider_for(FakeResponse('{"value": ')))
    assert exc.value.details[REPAIRABLE_OUTPUT] is True
    assert exc.value.details["output_problems"][0]["type"] == "json_invalid"


def test_schema_violation_is_repairable_with_structured_problems() -> None:
    with pytest.raises(LLMError) as exc:
        call(provider_for(ok({"wrong": "shape"})))

    details = exc.value.details
    assert details[REPAIRABLE_OUTPUT] is True
    assert ("value", "missing") in {(p["path"], p["type"]) for p in details["output_problems"]}
    assert all(set(p) == {"path", "type", "message"} for p in details["output_problems"])


def test_validation_problems_drop_the_echoed_model_output() -> None:
    with pytest.raises(LLMError) as exc:
        call(provider_for(ok({"value": 12345678})))
    assert "12345678" not in json.dumps(exc.value.details)


@pytest.mark.parametrize("content", [None, "", "   "])
def test_empty_output_is_repairable(content: str | None) -> None:
    with pytest.raises(LLMError, match="no structured output") as exc:
        call(provider_for(FakeResponse(content)))
    assert exc.value.details[REPAIRABLE_OUTPUT] is True


def test_truncation_is_not_repairable() -> None:
    with pytest.raises(LLMError, match="hit max_tokens") as exc:
        call(provider_for(FakeResponse('{"value": "cut', finish_reason="length")))
    assert REPAIRABLE_OUTPUT not in exc.value.details


def test_content_filter_is_not_repairable() -> None:
    with pytest.raises(LLMError, match="declined") as exc:
        call(provider_for(FakeResponse(None, finish_reason="content_filter")))
    assert REPAIRABLE_OUTPUT not in exc.value.details


def test_a_refusal_is_not_repairable() -> None:
    with pytest.raises(LLMError, match="declined") as exc:
        call(provider_for(FakeResponse(None, refusal="I can't help with that.")))
    assert REPAIRABLE_OUTPUT not in exc.value.details
    assert "can't help" not in json.dumps(exc.value.details)


# --- 6. errors reported inside an HTTP 200 --------------------------------------------------------


def test_an_error_body_without_choices_becomes_llm_error() -> None:
    response = FakeResponse(None, choices=False, error={"code": 502, "message": "upstream down"})
    with pytest.raises(LLMError, match="server error") as exc:
        call(provider_for(response))
    assert exc.value.details["status_code"] == 502
    assert REPAIRABLE_OUTPUT not in exc.value.details
    assert "upstream down" not in json.dumps(exc.value.details)


def test_finish_reason_error_is_not_repairable() -> None:
    with pytest.raises(LLMError, match="provider call failed") as exc:
        call(provider_for(FakeResponse(None, finish_reason="error")))
    assert exc.value.details["stop_reason"] == "error"
    assert REPAIRABLE_OUTPUT not in exc.value.details


def test_no_choices_and_no_error_is_repairable() -> None:
    with pytest.raises(LLMError, match="no structured output") as exc:
        call(provider_for(FakeResponse(None, choices=False)))
    assert exc.value.details[REPAIRABLE_OUTPUT] is True


# --- 7. API errors and timeouts ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("exc", "message"),
    [
        (sdk_error("AuthenticationError", status_code=401), "rejected the credentials"),
        (sdk_error("APIStatusError", status_code=402), "insufficient credits"),
        (sdk_error("PermissionDeniedError", status_code=403), "permissions or moderation"),
        (sdk_error("APIStatusError", status_code=408), "timed out"),
        (sdk_error("RateLimitError", status_code=429), "rate limit exceeded"),
        (sdk_error("InternalServerError", status_code=502), "server error"),
        (sdk_error("InternalServerError", status_code=503), "no provider endpoint is available"),
        (sdk_error("BadRequestError", status_code=400), r"rejected the request \(400\)"),
        (
            sdk_error("APITimeoutError", bases=(type("APIConnectionError", (Exception,), {}),)),
            "timed out",
        ),
        (sdk_error("APIConnectionError"), "could not connect"),
        (TimeoutError("slow"), "timed out"),
        (RuntimeError("anything else"), "provider call failed"),
    ],
)
def test_api_failures_map_to_readable_messages(exc: Exception, message: str) -> None:
    with pytest.raises(LLMError, match=message):
        call(provider_for(exc))


@pytest.mark.parametrize(
    "exc",
    [
        sdk_error("AuthenticationError", status_code=401),
        sdk_error("RateLimitError", status_code=429),
        sdk_error("InternalServerError", status_code=500),
        sdk_error("APITimeoutError"),
    ],
)
def test_infrastructure_failures_are_not_repairable(exc: Exception) -> None:
    with pytest.raises(LLMError) as err:
        call(provider_for(exc))
    assert REPAIRABLE_OUTPUT not in err.value.details


def test_api_error_details_carry_status_and_context() -> None:
    exc = sdk_error("RateLimitError", status_code=429)
    exc.request_id = "req_123"  # type: ignore[attr-defined]
    with pytest.raises(LLMError) as err:
        call(provider_for(exc), purpose="flow_reconstruction")

    assert err.value.code == "llm_error"
    assert err.value.details == {
        "provider": "openrouter",
        "model": MODEL,
        "purpose": "flow_reconstruction",
        "error_type": "RateLimitError",
        "status_code": 429,
        "request_id": "req_123",
        # What the refusal means, in the vocabulary every provider now shares
        # (`app.llm.provider_auth`), and whether it is about the credential at
        # all. This provider's own wording is unchanged; what is added is the
        # cause `app.diagnostics` branches on, so a 403 here and a 403 from
        # Gemini are no longer classified two different ways.
        "rejection_cause": "rate_limited",
        "auth_failure": False,
    }
    json.dumps(err.value.to_dict())


def test_real_sdk_responses_map_in_a_clean_interpreter() -> None:
    """The genuine OpenAI SDK, parsing responses from an in-memory transport."""
    code = """
import httpx2, openai
from pydantic import BaseModel
from app.config import Settings
from app.core.errors import LLMError
from app.llm.openrouter import OpenRouterProvider

class Answer(BaseModel):
    value: str

def run(handler):
    client = openai.OpenAI(
        api_key='k', base_url='https://openrouter.ai/api/v1', max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
    )
    provider = OpenRouterProvider(
        settings=Settings(_env_file=None, openrouter_api_key='k', openrouter_model_flow='v/m'),
        client=client,
    )
    try:
        result = provider.generate_structured(schema=Answer, prompt='p')
        print('ok', result.parsed.value, result.response_metadata['upstream_provider'])
    except LLMError as err:
        print(err.details.get('error_type'), err.details.get('status_code'), '->', err.message)

completion = {
    'id': 'gen-1', 'model': 'v/m', 'provider': 'Up', 'object': 'chat.completion', 'created': 1,
    'choices': [{'index': 0, 'finish_reason': 'stop',
                 'message': {'role': 'assistant', 'content': '{"value": "x"}'}}],
}
def error(code):
    return lambda request: httpx2.Response(code, json={'error': {'code': code, 'message': 'no'}})
def timeout(request):
    raise httpx2.ReadTimeout('slow', request=request)
def down(request):
    raise httpx2.ConnectError('down', request=request)

run(lambda request: httpx2.Response(200, json=completion))
run(lambda request: httpx2.Response(200, json={'error': {'code': 502, 'message': 'no'}}))
run(error(401))
run(error(429))
run(timeout)
run(down)
"""
    assert run_python(code).splitlines() == [
        "ok x Up",
        "None 502 -> provider returned a server error",
        "AuthenticationError 401 -> provider rejected the credentials",
        "RateLimitError 429 -> provider rate limit exceeded",
        "APITimeoutError None -> provider request timed out",
        "APIConnectionError None -> could not connect to the provider",
    ]


# --- 8. the lazy import boundary ---------------------------------------------------------------


@pytest.mark.parametrize(
    "module", ["app.llm", "app.llm.factory", "app.llm.openrouter", "app.config"]
)
def test_importing_does_not_pull_in_the_openai_sdk(module: str) -> None:
    assert run_python(f"import sys; import {module}; print('openai' in sys.modules)") == "False"


def test_building_a_client_is_what_loads_the_sdk() -> None:
    code = f"""
import sys
from app.config import Settings
from app.llm.openrouter import OpenRouterProvider
before = 'openai' in sys.modules
OpenRouterProvider(settings=Settings(_env_file=None, openrouter_api_key='{SECRET}'))._build_client()
print(before, 'openai' in sys.modules, 'anthropic' in sys.modules, 'google.genai' in sys.modules)
"""
    assert run_python(code) == "False True False False"


def test_the_package_exposes_the_provider_lazily() -> None:
    from app import llm

    assert "OpenRouterProvider" in llm.__all__
    assert llm.OpenRouterProvider is OpenRouterProvider


def test_this_session_has_not_loaded_the_sdk() -> None:
    assert "openai" not in sys.modules


# --- 9. through the real M3 service ------------------------------------------------------------


def test_flow_reconstruction_runs_unchanged_through_openrouter(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """M3 end to end with only the provider swapped."""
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
    assert version.created_by == f"ai:{MODEL}"

    audited = db_session.execute(
        sa.select(LLMCall).where(LLMCall.project_id == project_id)
    ).scalar_one()
    assert (audited.provider, audited.model) == ("openrouter", MODEL)


def test_a_repairable_openrouter_failure_goes_through_bounded_repair(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Bad JSON, then a good flow: the service's repair round, not the provider, recovers."""
    from app.flow.service import FlowReconstructionService
    from app.models import FlowVersion, LLMCall
    from tests.test_flow_service import seed_document

    seed_document(db_session, project_id)

    class Sequenced(FakeCompletions):
        def __init__(self, *results: Any) -> None:
            super().__init__(None)
            self.results = list(results)

        def create(self, **kwargs: Any) -> Any:
            self.calls.append(kwargs)
            return self.results.pop(0)

    client = FakeClient(None)
    client.chat.completions = Sequenced(
        FakeResponse('{"not": "a flow"'), ok(canonical_flow().model_dump(mode="json"))
    )
    provider = OpenRouterProvider(settings=settings(), client=client)  # type: ignore[arg-type]

    FlowReconstructionService(
        provider=provider, settings=settings(flow_repair_attempts=1)
    ).reconstruct(db_session, project_id=project_id)

    assert len(client.chat.completions.calls) == 2
    calls = (
        db_session.execute(sa.select(LLMCall).where(LLMCall.project_id == project_id))
        .scalars()
        .all()
    )
    assert len(calls) == 2
    assert db_session.execute(
        sa.select(FlowVersion).where(FlowVersion.project_id == project_id)
    ).scalar_one()


def test_an_untraceable_openrouter_flow_is_still_rejected(
    db_session: Session, project_id: uuid.UUID
) -> None:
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
