"""Anthropic provider and factory tests (M3, step 5).

No real API call is made anywhere: the SDK boundary is injected as a fake
client, so these tests need neither a key nor a network.

**This module never imports `anthropic` in-process.** `tests/test_llm_base.py`
asserts that the vendor SDK is absent from `sys.modules` for the whole pytest
session, and `sys.modules` is shared across test modules — a single in-process
`import anthropic` here would break that M1 guarantee depending on test order.
Everything that needs the real SDK therefore runs in a subprocess.

That costs nothing in fidelity for error mapping: `AnthropicProvider` maps
failures by `type(exc).__name__` and a duck-typed `status_code`, never by SDK
exception class, so a locally-built exception exercises the same code path.
`test_real_sdk_errors_map_in_a_clean_interpreter` covers the genuine classes.
"""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from app.config import Settings
from app.core.errors import LLMError
from app.llm.anthropic import AnthropicProvider
from app.llm.base import REPAIRABLE_OUTPUT, LLMProvider
from app.llm.budgeted import BudgetedProvider
from app.llm.factory import PROVIDER_BUILDERS, get_provider

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SECRET = "sk-ant-super-secret-value"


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
        "llm_provider": "anthropic",
        "llm_api_key": SECRET,
        "llm_model_flow": "claude-opus-5",
        "llm_timeout_seconds": 123.5,
        "llm_max_retries": 4,
        "llm_max_output_tokens": 4321,
    }
    return Settings(**(base | overrides))


def sdk_error(name: str, message: str = "boom", *, status_code: int | None = None) -> Exception:
    """An exception shaped like the SDK's, without importing the SDK.

    The provider branches on the class *name* and a duck-typed `status_code`,
    so this drives the identical mapping code.
    """
    exc = type(name, (Exception,), {})(message)
    if status_code is not None:
        exc.status_code = status_code  # type: ignore[attr-defined]
    return exc


class FakeUsage:
    def __init__(self, **kwargs: Any) -> None:
        self.input_tokens = kwargs.get("input_tokens", 1200)
        self.output_tokens = kwargs.get("output_tokens", 850)
        self.cache_read_input_tokens = kwargs.get("cache_read_input_tokens", 64)
        self.cache_creation_input_tokens = kwargs.get("cache_creation_input_tokens", 0)


class FakeParsedMessage:
    def __init__(
        self,
        parsed_output: Any,
        *,
        model: str = "claude-opus-5",
        stop_reason: str | None = "end_turn",
        usage: Any = None,
        request_id: str | None = "req_abc123",
    ) -> None:
        self.parsed_output = parsed_output
        self.model = model
        self.stop_reason = stop_reason
        self.usage = usage if usage is not None else FakeUsage()
        self._request_id = request_id


class FakeMessages:
    """Records `parse` kwargs and returns (or raises) what the test scripted."""

    def __init__(self, result: Any) -> None:
        self.result = result
        self.calls: list[dict[str, Any]] = []

    def parse(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class FakeClient:
    def __init__(self, result: Any) -> None:
        self.messages = FakeMessages(result)


def provider_for(result: Any, **setting_overrides: Any) -> AnthropicProvider:
    return AnthropicProvider(settings=settings(**setting_overrides), client=FakeClient(result))


# --- the seam ------------------------------------------------------------------


def test_provider_satisfies_the_protocol() -> None:
    assert isinstance(AnthropicProvider(settings=settings()), LLMProvider)


def test_provider_name_is_stable() -> None:
    assert AnthropicProvider(settings=settings()).name == "anthropic"


def test_constructing_the_provider_makes_no_sdk_client() -> None:
    """A provider must be constructible with no key and no network."""
    provider = AnthropicProvider(settings=settings(llm_api_key=None))
    assert provider._client is None


# --- successful structured generation --------------------------------------------


def test_successful_call_returns_the_parsed_model() -> None:
    answer = Answer(value="hello")
    provider = provider_for(FakeParsedMessage(answer))

    result = provider.generate_structured(schema=Answer, prompt="p", purpose="flow_reconstruction")

    assert result.parsed is answer
    assert result.provider == "anthropic"
    assert result.model == "claude-opus-5"
    assert result.stop_reason == "end_turn"
    assert isinstance(result.latency_ms, int) and result.latency_ms >= 0


def test_schema_is_passed_as_output_format() -> None:
    """The SDK derives the JSON schema from the model class itself."""
    provider = provider_for(FakeParsedMessage(Answer(value="x")))
    provider.generate_structured(schema=Answer, prompt="p")

    call = provider.client.messages.calls[0]
    assert call["output_format"] is Answer


def test_prompt_and_system_are_sent() -> None:
    provider = provider_for(FakeParsedMessage(Answer(value="x")))
    provider.generate_structured(schema=Answer, prompt="the prompt", system="the system")

    call = provider.client.messages.calls[0]
    assert call["messages"] == [{"role": "user", "content": "the prompt"}]
    assert call["system"] == "the system"


def test_system_is_omitted_when_not_given() -> None:
    provider = provider_for(FakeParsedMessage(Answer(value="x")))
    provider.generate_structured(schema=Answer, prompt="p")
    assert "system" not in provider.client.messages.calls[0]


def test_model_and_max_tokens_default_from_settings() -> None:
    provider = provider_for(FakeParsedMessage(Answer(value="x")))
    provider.generate_structured(schema=Answer, prompt="p")

    call = provider.client.messages.calls[0]
    assert call["model"] == "claude-opus-5"
    assert call["max_tokens"] == 4321


def test_model_and_max_tokens_can_be_overridden_per_call() -> None:
    provider = provider_for(FakeParsedMessage(Answer(value="x")))
    provider.generate_structured(
        schema=Answer, prompt="p", model="claude-sonnet-5", max_output_tokens=99
    )

    call = provider.client.messages.calls[0]
    assert call["model"] == "claude-sonnet-5"
    assert call["max_tokens"] == 99


@pytest.mark.parametrize("sampling", ["temperature", "top_p", "top_k"])
def test_no_sampling_parameters_are_sent(sampling: str) -> None:
    """They are rejected with a 400 on the configured default model."""
    provider = provider_for(FakeParsedMessage(Answer(value="x")))
    provider.generate_structured(schema=Answer, prompt="p")
    assert sampling not in provider.client.messages.calls[0]


# --- usage mapping -----------------------------------------------------------------


def test_usage_is_mapped_onto_the_audit_contract() -> None:
    provider = provider_for(FakeParsedMessage(Answer(value="x")))
    result = provider.generate_structured(schema=Answer, prompt="p")

    assert result.usage.input_tokens == 1200
    assert result.usage.output_tokens == 850
    assert result.usage.cache_read_input_tokens == 64
    assert result.usage.cache_creation_input_tokens == 0


def test_absent_cache_counters_become_zero() -> None:
    usage = FakeUsage(cache_read_input_tokens=None, cache_creation_input_tokens=None)
    provider = provider_for(FakeParsedMessage(Answer(value="x"), usage=usage))

    result = provider.generate_structured(schema=Answer, prompt="p")
    assert result.usage.cache_read_input_tokens == 0
    assert result.usage.to_dict()["cache_creation_input_tokens"] == 0


def test_missing_usage_object_is_tolerated() -> None:
    message = FakeParsedMessage(Answer(value="x"))
    message.usage = None
    provider = provider_for(message)
    assert provider.generate_structured(schema=Answer, prompt="p").usage.input_tokens == 0


def test_request_id_is_recorded_but_nothing_sensitive() -> None:
    provider = provider_for(FakeParsedMessage(Answer(value="x")))
    result = provider.generate_structured(schema=Answer, prompt="secret prompt text")

    assert result.response_metadata == {"request_id": "req_abc123"}
    assert "secret prompt text" not in str(result.response_metadata)


def test_response_metadata_is_empty_without_a_request_id() -> None:
    provider = provider_for(FakeParsedMessage(Answer(value="x"), request_id=None))
    assert provider.generate_structured(schema=Answer, prompt="p").response_metadata == {}


# --- malformed / unusable responses --------------------------------------------------


def test_missing_parsed_output_raises_llm_error() -> None:
    provider = provider_for(FakeParsedMessage(None))
    with pytest.raises(LLMError, match="no structured output"):
        provider.generate_structured(schema=Answer, prompt="p")


def test_refusal_is_reported_as_such() -> None:
    provider = provider_for(FakeParsedMessage(None, stop_reason="refusal"))
    with pytest.raises(LLMError, match="declined the request") as exc:
        provider.generate_structured(schema=Answer, prompt="p")
    assert exc.value.details["stop_reason"] == "refusal"


def test_truncated_response_is_reported_as_such() -> None:
    provider = provider_for(FakeParsedMessage(None, stop_reason="max_tokens"))
    with pytest.raises(LLMError, match="max_tokens"):
        provider.generate_structured(schema=Answer, prompt="p")


def test_wrong_parsed_type_raises_llm_error() -> None:
    class Other(BaseModel):
        other: str

    provider = provider_for(FakeParsedMessage(Other(other="x")))
    with pytest.raises(LLMError, match="unexpected type"):
        provider.generate_structured(schema=Answer, prompt="p")


# --- SDK errors become LLMError --------------------------------------------------------


def test_sdk_error_becomes_llm_error() -> None:
    provider = provider_for(sdk_error("AnthropicError", "upstream exploded"))
    with pytest.raises(LLMError) as exc:
        provider.generate_structured(schema=Answer, prompt="p", purpose="flow_reconstruction")

    details = exc.value.details
    assert details["provider"] == "anthropic"
    assert details["model"] == "claude-opus-5"
    assert details["purpose"] == "flow_reconstruction"
    assert details["error_type"] == "AnthropicError"


@pytest.mark.parametrize(
    ("error_name", "status_code", "expected"),
    [
        ("APITimeoutError", None, "timed out"),
        ("APIConnectionError", None, "could not connect"),
        ("AuthenticationError", 401, "rejected the credentials"),
        ("RateLimitError", 429, "rate limit exceeded"),
        ("InternalServerError", 503, "server error"),
        ("BadRequestError", 400, "rejected the request (400)"),
    ],
)
def test_sdk_failures_map_to_readable_messages(
    error_name: str, status_code: int | None, expected: str
) -> None:
    provider = provider_for(sdk_error(error_name, status_code=status_code))
    with pytest.raises(LLMError) as exc:
        provider.generate_structured(schema=Answer, prompt="p")

    assert expected in exc.value.message
    if status_code is not None:
        assert exc.value.details["status_code"] == status_code


def test_request_id_from_the_failure_is_preserved() -> None:
    failure = sdk_error("APIStatusError", status_code=500)
    failure.request_id = "req_failed_1"  # type: ignore[attr-defined]

    provider = provider_for(failure)
    with pytest.raises(LLMError) as exc:
        provider.generate_structured(schema=Answer, prompt="p")
    assert exc.value.details["request_id"] == "req_failed_1"


def test_unexpected_non_sdk_exception_is_also_wrapped() -> None:
    provider = provider_for(RuntimeError("something odd"))
    with pytest.raises(LLMError, match="provider call failed"):
        provider.generate_structured(schema=Answer, prompt="p")


def test_error_details_are_json_safe() -> None:
    provider = provider_for(sdk_error("AnthropicError", "nope"))
    with pytest.raises(LLMError) as exc:
        provider.generate_structured(schema=Answer, prompt="p")

    payload = exc.value.to_dict()
    assert json.loads(json.dumps(payload)) == payload, "must fit error_details JSONB"


# --- secrets ---------------------------------------------------------------------------


def test_missing_api_key_raises_llm_error_without_naming_a_value() -> None:
    provider = AnthropicProvider(settings=settings(llm_api_key=None))
    with pytest.raises(LLMError, match="no API key is configured") as exc:
        provider.generate_structured(schema=Answer, prompt="p")
    assert exc.value.details["setting"] == "LLM_API_KEY"


def test_the_api_key_never_appears_in_an_error() -> None:
    """Even when the upstream message itself quotes the key back."""
    provider = provider_for(sdk_error("AnthropicError", f"upstream said {SECRET}"))
    with pytest.raises(LLMError) as exc:
        provider.generate_structured(schema=Answer, prompt="p")

    serialized = repr(exc.value.to_dict())
    assert SECRET not in serialized
    assert "sk-ant" not in serialized


def test_settings_keep_the_key_secret_by_default() -> None:
    configured = settings()
    assert configured.llm_api_key is not None, "the fixture must actually set a key"
    assert SECRET not in repr(configured)


# --- client construction: timeout and retries -------------------------------------------

_BUILD_CLIENT = """
import anthropic
recorded = {}
def fake(**kwargs):
    recorded['calls'] = recorded.get('calls', 0) + 1
    recorded.update(kwargs)
    return object()
anthropic.Anthropic = fake

from app.config import Settings
from app.llm.anthropic import AnthropicProvider

provider = AnthropicProvider(settings=Settings(
    llm_provider='anthropic', llm_api_key='__SECRET__',
    llm_timeout_seconds=123.5, llm_max_retries=4,
))
provider.client
provider.client
print(recorded['timeout'], recorded['max_retries'],
      recorded['api_key'] == '__SECRET__', recorded['calls'])
""".replace("__SECRET__", SECRET)


def test_client_is_built_with_the_configured_timeout_and_retries() -> None:
    """Retries and timeouts are the SDK client's job, from settings."""
    assert run_python(_BUILD_CLIENT) == "123.5 4 True 1", "and built exactly once"


def test_no_hand_rolled_retry_loop_exists() -> None:
    source = (PROJECT_ROOT / "app" / "llm" / "anthropic.py").read_text(encoding="utf-8")
    for banned in ("for attempt in", "while True", "time.sleep", "backoff"):
        assert banned not in source, f"{banned!r} suggests a hand-rolled retry loop"


def test_real_sdk_errors_map_in_a_clean_interpreter() -> None:
    """The genuine SDK exception classes, exercised where importing is safe."""
    code = """
import anthropic
from pydantic import BaseModel
from app.config import Settings
from app.core.errors import LLMError
from app.llm.anthropic import AnthropicProvider

class Answer(BaseModel):
    value: str

class Client:
    def __init__(self, exc):
        self.messages = self
        self._exc = exc
    def parse(self, **kwargs):
        raise self._exc

for exc in (anthropic.AnthropicError('boom'), anthropic.APIError('boom', request=None, body=None)):
    provider = AnthropicProvider(
        settings=Settings(llm_api_key='k'), client=Client(exc)
    )
    try:
        provider.generate_structured(schema=Answer, prompt='p')
    except LLMError as err:
        print(type(exc).__name__, '->', err.details['error_type'])
"""
    assert run_python(code).splitlines() == [
        "AnthropicError -> AnthropicError",
        "APIError -> APIError",
    ]


# --- factory ------------------------------------------------------------------------------


def test_factory_returns_the_configured_provider() -> None:
    """Wrapped for the project budget, and still an `LLMProvider`."""
    provider = get_provider(settings())
    assert isinstance(provider, BudgetedProvider)
    assert isinstance(provider, LLMProvider), "the wrapper satisfies the Protocol"
    assert isinstance(provider.inner, AnthropicProvider)
    assert provider.name == "anthropic"


def test_factory_passes_settings_through() -> None:
    configured = settings(llm_model_flow="claude-sonnet-5")
    assert get_provider(configured).inner._settings is configured
    assert get_provider(configured, metered=False)._settings is configured


def test_factory_rejects_an_unsupported_provider() -> None:
    class StubSettings:
        llm_provider = "openai"

    with pytest.raises(LLMError, match="unsupported LLM provider") as exc:
        get_provider(StubSettings())  # type: ignore[arg-type]

    assert exc.value.code == "llm_error"
    assert exc.value.details["provider"] == "openai"
    # `offline-fake` is the development-only stand-in (`app.llm.offline`); the
    # factory refuses it unless APP_ENV is development.
    assert exc.value.details["supported"] == [
        "anthropic",
        "gemini",
        "offline-fake",
        "openrouter",
    ]


def test_registry_is_extensible() -> None:
    assert callable(PROVIDER_BUILDERS["anthropic"])
    # `offline-fake` is the development-only stand-in (`app.llm.offline`); the
    # factory refuses it unless APP_ENV is development.
    assert set(PROVIDER_BUILDERS) == {
        "anthropic",
        "gemini",
        "offline-fake",
        "openrouter",
    }


# --- the lazy import boundary ----------------------------------------------------------------


@pytest.mark.parametrize("module", ["app.llm", "app.llm.factory", "app.llm.anthropic"])
def test_importing_does_not_pull_in_the_vendor_sdk(module: str) -> None:
    """Even importing the provider module itself leaves the SDK unloaded."""
    assert run_python(f"import sys; import {module}; print('anthropic' in sys.modules)") == "False"


def test_resolving_the_provider_attribute_still_does_not_load_the_sdk() -> None:
    """The import is deferred all the way to building a client."""
    code = (
        "import sys, app.llm; "
        "before = 'anthropic' in sys.modules; "
        "app.llm.AnthropicProvider; "
        "print(before, 'anthropic' in sys.modules)"
    )
    assert run_python(code) == "False False"


def test_building_a_client_is_what_loads_the_sdk() -> None:
    code = f"""
import sys
from app.config import Settings
from app.llm.anthropic import AnthropicProvider
before = 'anthropic' in sys.modules
provider = AnthropicProvider(settings=Settings(llm_api_key='{SECRET}'))
provider._build_client()
print(before, 'anthropic' in sys.modules)
"""
    assert run_python(code) == "False True"


def test_the_package_still_exposes_the_seam_eagerly() -> None:
    from app import llm

    assert llm.LLMProvider is LLMProvider
    assert {"AnthropicProvider", "get_provider"} <= set(llm.__all__)


def test_lazy_attributes_resolve_on_access() -> None:
    from app import llm

    assert llm.AnthropicProvider is AnthropicProvider
    assert llm.get_provider is get_provider


def test_unknown_package_attribute_still_raises() -> None:
    from app import llm

    with pytest.raises(AttributeError, match="has no attribute"):
        _ = llm.NoSuchThing


# --- repairable-output marking (step 9) ---------------------------------------------------


def test_wrong_parsed_type_is_marked_repairable() -> None:
    class Other(BaseModel):
        other: str

    provider = provider_for(FakeParsedMessage(Other(other="x")))
    with pytest.raises(LLMError) as exc:
        provider.generate_structured(schema=Answer, prompt="p")
    assert exc.value.details[REPAIRABLE_OUTPUT] is True


def test_missing_structured_output_is_marked_repairable() -> None:
    provider = provider_for(FakeParsedMessage(None))
    with pytest.raises(LLMError) as exc:
        provider.generate_structured(schema=Answer, prompt="p")
    assert exc.value.details[REPAIRABLE_OUTPUT] is True


@pytest.mark.parametrize("stop_reason", ["refusal", "max_tokens"])
def test_refusal_and_truncation_are_not_repairable(stop_reason: str) -> None:
    """Re-asking cannot fix either, and the repair prompt is larger."""
    provider = provider_for(FakeParsedMessage(None, stop_reason=stop_reason))
    with pytest.raises(LLMError) as exc:
        provider.generate_structured(schema=Answer, prompt="p")
    assert REPAIRABLE_OUTPUT not in exc.value.details


@pytest.mark.parametrize(
    ("error_name", "status_code"),
    [
        ("APITimeoutError", None),
        ("APIConnectionError", None),
        ("AuthenticationError", 401),
        ("RateLimitError", 429),
        ("InternalServerError", 503),
    ],
)
def test_infrastructure_failures_are_not_repairable(
    error_name: str, status_code: int | None
) -> None:
    provider = provider_for(sdk_error(error_name, status_code=status_code))
    with pytest.raises(LLMError) as exc:
        provider.generate_structured(schema=Answer, prompt="p")
    assert REPAIRABLE_OUTPUT not in exc.value.details


def test_schema_validation_failure_is_repairable_with_structured_problems() -> None:
    """A pydantic ValidationError means the model's output was unusable."""
    try:
        Answer.model_validate({"wrong": 1})
    except ValidationError as validation_error:
        failure = validation_error

    provider = provider_for(failure)
    with pytest.raises(LLMError, match="did not match the requested schema") as exc:
        provider.generate_structured(schema=Answer, prompt="p")

    details = exc.value.details
    assert details[REPAIRABLE_OUTPUT] is True
    assert details["output_problems"][0]["path"] == "value"
    assert details["output_problems"][0]["type"] == "missing"


def test_validation_problems_drop_the_echoed_model_output() -> None:
    """Pydantic's `input` field echoes the output; it must not be stored."""
    try:
        Answer.model_validate({"value": {"leaked": "model output"}})
    except ValidationError as validation_error:
        failure = validation_error

    provider = provider_for(failure)
    with pytest.raises(LLMError) as exc:
        provider.generate_structured(schema=Answer, prompt="p")

    serialized = json.dumps(exc.value.to_dict())
    assert "leaked" not in serialized
    assert "input" not in serialized
