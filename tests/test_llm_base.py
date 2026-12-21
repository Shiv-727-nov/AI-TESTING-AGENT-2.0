import json
import sys

import pytest
from pydantic import BaseModel

from app.core.errors import AdapterError, AppError, LLMError, SegmentationError, TraceabilityError
from app.llm import LLMProvider, LLMResult, LLMUsage


class Answer(BaseModel):
    value: str


class FakeProvider:
    """Stand-in for a real provider; proves the Protocol is implementable."""

    name = "fake"

    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.calls: list[dict[str, object]] = []

    def generate_structured(
        self,
        *,
        schema: type[BaseModel],
        prompt: str,
        system: str | None = None,
        model: str | None = None,
        max_output_tokens: int | None = None,
        purpose: str | None = None,
    ) -> LLMResult:
        self.calls.append({"schema": schema, "prompt": prompt, "purpose": purpose})
        if self.fail:
            raise LLMError(
                "provider returned unparseable output",
                details={"provider": self.name, "model": model, "purpose": purpose},
            )
        return LLMResult(
            parsed=schema.model_validate({"value": prompt}),
            provider=self.name,
            model=model or "fake-model-1",
            usage=LLMUsage(input_tokens=10, output_tokens=5, cache_read_input_tokens=2),
            latency_ms=42,
            stop_reason="end_turn",
            response_metadata={"request_id": "req_123"},
        )


class NotAProvider:
    name = "nope"


# --- the seam ----------------------------------------------------------------


def test_fake_provider_satisfies_the_protocol() -> None:
    assert isinstance(FakeProvider(), LLMProvider)


def test_object_without_generate_structured_is_not_a_provider() -> None:
    assert not isinstance(NotAProvider(), LLMProvider)


def test_structured_generation_returns_parsed_model_and_usage() -> None:
    provider = FakeProvider()

    result = provider.generate_structured(
        schema=Answer, prompt="hello", purpose="flow_reconstruction"
    )

    assert isinstance(result.parsed, Answer)
    assert result.parsed.value == "hello"
    assert (result.provider, result.model, result.latency_ms) == ("fake", "fake-model-1", 42)
    assert result.usage.input_tokens == 10 and result.usage.output_tokens == 5
    assert provider.calls[0]["purpose"] == "flow_reconstruction"


def test_result_defaults_are_safe() -> None:
    result = LLMResult(parsed=Answer(value="x"), provider="fake", model="m")
    assert result.usage == LLMUsage()
    assert result.response_metadata == {} and result.stop_reason is None


def test_usage_is_json_serializable_for_the_audit_log() -> None:
    usage = LLMUsage(input_tokens=10, output_tokens=5, cache_read_input_tokens=2)
    assert json.loads(json.dumps(usage.to_dict())) == {
        "input_tokens": 10,
        "output_tokens": 5,
        "cache_read_input_tokens": 2,
        "cache_creation_input_tokens": 0,
    }


def test_importing_the_llm_package_pulls_in_no_vendor_sdk() -> None:
    assert "anthropic" not in sys.modules
    assert not [m for m in sys.modules if m.startswith("anthropic")]


# --- error contract ----------------------------------------------------------


def test_provider_failure_raises_llm_error_with_serializable_details() -> None:
    provider = FakeProvider(fail=True)

    with pytest.raises(LLMError) as exc:
        provider.generate_structured(schema=Answer, prompt="hi", model="m", purpose="tests")

    payload = exc.value.to_dict()
    assert payload["code"] == "llm_error" and payload["type"] == "LLMError"
    assert payload["message"] == "provider returned unparseable output"
    assert payload["details"] == {"provider": "fake", "model": "m", "purpose": "tests"}
    assert json.loads(json.dumps(payload)) == payload, "must fit error_details JSONB"


def test_every_pipeline_error_is_catchable_as_app_error() -> None:
    for error in (AdapterError("a"), SegmentationError("s"), LLMError("l"), TraceabilityError("t")):
        assert isinstance(error, AppError)


def test_error_codes_are_distinct_and_stable() -> None:
    codes = [
        AppError.code,
        AdapterError.code,
        SegmentationError.code,
        LLMError.code,
        TraceabilityError.code,
    ]
    assert codes == [
        "app_error",
        "adapter_error",
        "segmentation_error",
        "llm_error",
        "traceability_error",
    ]
    assert len(set(codes)) == len(codes)


def test_error_details_default_to_an_empty_dict() -> None:
    assert AppError("boom").to_dict()["details"] == {}
