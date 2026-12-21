"""Model capabilities: what may be asked for, and that the ask actually arrives.

Two things were conflated and are now separate:

* **An output ceiling is a property of the model.** It used to be checked
  against one deployment-wide scalar, so raising it for one stage raised the
  permitted maximum for every other model at once.
* **A thinking level that is silently ignored is indistinguishable from one
  that was honoured.** An operator who sets `high` and gets the model's own
  default has no way to tell, which is why an unsupported level is refused
  rather than dropped.

The tests below check the capability table, the guard at the provider boundary,
and — the part that matters most — that the configured ceiling and level reach
the **provider request**, not merely the settings object. That is the gap this
repository has been caught by twice: a setting nobody passes on is a setting
that does nothing.

Offline throughout: the Gemini adapter is exercised through a stubbed SDK
client, so no key, no network and no call.
"""

from typing import Any, ClassVar

import pytest

from app.config import Settings
from app.core.errors import LLMError
from app.llm.capabilities import (
    DEFAULT_CAPABILITY,
    MODEL_CAPABILITIES,
    THINKING_LEVELS,
    ModelCapability,
    capability_for,
    effective_output_ceiling_limit,
    supports_thinking,
    validate_model_limits,
)
from app.schemas.flow import Flow

LIVE_MODEL = "gemini-3-flash-preview"


def settings(**overrides: Any) -> Settings:
    return Settings(_env_file=None, **overrides)


# --- 1. the table ---------------------------------------------------------------


def test_the_live_model_declares_its_documented_ceiling_and_levels() -> None:
    capability = capability_for(LIVE_MODEL)

    assert capability.max_output_tokens == 65_536
    assert capability.thinking_levels == THINKING_LEVELS
    assert THINKING_LEVELS == ("minimal", "low", "medium", "high")
    # Documented and observed are different facts, and both are reported.
    assert capability.observed_max_output_tokens == 40_000
    assert capability.observed_max_output_tokens < capability.max_output_tokens
    assert capability.notes


def test_an_unknown_model_asserts_no_capability_at_all() -> None:
    """**`None` is "not known", not "assume something small".**

    An earlier version of this table guessed a cautious 16,000 for anything
    unlisted, which refused this repository's own working 32,000 stage-1
    ceiling at startup. A table that breaks a valid configuration because it
    has not been taught about a model is worse than no table.
    """
    for model in ("some-unlisted-model", "gemini-3.8-flash", "", None):
        capability = capability_for(model)
        assert capability is DEFAULT_CAPABILITY
        assert capability.max_output_tokens is None
        assert capability.thinking_levels is None
        assert capability.permits_output_tokens(1_000_000)
        assert capability.permits_thinking("high")


def test_a_model_known_to_have_no_thinking_control_refuses_a_level() -> None:
    """The distinction `None` vs `()` carries, asserted directly."""
    unknown = ModelCapability()
    none_at_all = ModelCapability(thinking_levels=())

    assert unknown.permits_thinking("high"), "unknown must not refuse"
    assert not none_at_all.permits_thinking("high"), "known-absent must refuse"
    assert none_at_all.permits_thinking(None), "sending nothing is always fine"


def test_prefix_matching_is_deliberately_not_done() -> None:
    """A shared prefix is not a shared limit.

    `gemini-3-flash-preview-02` would be a different model with possibly
    different limits, and inheriting a ceiling from a prefix is how one gets
    applied to a model that never accepted it.
    """
    assert capability_for(f"{LIVE_MODEL}-02") is DEFAULT_CAPABILITY
    assert supports_thinking(LIVE_MODEL)


def test_the_table_is_internally_consistent() -> None:
    """Every declared level is a real one, and observed never exceeds documented."""
    for model, capability in MODEL_CAPABILITIES.items():
        assert set(capability.thinking_levels or ()) <= set(THINKING_LEVELS), model
        if capability.observed_max_output_tokens and capability.max_output_tokens:
            assert capability.observed_max_output_tokens <= capability.max_output_tokens, model


# --- 2. the guard at the provider boundary --------------------------------------


def test_the_effective_limit_prefers_an_explicit_setting() -> None:
    """An operator may constrain below the model, never silently above it."""
    assert effective_output_ceiling_limit(settings(gemini_model_flow=LIVE_MODEL)) == 65_536
    # Lowering the supported maximum below a configured ceiling is itself
    # refused by `Settings`, so the ceilings come down with it - which is the
    # point: an explicit bound constrains the whole deployment, not just a label.
    constrained = settings(
        gemini_model_flow=LIVE_MODEL,
        llm_max_output_tokens_supported=20_000,
        flow_stage1_max_output_tokens=20_000,
        testgen_max_output_tokens=16_000,
    )
    assert effective_output_ceiling_limit(constrained) == 20_000
    assert effective_output_ceiling_limit(settings()) is None, "unknown model"


def test_a_ceiling_over_the_models_maximum_is_refused_before_any_call() -> None:
    """`get_provider` is the first point both halves are known, and it is free."""
    with pytest.raises(LLMError) as exc:
        validate_model_limits(
            settings(gemini_model_flow=LIVE_MODEL, flow_stage1_max_output_tokens=70_000)
        )

    details = exc.value.details
    assert details["setting"] == "FLOW_STAGE1_MAX_OUTPUT_TOKENS"
    assert details["configured"] == 70_000
    assert details["supported_max_output_tokens"] == 65_536
    assert details["model"] == LIVE_MODEL


def test_the_documented_ceiling_itself_is_admissible() -> None:
    """65,536 is a maximum that may be used, not one to stay below."""
    validate_model_limits(
        settings(gemini_model_flow=LIVE_MODEL, flow_stage1_max_output_tokens=65_536)
    )


def test_every_guarded_purpose_is_actually_guarded() -> None:
    """A purpose missing from the list is one that can be configured past the model.

    Derived from `configured_output_ceilings` rather than restated, so a new
    per-purpose ceiling is covered the moment it is added to that list.
    """
    configured = settings(gemini_model_flow=LIVE_MODEL)
    assert len(configured.configured_output_ceilings) >= 12
    for name in configured.configured_output_ceilings:
        with pytest.raises(LLMError) as exc:
            validate_model_limits(settings(gemini_model_flow=LIVE_MODEL, **{name: 70_000}))
        assert exc.value.details["setting"] == name.upper()


def test_an_unsupported_thinking_level_is_refused_not_dropped() -> None:
    """The whole point: a level that would be ignored must be reported instead."""
    constrained = ModelCapability(max_output_tokens=65_536, thinking_levels=("low",))
    MODEL_CAPABILITIES["test-only-low-thinking"] = constrained
    try:
        with pytest.raises(LLMError) as exc:
            validate_model_limits(
                settings(
                    gemini_model_flow="test-only-low-thinking",
                    # Lowered so the offender is unambiguous: stage 1 defaults
                    # to `high` and is checked first, and this test is about
                    # which setting gets named.
                    flow_stage1_thinking_level="low",
                    testgen_thinking_level="high",
                )
            )
        details = exc.value.details
        assert details["setting"] == "TESTGEN_THINKING_LEVEL"
        assert details["configured"] == "high"
        assert details["supported_thinking_levels"] == ["low"]
        assert "LLM_THINKING_STRICT=false" in details["hint"]
    finally:
        del MODEL_CAPABILITIES["test-only-low-thinking"]


def test_strictness_can_be_turned_off_for_an_unrecorded_model() -> None:
    """An escape hatch, so the table cannot block a legitimate deployment."""
    constrained = ModelCapability(max_output_tokens=65_536, thinking_levels=("low",))
    MODEL_CAPABILITIES["test-only-low-thinking"] = constrained
    try:
        validate_model_limits(
            settings(
                gemini_model_flow="test-only-low-thinking",
                testgen_thinking_level="high",
                llm_thinking_strict=False,
            )
        )
    finally:
        del MODEL_CAPABILITIES["test-only-low-thinking"]


def test_the_live_configuration_passes_its_own_guard() -> None:
    """The deployment's real `.env` must not be refused by the work that guards it."""
    validate_model_limits(Settings())


# --- 3. the configuration reaches the request -----------------------------------


class _StubModels:
    """Records the config dict the adapter hands the SDK."""

    def __init__(self, payload: str) -> None:
        self.payload = payload
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)

        class _Usage:
            prompt_token_count = 10
            candidates_token_count = 20
            cached_content_token_count = 0
            thoughts_token_count = 5

        class _Response:
            text = self.payload
            usage_metadata = _Usage()
            candidates: ClassVar[list[Any]] = []
            prompt_feedback = None

        return _Response()


class _StubClient:
    def __init__(self, payload: str) -> None:
        self.models = _StubModels(payload)


def gemini_provider(payload: str, **overrides: Any) -> tuple[Any, _StubClient]:
    """A `GeminiProvider` with its SDK client replaced, so nothing is called."""
    from app.llm.gemini import GeminiProvider

    configured = Settings(
        _env_file=None,
        llm_provider="gemini",
        gemini_use_vertex=True,
        gemini_vertex_auth="adc",
        gemini_project="p",
        gemini_location="global",
        **overrides,
    )
    client = _StubClient(payload)
    return GeminiProvider(settings=configured, client=client), client


MINIMAL_FLOW = (
    '{"name":"F","screens":[{"screen_id":"home","name":"Home",'
    '"source_refs":[{"segment_id":"seg_aaaaaa_0001","confidence":"explicit"}]}],'
    '"navigation":[],"rules":[],'
    '"source_refs":[{"segment_id":"seg_aaaaaa_0001","confidence":"explicit"}]}'
)


def test_the_requested_ceiling_and_level_reach_the_provider_request() -> None:
    """**The assertion that a setting does something.**

    Checked on the config dict the adapter builds, which is the last thing
    before the SDK - so a value that is configured, selected per purpose and
    then dropped on the way out cannot pass.
    """
    provider, client = gemini_provider(MINIMAL_FLOW, gemini_model_flow=LIVE_MODEL)

    provider.generate_structured(
        schema=Flow,
        prompt="p",
        purpose="flow_reconstruction_stage1",
        max_output_tokens=65_536,
        thinking_level="high",
    )

    sent = client.models.calls[0]
    assert sent["model"] == LIVE_MODEL
    assert sent["config"]["max_output_tokens"] == 65_536
    assert sent["config"]["thinking_config"] == {"thinking_level": "high"}


def test_no_thinking_config_is_sent_when_no_level_is_chosen() -> None:
    """Unsupported parameters are omitted rather than sent as null."""
    provider, client = gemini_provider(MINIMAL_FLOW, gemini_model_flow=LIVE_MODEL)

    provider.generate_structured(schema=Flow, prompt="p", max_output_tokens=1_000)

    config = client.models.calls[0]["config"]
    assert "thinking_config" not in config
    assert config["max_output_tokens"] == 1_000


def test_a_level_is_refused_for_a_model_known_to_have_none() -> None:
    """The adapter will not send a field the model certainly rejects.

    Refused rather than quietly dropped, for the same reason the settings guard
    refuses: a caller that chose a level must not be told nothing happened.
    """
    MODEL_CAPABILITIES["test-only-no-thinking"] = ModelCapability(
        max_output_tokens=8_000, thinking_levels=()
    )
    try:
        provider, client = gemini_provider(MINIMAL_FLOW, gemini_model_flow="test-only-no-thinking")
        with pytest.raises(LLMError, match="does not support a thinking level"):
            provider.generate_structured(
                schema=Flow, prompt="p", thinking_level="high", purpose="x"
            )
        assert client.models.calls == [], "nothing was sent"
    finally:
        del MODEL_CAPABILITIES["test-only-no-thinking"]


def test_the_endpoint_and_auth_choice_is_recorded_on_the_request() -> None:
    """Vertex/ADC routing stays explicit and is reported, unchanged by this work."""
    provider, _ = gemini_provider(MINIMAL_FLOW, gemini_model_flow=LIVE_MODEL)
    result = provider.generate_structured(schema=Flow, prompt="p", purpose="x")

    metadata = result.request_metadata
    assert metadata["endpoint"] == "vertex"
    assert metadata["auth"] == "adc"
    assert metadata["model"] == LIVE_MODEL
    assert metadata["max_output_tokens"] == Settings(_env_file=None).llm_max_output_tokens


def test_usage_including_thinking_tokens_is_recorded() -> None:
    """Thinking bills as output, so it has to be counted, not just permitted."""
    provider, _ = gemini_provider(MINIMAL_FLOW, gemini_model_flow=LIVE_MODEL)
    result = provider.generate_structured(schema=Flow, prompt="p", purpose="x")

    # **Thinking is counted INSIDE `output_tokens`**, which is how this project
    # prices it: 20 generated + 5 thinking = 25 billable output tokens. The raw
    # thinking count travels alongside, so a reader can see the split.
    assert result.usage.input_tokens == 10
    assert result.usage.output_tokens == 25
    assert result.response_metadata.get("thoughts_token_count") == 5
