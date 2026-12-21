"""Configuration tests.

`Settings` is constructed with `_env_file=None` throughout, so a developer's
local `.env` can never change what these assert.
"""

import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config import Settings, get_settings
from app.flow.batching import DEFAULT_BATCH_MAX_ELEMENTS
from app.flow.prompt import DEFAULT_MAX_SEGMENTS

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def settings(**overrides: object) -> Settings:
    """Settings isolated from the local .env file."""
    return Settings(_env_file=None, **overrides)  # type: ignore[arg-type]


# --- defaults ------------------------------------------------------------------


def test_flow_max_segments_defaults_to_the_prompt_layer_limit() -> None:
    assert settings().flow_max_segments == 400


def test_flow_repair_attempts_defaults_to_no_repair() -> None:
    """A repair is a second full-price generation, so it is opt-in.

    It was 1. On the transcript path the repair turned out to be the most
    expensive call in a run — re-asking for a whole evidence batch to fix three
    missing fields, at 14,340 output tokens against a 16,000 ceiling — so the
    default is now off and an operator raises it deliberately.
    """
    assert settings().flow_repair_attempts == 0


def test_flow_max_segments_does_not_drift_from_the_prompt_constant() -> None:
    """`app.config` mirrors the constant instead of importing a feature package."""
    assert settings().flow_max_segments == DEFAULT_MAX_SEGMENTS


def test_flow_batch_max_elements_does_not_drift_from_the_batching_constant() -> None:
    """The same mirroring rule as every other bound the planner reads."""
    assert settings().flow_batch_max_elements == DEFAULT_BATCH_MAX_ELEMENTS


def test_the_element_bound_is_a_call_size_not_a_refusal_threshold() -> None:
    """It must stay well under the cap, or it stops bounding and starts refusing."""
    assert settings().flow_batch_max_elements < settings().flow_max_segments


@pytest.mark.parametrize("value", [0, -1])
def test_flow_batch_max_elements_must_be_positive(value: int) -> None:
    with pytest.raises(ValidationError) as exc:
        settings(flow_batch_max_elements=value)
    assert exc.value.errors()[0]["loc"] == ("flow_batch_max_elements",)


def test_flow_batch_max_elements_reads_its_environment_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FLOW_BATCH_MAX_ELEMENTS", "15")
    assert settings().flow_batch_max_elements == 15


# --- environment overrides --------------------------------------------------------


def test_flow_max_segments_reads_its_environment_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FLOW_MAX_SEGMENTS", "25")
    assert settings().flow_max_segments == 25


def test_flow_repair_attempts_reads_its_environment_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FLOW_REPAIR_ATTEMPTS", "3")
    assert settings().flow_repair_attempts == 3


def test_repair_can_be_disabled_through_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FLOW_REPAIR_ATTEMPTS", "0")
    assert settings().flow_repair_attempts == 0


def test_environment_variable_names_are_case_insensitive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("flow_max_segments", "7")
    assert settings().flow_max_segments == 7


# --- validation ---------------------------------------------------------------------


@pytest.mark.parametrize("value", [0, -1, -400])
def test_flow_max_segments_must_be_positive(value: int) -> None:
    with pytest.raises(ValidationError) as exc:
        settings(flow_max_segments=value)
    assert exc.value.errors()[0]["loc"] == ("flow_max_segments",)


def test_flow_repair_attempts_may_not_be_negative() -> None:
    with pytest.raises(ValidationError) as exc:
        settings(flow_repair_attempts=-1)
    assert exc.value.errors()[0]["loc"] == ("flow_repair_attempts",)


def test_zero_repair_attempts_is_valid() -> None:
    assert settings(flow_repair_attempts=0).flow_repair_attempts == 0


@pytest.mark.parametrize("value", ["many", "", "1.5"])
def test_non_integer_values_are_rejected(value: str) -> None:
    with pytest.raises(ValidationError):
        settings(flow_max_segments=value)


# --- existing behaviour is unchanged ----------------------------------------------------


def test_existing_llm_settings_keep_their_defaults() -> None:
    configured = settings()
    assert configured.llm_provider == "anthropic"
    assert configured.llm_model_flow == "claude-opus-5"
    assert configured.llm_model_tests == "claude-opus-5"
    assert configured.llm_timeout_seconds == 600.0
    # Was 2. An SDK retry is an invisible second billable generation, so the
    # default is none and an operator opts in for an unattended workload.
    assert configured.llm_max_retries == 0
    assert configured.llm_max_output_tokens == 16000
    assert configured.llm_api_key is None


def test_gemini_settings_have_safe_defaults() -> None:
    """Every field `app.llm.gemini` reads, with no Gemini environment set.

    Safe means two things: no credential is invented, and the endpoint stays
    the Google AI Studio one until an operator opts into Vertex AI.
    """
    configured = settings()
    assert configured.gemini_api_key is None
    assert configured.gemini_model_flow == "gemini-3.8-flash"
    assert configured.gemini_model_tests == "gemini-3.8-flash"
    assert configured.gemini_model_transcription == "gemini-3-flash-preview"
    assert configured.gemini_use_vertex is False
    assert configured.gemini_project is None
    assert configured.gemini_location == "global"


def test_gemini_can_be_selected_through_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test-key")
    monkeypatch.setenv("GEMINI_MODEL_FLOW", "gemini-3.7-flash")
    monkeypatch.setenv("GEMINI_MODEL_TESTS", "gemini-3.6-flash")

    configured = settings()
    assert configured.llm_provider == "gemini"
    assert configured.gemini_api_key is not None
    assert configured.gemini_api_key.get_secret_value() == "gemini-test-key"
    assert configured.gemini_model_flow == "gemini-3.7-flash"
    assert configured.gemini_model_tests == "gemini-3.6-flash"


def test_selecting_gemini_leaves_the_anthropic_settings_intact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both providers stay configured side by side; neither key feeds the other."""
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic-test-key")

    configured = settings()
    assert configured.llm_api_key is not None
    assert configured.llm_api_key.get_secret_value() == "anthropic-test-key"
    assert configured.gemini_api_key is not None
    assert configured.gemini_api_key.get_secret_value() == "gemini-test-key"
    assert configured.llm_model_flow == "claude-opus-5"


def test_anthropic_is_still_selectable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    assert settings().llm_provider == "anthropic"


def test_llm_api_key_is_not_read_as_the_gemini_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_API_KEY", "anthropic-test-key")
    assert settings(llm_provider="gemini").gemini_api_key is None


def test_an_unknown_provider_is_rejected() -> None:
    with pytest.raises(ValidationError):
        settings(llm_provider="openai")


@pytest.mark.parametrize("provider", ["anthropic", "gemini"])
def test_llm_provider_accepts_both_supported_vendors(
    provider: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The two first-class providers, each selectable by name alone."""
    monkeypatch.setenv("LLM_PROVIDER", provider)
    assert settings().llm_provider == provider


# --- Gemini environment parsing ------------------------------------------------------


def test_gemini_transcription_model_reads_its_environment_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Read by `app.transcription.gemini`, which shares the Gemini credential."""
    monkeypatch.setenv("GEMINI_MODEL_TRANSCRIPTION", "gemini-custom-audio")
    assert settings().gemini_model_transcription == "gemini-custom-audio"


def test_vertex_settings_read_their_environment_variables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_USE_VERTEX", "true")
    monkeypatch.setenv("GEMINI_PROJECT", "ai-testing-agent-509802")
    monkeypatch.setenv("GEMINI_LOCATION", "us-central1")

    configured = settings()
    assert configured.gemini_use_vertex is True
    assert configured.gemini_project == "ai-testing-agent-509802"
    assert configured.gemini_location == "us-central1"


@pytest.mark.parametrize(
    ("value", "expected"),
    [("true", True), ("1", True), ("yes", True), ("false", False), ("0", False)],
)
def test_gemini_use_vertex_parses_the_usual_boolean_spellings(
    value: str, expected: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An operator writing `GEMINI_USE_VERTEX=1` must not silently get the other endpoint."""
    monkeypatch.setenv("GEMINI_USE_VERTEX", value)
    assert settings().gemini_use_vertex is expected


def test_google_api_key_is_accepted_as_the_gemini_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Vertex path uses a Google Cloud key, which operators export under this name."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "google-test-key")

    key = settings().gemini_api_key
    assert key is not None
    assert key.get_secret_value() == "google-test-key"


def test_the_explicit_gemini_key_wins_over_the_google_alias(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test-key")
    monkeypatch.setenv("GOOGLE_API_KEY", "google-test-key")

    key = settings().gemini_api_key
    assert key is not None
    assert key.get_secret_value() == "gemini-test-key"


def test_the_gemini_key_stays_secret_when_the_settings_are_rendered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test-key")
    assert "gemini-test-key" not in repr(settings())


def test_gemini_location_may_not_be_blank() -> None:
    """The SDK needs a location on the Vertex path; an empty string is a misconfiguration."""
    with pytest.raises(ValidationError) as exc:
        settings(gemini_location="")
    assert exc.value.errors()[0]["loc"] == ("gemini_location",)


# --- cost control (M3) --------------------------------------------------------------


def test_the_vertex_auth_mode_defaults_to_adc() -> None:
    """ADC is the credential model the standalone Vertex check proved out."""
    assert settings().gemini_vertex_auth == "adc"


@pytest.mark.parametrize("mode", ["adc", "api_key"])
def test_both_vertex_auth_modes_are_accepted(mode: str) -> None:
    assert settings(gemini_vertex_auth=mode).gemini_vertex_auth == mode


def test_an_unknown_vertex_auth_mode_is_rejected() -> None:
    """A typo must fail at startup, not silently pick an endpoint."""
    with pytest.raises(ValidationError) as exc:
        settings(gemini_vertex_auth="adc-ish")
    assert exc.value.errors()[0]["loc"] == ("gemini_vertex_auth",)


def test_the_run_budget_has_hard_defaults() -> None:
    """Raised from 12 when transcript synthesis became two stages.

    A 150-segment transcript is 6 chunks, so the worst case is 6 extractions +
    6 second looks + synthesis + navigation + one coverage repair = 15.
    """
    configured = settings()
    # Sized from the worst-case transcript plan 2*chunks + 9, which covers a
    # 600-segment transcript (40 chunks -> 89 calls) with a margin.
    assert configured.flow_max_provider_calls_per_run == 96
    assert configured.flow_max_output_tokens_per_run == 120_000


def test_the_walkthrough_budget_is_separate_and_larger() -> None:
    """The protected pipeline makes one call per screen, so it needs its own headroom."""
    configured = settings()
    assert (
        configured.flow_max_walkthrough_provider_calls_per_run
        > configured.flow_max_provider_calls_per_run
    )
    assert (
        configured.flow_max_walkthrough_output_tokens_per_run
        > configured.flow_max_output_tokens_per_run
    )


@pytest.mark.parametrize("value", [0, -1])
def test_the_run_budget_must_be_positive(value: int) -> None:
    with pytest.raises(ValidationError):
        settings(flow_max_provider_calls_per_run=value)


def test_every_transcript_stage_has_its_own_output_ceiling() -> None:
    """One shared ceiling is what truncated a real run."""
    configured = settings()
    ceilings = {
        configured.transcript_extraction_max_output_tokens,
        configured.transcript_second_look_max_output_tokens,
        configured.transcript_synthesis_max_output_tokens,
        configured.transcript_navigation_max_output_tokens,
        configured.transcript_coverage_repair_max_output_tokens,
    }
    assert len(ceilings) > 1, "the stages must not all share one value"
    assert all(value < configured.llm_max_output_tokens for value in ceilings)


def test_extraction_and_second_look_think_low_by_default() -> None:
    configured = settings()
    assert configured.transcript_extraction_thinking_level == "low"
    assert configured.transcript_second_look_thinking_level == "low"


@pytest.mark.parametrize("level", ["minimal", "low", "medium", "high"])
def test_every_thinking_level_is_configurable(level: str) -> None:
    assert (
        settings(transcript_synthesis_thinking_level=level).transcript_synthesis_thinking_level
        == level
    )


def test_an_unknown_thinking_level_is_rejected() -> None:
    """A typo must fail at startup rather than at the first provider call."""
    with pytest.raises(ValidationError) as exc:
        settings(transcript_extraction_thinking_level="lowish")
    assert exc.value.errors()[0]["loc"] == ("transcript_extraction_thinking_level",)


def test_the_verified_published_rates_are_the_defaults() -> None:
    """The budget is enforced in money, so the rates are configuration, not notes.

    Verified Gemini 3 Flash Preview, Global Standard, USD per 1,000,000 tokens.
    Output is priced INCLUDING reasoning, which is why thinking tokens are
    counted as output everywhere in this project.
    """
    configured = settings()
    assert configured.llm_price_input_per_million_usd == 0.50
    assert configured.llm_price_audio_input_per_million_usd == 1.00
    assert configured.llm_price_output_per_million_usd == 3.00
    assert configured.llm_price_currency == "INR"


def test_audio_input_is_priced_above_text_input() -> None:
    """Two rates, because Google charges two; conflating them undercharges voice."""
    configured = settings()
    assert (
        configured.llm_price_audio_input_per_million_usd
        > configured.llm_price_input_per_million_usd
    )


def test_the_usd_conversion_is_conservative_and_explicit() -> None:
    """No exchange-rate lookup: a rate move must not silently devalue the ceiling."""
    assert settings().llm_usd_to_inr == 100.0


def test_the_input_estimate_errs_toward_over_reserving() -> None:
    """Fewer characters per token means more estimated tokens, so a bigger hold."""
    assert settings().llm_estimated_chars_per_token <= 4.0


def test_telemetry_is_on_by_default() -> None:
    """A budget that cannot be measured cannot be managed.

    Asserted on the field's declared default rather than on a resolved
    `Settings`, because `conftest` redirects `FLOW_TELEMETRY_DIR` for the whole
    session to keep test calls out of the repository's own cost record.
    """
    assert Settings.model_fields["flow_telemetry_dir"].default == "flow-telemetry"


def env_template_lines() -> list[str]:
    return (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8").splitlines()


def test_gemini_settings_are_documented_in_the_env_template_without_a_key() -> None:
    lines = env_template_lines()
    assert "GEMINI_API_KEY=" in lines, "the key must be present and left blank"
    assert "GEMINI_MODEL_TESTS=gemini-3-flash-preview" in lines
    assert "GEMINI_MODEL_TRANSCRIPTION=gemini-3-flash-preview" in lines
    assert "GEMINI_USE_VERTEX=false" in lines
    # The credential model is stated rather than inferred: see
    # `app.llm.gemini.resolve_gemini_endpoint`.
    assert "GEMINI_VERTEX_AUTH=adc" in lines
    assert "GEMINI_PROJECT=" in lines, "the project must be present and left blank"
    assert "GEMINI_LOCATION=global" in lines
    assert not [
        line for line in lines if line.startswith("GEMINI_API_KEY=") and line != "GEMINI_API_KEY="
    ]


def test_the_template_pins_the_flow_reconstruction_configuration() -> None:
    """M3 runs on Gemini, staged, with repair OFF — stated, not assumed.

    A `400 INVALID_ARGUMENT` was reported against a model this template did not
    name, because the failing run was configured entirely by shell overrides.
    Pinning the four settings here is what makes "which configuration failed?"
    answerable from the repository.
    """
    lines = env_template_lines()

    assert "LLM_PROVIDER=gemini" in lines
    assert "GEMINI_MODEL_FLOW=gemini-3-flash-preview" in lines
    assert "FLOW_STAGED_GENERATION=true" in lines
    # Repair is off by default now: it is a second full-price generation, and on
    # the transcript path it was the most expensive call in a run.
    assert "FLOW_REPAIR_ATTEMPTS=0" in lines


def test_the_template_documents_the_cost_controls() -> None:
    """Every ceiling an operator must be able to find before a paid run."""
    lines = env_template_lines()

    for line in (
        "LLM_MAX_RETRIES=0",
        "FLOW_REPAIR_ATTEMPTS=0",
        "FLOW_MAX_PROVIDER_CALLS_PER_RUN=18",
        "FLOW_MAX_OUTPUT_TOKENS_PER_RUN=120000",
        # 500, raised from 200 once bounded batching made long captures
        # processable: a 1,200-observation capture of 200 distinct screens plans
        # about 228 calls, which the old ceiling refused.
        "FLOW_MAX_WALKTHROUGH_PROVIDER_CALLS_PER_RUN=500",
        # The working size of one call inside a reconstruction, as distinct from
        # FLOW_MAX_SEGMENTS, which refuses a whole one. An operator sizing a
        # paid run on a long capture needs both.
        "FLOW_BATCH_MAX_SEGMENTS=60",
        "FLOW_BATCH_MAX_CHARS=24000",
        "FLOW_GROUP_BATCH_MAX_SEGMENTS=120",
        "FLOW_GROUP_BATCH_MAX_CHARS=32000",
        "FLOW_MOVEMENT_BATCH_MAX_ITEMS=25",
        "TRANSCRIPT_EXTRACTION_MAX_OUTPUT_TOKENS=10000",
        "TRANSCRIPT_SECOND_LOOK_MAX_OUTPUT_TOKENS=4000",
        "TRANSCRIPT_SYNTHESIS_MAX_OUTPUT_TOKENS=14000",
        "TRANSCRIPT_NAVIGATION_MAX_OUTPUT_TOKENS=4000",
        "TRANSCRIPT_NAVIGATION_THINKING_LEVEL=low",
        "TRANSCRIPT_COVERAGE_REPAIR_MAX_OUTPUT_TOKENS=10000",
        "TRANSCRIPT_EXTRACTION_THINKING_LEVEL=low",
        "TRANSCRIPT_SECOND_LOOK_THINKING_LEVEL=low",
        "FLOW_TELEMETRY_DIR=flow-telemetry",
    ):
        assert line in lines, line


def test_the_template_documents_the_project_wide_budget() -> None:
    """One cumulative ceiling, discoverable before any paid run.

    The per-run limits bound a single reconstruction; these bound the project
    total across transcripts, audio and test generation together. The two
    secondary envelopes are deliberately asserted as *commented out*: they are
    derived from the money ceiling now, and an uncommented literal in the
    template is how they came to be pinned at 400-era values in a deployment
    whose ceiling had moved to 1,000.
    """
    lines = env_template_lines()
    for line in (
        "LLM_PROJECT_BUDGET_ENABLED=true",
        "# LLM_PROJECT_MAX_CALLS=400",
        "# LLM_PROJECT_MAX_OUTPUT_TOKENS=1400000",
        "LLM_BUDGET_SCOPE=project",
    ):
        assert line in lines, line
    assert "LLM_PROJECT_MAX_CALLS=400" not in lines, "must stay commented, not pinned"
    assert "LLM_PROJECT_MAX_OUTPUT_TOKENS=1400000" not in lines


def test_the_project_budget_has_hard_defaults() -> None:
    """On by default: an unbounded project total is never the resting state.

    `llm_project_budget_enabled` is asserted on the field's declared default
    rather than on a resolved `Settings`, because `conftest` turns it off for the
    whole session - the ledger writes on its own engine, which is the development
    database, and the suite must not spend the real budget.
    """
    assert Settings.model_fields["llm_project_budget_enabled"].default is True
    configured = settings()
    # The real budget: INR 400 of an INR 500 total, leaving INR 100 in reserve
    # for the exchange-rate and billing differences this config cannot see.
    assert configured.llm_project_max_cost_inr == 400.0
    assert configured.llm_budget_scope == "project"
    # Secondary envelopes, now derived. The numbers are unchanged at the default
    # ceiling - the derivation reproduces the literals it replaced exactly, so
    # an unconfigured deployment is bounded by the same two values as before.
    assert configured.llm_project_max_calls == 400
    assert configured.llm_project_max_output_tokens == 1_400_000


def test_the_secondary_envelopes_are_unset_by_default() -> None:
    """`None` is the sentinel for "derived", so the default must be `None`.

    Asserted on the declared fields, not a resolved `Settings`, because the
    validator fills both on every construction path - which is the point, and
    also why this is the only place the sentinel is visible.
    """
    assert Settings.model_fields["llm_project_max_calls"].default is None
    assert Settings.model_fields["llm_project_max_output_tokens"].default is None


def test_the_token_envelope_is_sized_just_above_what_the_money_buys() -> None:
    """Otherwise it is dead weight, which 3,000,000 was.

    INR 400 at INR 300 per 1M output tokens buys 1,333,333 of them, so a
    3,000,000-token envelope could never be reached and enforced nothing. It is
    kept only as a backstop for a price list misconfigured to zero, which means
    it belongs just *above* the money ceiling's reach, not far beyond it.
    """
    configured = settings()
    inr_per_million_output = configured.llm_price_output_per_million_usd * configured.llm_usd_to_inr
    affordable = int(configured.llm_project_max_cost_inr / inr_per_million_output * 1_000_000)

    assert configured.llm_project_output_token_envelope > affordable, "still a backstop"
    assert configured.llm_project_output_token_envelope < affordable * 2, "but not dead weight"


def test_the_envelopes_follow_a_raised_money_ceiling() -> None:
    """The defect this derivation removes, at the ceiling that exposed it.

    Both envelopes were literals sized against INR 400 while documenting
    themselves as sized against "what the money ceiling can buy". The ceiling
    moved to INR 1,000 and they did not, so the token envelope - a backstop for
    an unpriced misconfiguration - became the guard that bound first, 1,933,333
    tokens below what the money ceiling admitted. Asserting the *relationship*
    rather than the two numbers is what makes the next raise safe.
    """
    raised = settings(llm_project_max_cost_inr=1_000.0)

    assert raised.affordable_output_tokens == 3_333_333
    assert raised.llm_project_output_token_envelope == 3_500_000
    assert raised.llm_project_calls_envelope == 1_000
    assert not raised.budget_envelope_basis["binds_before_cost"]


def test_the_envelopes_follow_the_deployment_ceiling_under_either_name() -> None:
    """`LLM_DEPLOYMENT_MAX_COST_INR` is the same allowance under an accurate name.

    It wins when set, so the derivation must size against it - otherwise a
    deployment that adopts the accurate name gets envelopes sized for the
    historical one, which is the original drift in a new disguise.
    """
    explicit = settings(llm_project_max_cost_inr=400.0, llm_deployment_max_cost_inr=1_000.0)

    assert explicit.deployment_max_cost_inr == 1_000.0
    assert explicit.llm_project_output_token_envelope == 3_500_000
    assert explicit.llm_project_calls_envelope == 1_000


def test_a_pinned_envelope_is_honoured_and_reported_as_binding() -> None:
    """Pinning one below the ceiling's reach is legitimate, and must be visible.

    A deployment may genuinely want token exposure to bind before cost. That is
    not refused - but it is the state in which every cost figure reads as
    headroom that cannot actually be spent, so it is reported.
    """
    pinned = settings(llm_project_max_cost_inr=1_000.0, llm_project_max_output_tokens=1_400_000)
    basis = pinned.budget_envelope_basis

    assert pinned.llm_project_output_token_envelope == 1_400_000, "honoured, not overridden"
    assert basis["binds_before_cost"] is True
    assert basis["output_tokens_derived"] is False
    # The call envelope was not pinned, so it still follows the ceiling. The two
    # are resolved independently: pinning one must not silently freeze the other.
    assert basis["calls_derived"] is True
    assert pinned.llm_project_calls_envelope == 1_000


def test_the_envelopes_fall_back_to_literals_when_output_is_unpriced() -> None:
    """The one case the derivation cannot express is the one it exists for.

    With the output rate at zero the money ceiling buys an unbounded quantity,
    so there is nothing to size against - and cost cannot bind either, which
    leaves these envelopes as the only guard. They take the historical literals
    rather than becoming unbounded themselves.
    """
    unpriced = settings(llm_price_output_per_million_usd=0.0)

    assert unpriced.affordable_output_tokens is None
    assert unpriced.llm_project_output_token_envelope == 1_400_000
    assert unpriced.llm_project_calls_envelope == 400
    assert unpriced.budget_envelope_basis["priced"] is False
    assert unpriced.budget_envelope_basis["binds_before_cost"] is False


def test_the_derived_flag_survives_the_validator_filling_the_field() -> None:
    """`model_fields_set` cannot carry this, which is why private attrs do.

    Assigning the derived value inside the validator adds the field to
    `model_fields_set`, so after resolution an explicitly configured envelope
    and a derived one are indistinguishable by that route - the same trap, in a
    different disguise, as the one `_resolve_output_ceilings` documents. This
    pins the distinction the budget endpoint reports.
    """
    derived = settings()
    pinned = settings(llm_project_max_calls=42)

    assert "llm_project_max_calls" in derived.model_fields_set, "the trap itself"
    assert derived.budget_envelope_basis["calls_derived"] is True
    assert pinned.budget_envelope_basis["calls_derived"] is False
    assert pinned.llm_project_calls_envelope == 42


def test_the_money_ceiling_is_resolved_in_one_place() -> None:
    """The ledger reads the settings property rather than re-deciding precedence.

    Two copies of "which setting name wins" is how two numbers that must agree
    stop agreeing, and the derived envelopes now depend on the same answer.
    """
    source = (PROJECT_ROOT / "app" / "llm" / "ledger.py").read_text(encoding="utf-8")
    assert "deployment_max_cost_inr" in source
    assert "llm_deployment_max_cost_inr" not in source, "precedence belongs to Settings"


def test_the_project_budget_must_be_positive() -> None:
    with pytest.raises(ValidationError):
        settings(llm_project_max_calls=0)
    with pytest.raises(ValidationError):
        settings(llm_project_max_output_tokens=0)


def test_the_template_pins_the_verified_rates_and_the_money_ceiling() -> None:
    """An operator must be able to read the whole cost model from the template."""
    lines = env_template_lines()
    for line in (
        "LLM_PRICE_INPUT_PER_MILLION_USD=0.50",
        "LLM_PRICE_AUDIO_INPUT_PER_MILLION_USD=1.00",
        "LLM_PRICE_OUTPUT_PER_MILLION_USD=3.00",
        "LLM_USD_TO_INR=100",
        "LLM_PRICE_CURRENCY=INR",
        "LLM_PROJECT_MAX_COST_INR=400",
    ):
        assert line in lines, line


def test_the_template_leaves_the_output_budget_alone() -> None:
    """Deliberately unchanged: the corrected schema is tried on the current budget first."""
    assert "LLM_MAX_OUTPUT_TOKENS=16000" in env_template_lines()


def test_the_other_providers_are_still_configurable() -> None:
    """Selecting Gemini in the template narrows nothing: both alternatives remain."""
    template = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")

    assert "anthropic | gemini | openrouter" in template
    for line in ("LLM_API_KEY=", "OPENROUTER_API_KEY=", "OPENROUTER_MODEL_FLOW="):
        assert line in template


def test_openrouter_settings_default_to_unset() -> None:
    """No key and no model: OpenRouter fronts many vendors, so the operator picks."""
    configured = settings()
    assert configured.openrouter_api_key is None
    assert configured.openrouter_model_flow is None
    assert configured.openrouter_model_tests is None


def test_openrouter_can_be_selected_through_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "openrouter-test-key")
    monkeypatch.setenv("OPENROUTER_MODEL_FLOW", "vendor/flow-model")
    monkeypatch.setenv("OPENROUTER_MODEL_TESTS", "vendor/tests-model")

    configured = settings()
    assert configured.llm_provider == "openrouter"
    assert configured.openrouter_api_key is not None
    assert configured.openrouter_api_key.get_secret_value() == "openrouter-test-key"
    assert configured.openrouter_model_flow == "vendor/flow-model"
    assert configured.openrouter_model_tests == "vendor/tests-model"


def test_selecting_openrouter_leaves_the_other_providers_intact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "openrouter-test-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic-test-key")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test-key")

    configured = settings()
    assert configured.llm_api_key is not None
    assert configured.llm_api_key.get_secret_value() == "anthropic-test-key"
    assert configured.gemini_api_key is not None
    assert configured.gemini_api_key.get_secret_value() == "gemini-test-key"
    assert configured.llm_model_flow == "claude-opus-5"
    assert configured.gemini_model_flow == "gemini-3.8-flash"


def test_other_keys_are_not_read_as_the_openrouter_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_API_KEY", "anthropic-test-key")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-test-key")
    assert settings(llm_provider="openrouter").openrouter_api_key is None


def test_openrouter_settings_are_documented_in_the_env_template_without_a_key() -> None:
    lines = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
    for name in ("OPENROUTER_API_KEY", "OPENROUTER_MODEL_FLOW", "OPENROUTER_MODEL_TESTS"):
        assert f"{name}=" in lines, f"{name} must be present and left blank"
    assert not [
        line
        for line in lines
        if line.startswith("OPENROUTER_API_KEY=") and line != "OPENROUTER_API_KEY="
    ]


def test_existing_application_settings_keep_their_defaults() -> None:
    configured = settings()
    assert configured.app_env == "development"
    assert configured.app_debug is False, "R-R13: debug is opt-in"
    assert configured.demo_api_enabled is True
    assert configured.storage_uploads_dir == "storage/uploads"
    assert configured.database_url.startswith("postgresql+psycopg://")


def test_get_settings_is_cached() -> None:
    assert get_settings() is get_settings()


def test_the_new_settings_are_documented_in_the_env_template() -> None:
    template = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
    assert "FLOW_MAX_SEGMENTS=400" in template
    assert "FLOW_REPAIR_ATTEMPTS=0" in template


# --- the service reads the configured limit ------------------------------------------------


def test_service_takes_its_segment_limit_from_configuration() -> None:
    from app.flow.service import FlowReconstructionService

    service = FlowReconstructionService(settings=settings(flow_max_segments=12))
    assert service.max_segments == 12


def test_an_explicit_argument_still_overrides_configuration() -> None:
    from app.flow.service import FlowReconstructionService

    service = FlowReconstructionService(settings=settings(flow_max_segments=12), max_segments=3)
    assert service.max_segments == 3


def test_repair_attempts_bound_the_service() -> None:
    """The service reads this setting and nothing else bounds repair.

    Replaces the step 7 guard that asserted the setting was unread: bounded
    repair landed in step 9, so the setting is now the only limit on how many
    times a reconstruction may re-prompt.
    """
    source = (PROJECT_ROOT / "app" / "flow" / "service.py").read_text(encoding="utf-8")
    assert "flow_repair_attempts" in source
    assert "while True" not in source, "repair must be bounded, never an open loop"


# --- layering ---------------------------------------------------------------------------------


@pytest.mark.parametrize("package", ["anthropic", "google.genai"])
def test_importing_settings_pulls_in_no_vendor_sdk(package: str) -> None:
    """Neither vendor package may be reachable through `app.config`.

    Run in a subprocess so importing a vendor SDK here could not mask the
    result, and so the guard holds for the whole session rather than for
    whichever test happened to run first.
    """
    code = f"import sys; import app.config; print({package!r} in sys.modules)"
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False"


def test_config_defines_gemini_configuration_and_nothing_more() -> None:
    """Gemini *behaviour* belongs to `app.llm.gemini`, never to the config layer.

    Guards the split the Gemini fields were added under: config declares
    fields, the provider decides what they mean (which endpoint, which guard,
    which client).
    """
    source = (PROJECT_ROOT / "app" / "config.py").read_text(encoding="utf-8")
    assert "gemini_use_vertex" in source, "the field itself must be declared here"

    imports = [
        line for line in source.splitlines() if line.lstrip().startswith(("import ", "from "))
    ]
    assert not [line for line in imports if "genai" in line or "app.llm" in line], imports

    # Deciding *what* a Gemini setting means — which endpoint, which client —
    # is the provider's job, so none of its machinery may appear here.
    for forbidden in ("genai", "Client(", "generate_content", "vertexai=", "LLMError"):
        assert forbidden not in source, f"{forbidden!r} is provider logic, not configuration"
