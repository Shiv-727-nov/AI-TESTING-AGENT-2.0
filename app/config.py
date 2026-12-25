"""Application configuration.

All configuration is read from environment variables (or a local `.env` file
during development) via `pydantic-settings`. Nothing else in the codebase
should read `os.environ` directly — always go through `get_settings()`.

Covers the application, database, file storage and LLM provider settings.
Adapter- and export-specific settings arrive with their milestones.
"""

import re
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import (
    AliasChoices,
    BaseModel,
    Field,
    PrivateAttr,
    SecretStr,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

# The project root is the directory that contains `pyproject.toml`, i.e. the
# parent of the `app/` package. Resolving it here lets us load `.env` from a
# stable location regardless of where the process is launched from.
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

#: Gemini 3 thinking levels, lowercase as an operator writes them in `.env`.
#: A closed set so a typo fails at startup rather than at the first provider
#: call. `thinking_budget` is deliberately not offered: the levels are the
#: supported control on Gemini 3, and a token budget is the older interface.
ThinkingLevel = Literal["minimal", "low", "medium", "high"]

#: Every per-purpose output ceiling, checked against the model's own maximum in
#: `Settings._resolve_output_ceilings`. Listed once so a new purpose is added in
#: one place rather than being silently unguarded.
_OUTPUT_CEILING_SETTINGS: tuple[str, ...] = (
    "llm_max_output_tokens",
    "flow_stage1_max_output_tokens",
    "flow_document_screens_max_output_tokens",
    "flow_document_navigation_max_output_tokens",
    "transcript_extraction_max_output_tokens",
    "transcript_second_look_max_output_tokens",
    "transcript_synthesis_max_output_tokens",
    "transcript_navigation_max_output_tokens",
    "transcript_coverage_repair_max_output_tokens",
    "transcript_representation_max_output_tokens",
    "testgen_max_output_tokens",
    "testgen_repair_max_output_tokens",
)

#: Headroom the derived output-token envelope keeps above what the money ceiling
#: can buy outright. The envelope exists to catch a price list misconfigured to
#: zero, so it belongs just *above* the money ceiling's reach: far beyond it and
#: it is dead weight (3,000,000 against a 400 ceiling enforced nothing), below it
#: and it binds before the money ceiling, which inverts which guard is in force.
_BUDGET_ENVELOPE_HEADROOM: float = 1.05

#: Rupees of the money ceiling per admitted provider call, for the derived call
#: envelope. One call per unit of currency: this deployment's recorded average is
#: ~1.66 per call, so the money ceiling still binds first on real traffic while a
#: run of unusually cheap calls stays bounded.
_BUDGET_CURRENCY_PER_CALL: float = 1.0

#: What the envelopes fall back to when the output price is zero, because that is
#: the one configuration the derivation cannot express: nothing divided by a zero
#: price is finite, and a zero price is also precisely when cost cannot bind and
#: these envelopes are the only guard left. The historical literals, which bounded
#: this deployment for its first 317 calls.
_BUDGET_UNPRICED_MAX_OUTPUT_TOKENS: int = 1_400_000
_BUDGET_UNPRICED_MAX_CALLS: int = 400

#: Every per-purpose thinking level, checked against the model's supported set.
#: Same reason as above: an unguarded purpose is one that can be configured with
#: a level the model will silently ignore.
_THINKING_LEVEL_SETTINGS: tuple[str, ...] = (
    "flow_stage1_thinking_level",
    "flow_document_screens_thinking_level",
    "flow_document_navigation_thinking_level",
    "transcript_extraction_thinking_level",
    "transcript_second_look_thinking_level",
    "transcript_synthesis_thinking_level",
    "transcript_navigation_thinking_level",
    "transcript_coverage_repair_thinking_level",
    "transcript_representation_thinking_level",
    "testgen_thinking_level",
    "testgen_repair_thinking_level",
)


class ModelPrice(BaseModel):
    """One model's published rates, USD per million tokens (R-10)."""

    input: float = Field(ge=0)
    output: float = Field(ge=0, description="Including reasoning tokens.")
    #: Defaults to the text input rate for a model that takes no audio.
    audio_input: float | None = Field(default=None, ge=0)


class Settings(BaseSettings):
    """Typed application settings."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Application ---
    app_env: Literal["development", "staging", "production"] = "development"
    app_debug: bool = False
    app_log_level: str = "INFO"

    # --- Database ---
    # Default value is intentionally a plausible local Postgres URL so the app
    # can import and boot even when `.env` is missing. Any real DB operation
    # will fail loudly if the URL is wrong, which is the desired behavior.
    database_url: str = Field(
        default="postgresql+psycopg://postgres:postgres@localhost:5432/ai_testing_agent",
        description="SQLAlchemy database URL (psycopg v3 driver).",
    )

    # --- File storage ---
    storage_uploads_dir: str = "storage/uploads"

    @property
    def storage_uploads_path(self) -> Path:
        """Absolute path to the uploads directory, resolved against the project root."""
        p = Path(self.storage_uploads_dir)
        return p if p.is_absolute() else (PROJECT_ROOT / p)

    # --- LLM / AI ---
    # These configure the provider seam in `app.llm`. The app must import and
    # boot without a key, so `llm_api_key` is optional; a provider raises only
    # when it actually needs to call out.
    # `offline-fake` is a development-only stand-in that calls no model; see
    # `app.llm.offline`. `app.llm.factory` refuses it unless APP_ENV is
    # development, so naming it here cannot by itself enable it in production.
    llm_provider: Literal["anthropic", "gemini", "openrouter", "offline-fake"] = "anthropic"
    llm_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("LLM_API_KEY", "ANTHROPIC_API_KEY"),
        description="Anthropic API key. Set it in .env only — never commit it.",
    )
    # Exact model IDs, no date suffix.
    llm_model_flow: str = Field(
        default="claude-opus-5", description="Anthropic model for flow reconstruction (M3)."
    )
    llm_model_tests: str = Field(
        default="claude-opus-5", description="Anthropic model for test generation (M5)."
    )

    # Gemini (`LLM_PROVIDER=gemini`). A separate key rather than a second alias
    # of `llm_api_key`, so switching provider can never send one vendor's
    # credential to the other. Timeout, retries and max output tokens are
    # defined below and shared by every provider.
    #
    # These fields are configuration only: every Gemini behaviour built on them
    # (client construction, the Vertex/AI-Studio choice, the project guard)
    # lives in `app.llm.gemini`, which `app.transcription.gemini` reuses.
    gemini_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        description=(
            "Gemini API key — a Google AI Studio key for the default path, or a Google "
            "Cloud API key when GEMINI_USE_VERTEX is on. Set it in the environment or "
            ".env only — never commit it."
        ),
    )
    gemini_model_flow: str = Field(
        default="gemini-3.8-flash", description="Gemini model for flow reconstruction (M3)."
    )
    gemini_model_tests: str = Field(
        default="gemini-3.8-flash", description="Gemini model for test generation (M5)."
    )
    gemini_model_transcription: str = Field(
        default="gemini-3-flash-preview",
        description=(
            "Gemini model for audio transcription. Must accept audio input; the "
            "Gemini 3 Flash preview does."
        ),
    )

    # Vertex AI. Off by default, so the Google AI Studio path stays the default
    # until an operator opts in. `gemini_vertex_auth` then selects the
    # credential model *explicitly* — the provider never infers one from
    # whether a key happens to be set, and never falls back from one to the
    # other, because a silent fall-back is how a run believed to be on Vertex
    # went to AI Studio instead.
    gemini_use_vertex: bool = Field(
        default=False,
        description="Route Gemini through Vertex AI instead of the Google AI Studio endpoint.",
    )
    gemini_vertex_auth: Literal["adc", "api_key"] = Field(
        default="adc",
        description=(
            "How Vertex AI authenticates: 'adc' for Application Default Credentials "
            "(gcloud auth application-default login, or a service account on the "
            "host), or 'api_key' for a Google Cloud API key in GEMINI_API_KEY. Only "
            "read when GEMINI_USE_VERTEX is on, and never a fallback for the other."
        ),
    )
    gemini_vertex_express: bool = Field(
        default=False,
        description=(
            "Use Vertex AI Express Mode (`Client(vertexai=True, api_key=...)`) "
            "without pinning GEMINI_PROJECT or GEMINI_LOCATION. Requires "
            "GEMINI_USE_VERTEX=true and GEMINI_VERTEX_AUTH='api_key'."
        ),
    )
    gemini_project: str | None = Field(
        default=None,
        description="Google Cloud project ID. Required when GEMINI_USE_VERTEX is on.",
    )
    gemini_location: str = Field(
        default="global",
        min_length=1,
        description="Vertex AI location. Only read when GEMINI_USE_VERTEX is on.",
    )

    # OpenRouter (`LLM_PROVIDER=openrouter`), through its OpenAI-compatible API.
    # Its own key, for the same reason as Gemini's. The models have no default:
    # OpenRouter fronts many vendors, so the choice is left to the operator,
    # and the provider refuses to call out until one is set.
    openrouter_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("OPENROUTER_API_KEY"),
        description="OpenRouter API key. Set it in .env only — never commit it.",
    )
    openrouter_model_flow: str | None = Field(
        default=None,
        description="OpenRouter model ID (`vendor/model`) for flow reconstruction (M3).",
    )
    openrouter_model_tests: str | None = Field(
        default=None,
        description="OpenRouter model ID (`vendor/model`) for test generation (M5).",
    )
    llm_timeout_seconds: float = Field(
        default=600.0, gt=0, description="Per-request timeout passed to the provider SDK."
    )
    llm_max_retries: int = Field(
        default=0,
        ge=0,
        description=(
            "Retries handled by the provider SDK (connection errors, 408/409/429/5xx). "
            "Defaults to 0: a retry is an invisible second billable generation, and a "
            "retried 5xx that arrives after the model has produced output is charged. "
            "Raise it only for an unattended workload on a funded account."
        ),
    )
    llm_max_output_tokens: int = Field(
        default=16000,
        gt=0,
        description=(
            "Default max_tokens per request, used by any call that does not select a "
            "purpose-specific ceiling. Streaming is required for much larger values. "
            "On Gemini 3 this ceiling also covers thinking tokens, so a stage whose "
            "thinking is unbounded can exhaust it before emitting any JSON."
        ),
    )
    llm_max_output_tokens_supported: int | None = Field(
        default=None,
        gt=0,
        description=(
            "The largest max_output_tokens this deployment will send. A guard, "
            "not a target: every purpose-specific ceiling is checked against it "
            "when settings are constructed, so a ceiling the model would refuse "
            "fails at startup with the offending setting named, rather than on a "
            "call that has already been priced, reserved and sent. "
            "\n\n"
            "Unset it is DERIVED from the configured model via "
            "app.llm.capabilities - 65,536 for gemini-3-flash-preview, its "
            "documented output ceiling, and a conservative 16,000 for a model "
            "the table does not know. That replaces a single deployment-wide "
            "scalar, which was the wrong shape: a ceiling is a property of the "
            "model, so raising it for one stage used to raise the permitted "
            "maximum for every other model too. Set it explicitly only to "
            "constrain this deployment BELOW what the model allows."
        ),
    )
    llm_thinking_strict: bool = Field(
        default=True,
        description=(
            "Refuse a configured thinking_level the model does not support, "
            "instead of sending it and having it ignored. On by default because "
            "a silently dropped level is indistinguishable from a level that "
            "was honoured: an operator who sets `high` and gets the model's "
            "default has no way to tell. Turn it off only to run a "
            "configuration against a model whose capabilities are not yet in "
            "app.llm.capabilities."
        ),
    )

    # --- Provider pricing: what the project budget is actually denominated in ---
    # Verified published rates for the configured flow model (Gemini 3 Flash
    # Preview, Global Standard), in USD per 1,000,000 tokens. These are not
    # reporting-only: `app.llm.ledger` reserves and enforces a money ceiling
    # against them, because a token envelope cannot by itself guarantee a rupee
    # figure — 3,000,000 output tokens is ₹900, more than the whole budget.
    #
    # Three rates because Google charges three. Output is priced *including
    # reasoning*, so thinking tokens bill at the output rate; this project counts
    # them inside `output_tokens` for exactly that reason.
    llm_price_input_per_million_usd: float = Field(
        default=0.50,
        ge=0,
        description=(
            "USD per 1,000,000 text/image/video input tokens. Verified published "
            "rate for the configured model; change it only against the price list."
        ),
    )
    llm_price_audio_input_per_million_usd: float = Field(
        default=1.00,
        ge=0,
        description=(
            "USD per 1,000,000 audio input tokens — dearer than text, and applied "
            "to transcription calls."
        ),
    )
    llm_price_output_per_million_usd: float = Field(
        default=3.00,
        ge=0,
        description=(
            "USD per 1,000,000 output tokens, INCLUDING reasoning. Thinking tokens "
            "are billed at this rate, which is why they are counted as output."
        ),
    )
    llm_price_card_provider: Literal["anthropic", "gemini", "openrouter"] = Field(
        default="gemini",
        description=(
            "Which provider the LLM_PRICE_* rates above are for. The defaults are "
            "Gemini Flash rates. Outside development, an enforced budget with a "
            "different LLM_PROVIDER is refused at start-up, because the ceilings "
            "would be priced several times too low (review item R-10). Set the "
            "three rates for your provider's model, then set this to match."
        ),
    )
    llm_model_prices: dict[str, ModelPrice] = Field(
        default_factory=dict,
        description=(
            "Per-model rates (R-10), as JSON keyed by model id, e.g. "
            '{"claude-opus-5": {"input": 5, "output": 25}}. A call to a listed '
            "model is reserved and charged at its own rates; any other model at "
            "the LLM_PRICE_* card."
        ),
    )
    llm_usd_to_inr: float = Field(
        default=100.0,
        gt=0,
        description=(
            "USD→INR conversion used for the budget. A deliberately conservative "
            "engineering rate rather than a live lookup: no exchange-rate service "
            "is called, so a rate move cannot silently raise the real cost of the "
            "ceiling. The gap between this and the rate actually billed is what "
            "the reserve outside LLM_PROJECT_MAX_COST_INR covers."
        ),
    )
    llm_price_currency: str = Field(
        default="INR",
        min_length=1,
        description="Currency the budget and every reported cost are expressed in.",
    )
    llm_estimated_chars_per_token: float = Field(
        default=3.0,
        gt=0,
        description=(
            "Characters per token when estimating a prompt's input exposure before "
            "a call. Deliberately LOW — fewer characters per token means more "
            "estimated tokens and a larger reservation, erring toward refusing a "
            "call rather than admitting one that cannot be afforded. Admission "
            "only: real usage is reconciled from the provider's own counts."
        ),
    )
    llm_audio_estimated_input_tokens: int = Field(
        default=150_000,
        ge=0,
        description=(
            "Worst-case audio input tokens assumed for one transcription call, for "
            "admission only. A flat figure rather than a bitrate/duration model, "
            "because estimating audio tokens from bytes without decoding is "
            "guesswork and the real count is reconciled immediately afterwards. "
            "At the audio rate this reserves a few rupees per call."
        ),
    )

    # --- Project-wide LLM budget: ONE ceiling for the whole project ---
    # The second of two levels of protection, and the one a per-run ceiling
    # cannot provide. `flow_max_*_per_run` bounds a single reconstruction; these
    # bound the project's *cumulative* spend across every modality — transcript
    # reconstruction, audio transcription, test generation — and across every
    # process, because the counters live in `llm_budget_ledger` rather than in
    # memory. Without this, ten runs are ten independent budgets.
    #
    # Enforced at the provider seam (`app.llm.factory` wraps every provider, and
    # `app.transcription.gemini` reserves around its own direct call), so a new
    # caller inherits the guard instead of having to remember it.
    llm_project_budget_enabled: bool = Field(
        default=True,
        description=(
            "Enforce the cumulative project-wide LLM budget before every provider "
            "call. Turning it off makes total spend unbounded; it is reported as "
            "off in telemetry rather than looking guarded."
        ),
    )
    llm_project_max_cost_inr: float = Field(
        default=400.0,
        gt=0,
        description=(
            "THE budget: total estimated spend admitted for the WHOLE project, in "
            "LLM_PRICE_CURRENCY, across transcripts in every language, audio, flow "
            "reconstruction and test generation. Shared, never allocated per "
            "modality. Set to ₹400 of a ₹500 total, leaving ₹100 as an intentional "
            "reserve for the exchange-rate and billing differences this "
            "configuration cannot see. Worst-case cost is reserved before each "
            "call and reconciled against real usage afterwards."
        ),
    )
    # The call and token envelopes below are SECONDARY, and DERIVED. The money
    # ceiling binds first whenever pricing is configured, so these two exist for
    # the one case where it cannot: a price list misconfigured to zero, where
    # cost cannot bind and they are the only thing between one request and
    # unbounded usage.
    #
    # **They are derived because they were documented as derived and were not.**
    # Both carried literals sized against a 400 money ceiling while their own
    # descriptions claimed to sit "just above what the money ceiling can buy".
    # Raising the ceiling to 1,000 desynchronised them silently and inverted the
    # invariant: 1,000 buys 3,333,333 output tokens, the envelope still stopped
    # at 1,400,000, and the backstop became the binding guard. That is the same
    # defect `_resolve_output_ceilings` exists to remove for
    # `testgen_repair_max_output_tokens`, so it gets the same treatment - `None`
    # means derived, and the relationship lives in exactly one place.
    llm_project_max_calls: int | None = Field(
        default=None,
        gt=0,
        description=(
            "Secondary ceiling: total provider calls allowed for the WHOLE project. "
            "Counts repairs and retried calls. A backstop for a misconfigured price "
            "list; LLM_PROJECT_MAX_COST_INR is the real budget. UNSET (the default) "
            "derives it from the money ceiling at one call per unit of currency, so "
            "raising the ceiling resizes it too. Set it only to pin a number the "
            "derivation would not choose."
        ),
    )
    llm_project_max_output_tokens: int | None = Field(
        default=None,
        gt=0,
        description=(
            "Secondary ceiling: total output-token exposure for the WHOLE project, "
            "counting thinking tokens. UNSET (the default) derives it from the money "
            "ceiling and the configured output price, just above what the ceiling "
            "can buy outright, so the cost guard binds first in every priced "
            "scenario while this still catches a zero-price misconfiguration. A "
            "pinned value below what the ceiling buys makes THIS the guard in force "
            "- which is legitimate, and is reported as such rather than looking like "
            "the money ceiling is what bound."
        ),
    )
    llm_budget_scope: str = Field(
        default="project",
        min_length=1,
        max_length=64,
        description=(
            "Which `llm_budget_ledger` row carries the DEPLOYMENT-WIDE cumulative "
            "total. Despite the default value 'project', this row is not per "
            "project: it is the one row every call in this deployment draws "
            "against, and LLM_PROJECT_MAX_COST_INR is its ceiling. A separate "
            "value gives an isolated budget (a test database, a second "
            "environment). Per-project ledgers are separate rows keyed "
            "'<scope>:<project uuid>' - see LLM_PER_PROJECT_MAX_COST_INR."
        ),
    )

    # --- Three levels of LLM budget, named for what they actually bound ---
    #
    # A forensic audit of this deployment found the three being conflated: the
    # single `llm_budget_ledger` row named "project" is deployment-wide, so a new
    # project started with whatever the previous ones had left, and no level
    # bounded a *run*'s money at all - `flow_max_*_per_run` bounds calls and
    # tokens, which is not the same promise.
    #
    #   deployment  cumulative, every project, every modality, forever
    #               -> LLM_PROJECT_MAX_COST_INR (kept: that is what it already
    #                  did) or LLM_DEPLOYMENT_MAX_COST_INR for the clear name
    #   project     cumulative for one project id, its own ledger row
    #               -> LLM_PER_PROJECT_MAX_COST_INR
    #   run         one reconstruction or one generation, in memory
    #               -> LLM_MAX_COST_INR_PER_RUN
    #
    # All three are checked in the same atomic reservation, so a call is refused
    # by whichever binds first and nothing is claimed when one of them refuses.
    # --- THE MASTER SWITCH: is any of this *enforced*? -------------------------
    #
    # Accounting and enforcement were one flag, and they are different things.
    # Turning `LLM_PROJECT_BUDGET_ENABLED` off to unblock development also turned
    # off the ledger, the per-project rows, the cost estimates and the usage
    # history - so the only way to stop being refused was to stop being able to
    # answer "what has this cost?".
    #
    # So enforcement is now its own switch, and it is **off** for this
    # development phase, by deliberate decision: Google Cloud Console billing is
    # managed separately and the priority is working flow reconstruction and test
    # cases. With it off:
    #
    #   * no ceiling can refuse a call - not the deployment total, not a
    #     project's, not a run's, and not the plan preflight;
    #   * every reservation is still taken and reconciled, so `llm_budget_ledger`
    #     keeps accumulating real token counts and estimated cost, per deployment
    #     AND per project;
    #   * telemetry, `llm_calls`, the run summaries and the budget endpoints all
    #     keep working and keep telling the truth.
    #
    # **It wins over every other budget setting.** The values of
    # LLM_PROJECT_MAX_COST_INR, LLM_DEPLOYMENT_MAX_COST_INR,
    # LLM_PER_PROJECT_MAX_COST_INR, LLM_MAX_COST_INR_PER_RUN,
    # LLM_PROJECT_MAX_CALLS, LLM_PROJECT_MAX_OUTPUT_TOKENS,
    # LLM_PREFLIGHT_ENABLED and LLM_BUDGET_SAFETY_RESERVE_INR cannot re-enable a
    # hard limit while this is false - they are read, reported and ignored. That
    # is the point: a stale ceiling left in an `.env` must not be able to block a
    # run by surprise.
    #
    # **To restore budget protection:** set `LLM_BUDGET_ENFORCED=true`. Nothing
    # else has to change - the ceilings are still configured and still reported,
    # so protection comes back exactly as it was, at whatever values are set.
    llm_budget_enforced: bool = Field(
        default=False,
        description=(
            "Whether any LLM budget ceiling may REFUSE a call. False (the "
            "current development setting) means every ceiling is reported but "
            "none blocks: usage, cost estimates and per-project accounting all "
            "continue, and nothing is concealed. It overrides every other budget "
            "setting, so a stale ceiling cannot silently re-enable a hard limit. "
            "Set it true to restore protection."
        ),
    )

    llm_deployment_max_cost_inr: float | None = Field(
        default=None,
        gt=0,
        description=(
            "The deployment-wide cumulative ceiling, under its accurate name. "
            "Unset (the default) means LLM_PROJECT_MAX_COST_INR is used, so "
            "nothing changes for an existing deployment; set it to make the "
            "intent explicit in new configuration. The two must not be read as "
            "separate allowances - whichever is in force is ONE ceiling."
        ),
    )
    llm_per_project_budget_enabled: bool = Field(
        default=True,
        description=(
            "Keep a per-project `llm_budget_ledger` row alongside the "
            "deployment-wide one, so 'what did this project cost?' is answerable "
            "from the ledger rather than reconstructed from telemetry. Accounting "
            "only unless LLM_PER_PROJECT_MAX_COST_INR is also set."
        ),
    )
    llm_per_project_max_cost_inr: float | None = Field(
        default=None,
        gt=0,
        description=(
            "Optional ceiling on ONE project's cumulative estimated spend. Unset "
            "means a project is bounded only by the deployment ceiling, which is "
            "the existing behaviour. Set it to stop one project consuming what "
            "the others are counting on."
        ),
    )
    llm_per_project_max_calls: int | None = Field(
        default=None,
        gt=0,
        description=(
            "Optional secondary ceiling on one project's cumulative provider "
            "calls. Unset means no per-project call ceiling."
        ),
    )
    llm_max_cost_inr_per_run: float = Field(
        default=60.0,
        gt=0,
        description=(
            "Ceiling on ONE run's estimated spend, counting every call it makes - "
            "first attempts, repairs, retries and failed calls the provider still "
            "billed. In memory, so it resets per run by design; the cumulative "
            "ceilings above are what stop many cheap runs adding up. Sized from "
            "this deployment's recorded history: the most expensive run ever "
            "observed was a 23-call transcript at ~21, and a six-batch document "
            "reconstruction is ~25 expected and ~33 at every output ceiling, so "
            "60 clears real work while stopping a runaway (30 calls at the "
            "16,000-token ceiling would be ~156)."
        ),
    )
    llm_budget_safety_reserve_inr: float = Field(
        default=0.0,
        ge=0,
        description=(
            "Headroom held back from the deployment ceiling when reporting the "
            "SAFE remaining allowance. Estimated cost is this application's own "
            "arithmetic over recorded tokens, not the provider's invoice, and a "
            "forensic audit found calls that predate the ledger entirely - so the "
            "ledger is a lower bound on real spend. Default 0 keeps enforcement "
            "exactly as it is; raising it shrinks what the API reports as safely "
            "available without touching the enforced ceiling."
        ),
    )
    llm_preflight_enabled: bool = Field(
        default=True,
        description=(
            "Before the FIRST provider call of a run whose plan is known - a "
            "batched document reconstruction, a chunked transcript, a test "
            "generation - price the WHOLE plan at its ceilings and refuse the run "
            "if the remaining budget cannot cover it. This is what stops the "
            "failure this setting was added for: paying for batch 1 of 6 and then "
            "being refused at batch 2, leaving a half-reconstructed flow and no "
            "budget. Turning it off restores call-by-call admission only."
        ),
    )

    # --- Flow reconstruction (M3) ---
    # `flow_max_segments` mirrors `app.flow.prompt.DEFAULT_MAX_SEGMENTS`. The
    # constant is deliberately not imported: configuration must not depend on a
    # feature package. A test asserts the two never drift.
    flow_max_segments: int = Field(
        default=400,
        gt=0,
        description=(
            "Largest source-segment catalogue allowed in one reconstruction. "
            "Over the cap the prompt layer raises rather than truncating, because "
            "dropping segments would silently break the traceability contract."
        ),
    )
    flow_repair_attempts: int = Field(
        default=0,
        ge=0,
        description=(
            "Bounded re-prompts allowed after invalid LLM output; 0 disables repair. "
            "Defaults to 0 because a repair is a second full-price generation and, on "
            "the transcript path, historically the most expensive call in a run. Raise "
            "it once a run's cost is understood."
        ),
    )

    # --- Run budget: the hard ceiling on one reconstruction (M3) ---
    # Not advisory. `app.flow.budget` is consulted immediately *before* every
    # provider call and aborts the run rather than making the call, so neither
    # a long transcript nor a repair loop can turn one request into unbounded
    # spend. Provider-side billing alerts are a backstop, not a control: they
    # are evaluated after the money is gone.
    # The worst-case call plan for a transcript is derivable, not guessed:
    #
    #     2 * chunks + 1 synthesis + 1 navigation
    #       + transcript_max_representation_batches + 1 coverage repair
    #
    # The 2 is one extraction per chunk plus at most one second look each; a
    # second look only fires where a call skipped part of its chunk selectively,
    # so the expected count is well under the worst case. At the default chunk
    # size that gives:
    #
    # Chunk counts are measured from `chunk_segments`, not divided out by hand:
    # after the first chunk each one *owns* `CHUNK_MAX_SEGMENTS` minus
    # `CHUNK_OVERLAP_SEGMENTS`, so the count is higher than a naive division
    # suggests. The measured table is:
    #
    #     150 segments ->  10 chunks ->  29 calls
    #     399 segments ->  27 chunks ->  63 calls
    #     600 segments ->  40 chunks ->  89 calls
    #    1200 segments ->  80 chunks -> 169 calls
    #    2000 segments -> 134 chunks -> 277 calls
    #
    # The old default of 30 covered only the 150-segment case, which is why a
    # 600-segment transcript stopped part-way even though every stage below can
    # process it. 96 covers 600 segments (89) with enough headroom for a repair
    # round on the global stages, and the formula above is what an operator
    # should use to size it for longer inputs — not a round number chosen for
    # comfort. A test asserts the 600-segment case completes in one run, so this
    # number cannot drift away from the plan unnoticed.
    #
    # **What this number now bounds.** Not the plan. A run declares its plan
    # to `app.flow.budget` before its first call - the projection above is
    # exactly what the transcript path declares - and the ceiling admits that
    # plan whatever this is set to. A deployment that had this at 30 while a
    # fifteen-chunk transcript planned 39 made thirty successful calls and was
    # refused at its synthesis: the ceiling was reading planned units as if
    # they were retries of a failed request, which is the one thing it cannot
    # tell apart by counting. Retries are bounded where they are issued, by a
    # `range` per stage, and are unaffected by this.
    #
    # So this is the allowance for calls a run did *not* plan, added on top of
    # the plan, and - like every other ceiling - it refuses only where
    # `llm_budget_enforced` says ceilings may refuse. Sizing it from the
    # formula above is still the right thing to do: it is what keeps the
    # projection in the run summary honest, and it is the headroom a repair
    # round draws on. A run that does exhaust it stops resumably, with every
    # completed stage durable, rather than losing the work.
    flow_max_provider_calls_per_run: int = Field(
        default=96,
        gt=0,
        description=(
            "Transcript path: hardest limit on one reconstruction, counting first "
            "attempts, repairs, second looks, synthesis, navigation, representation "
            "batches and coverage repair alike. Sized from the worst-case plan "
            "2*chunks + 9; the default covers a 600-segment transcript. A longer "
            "input is not refused — it stops at the ceiling with every completed "
            "stage checkpointed, and resumes on the next request."
        ),
    )
    flow_max_output_tokens_per_run: int = Field(
        default=120_000,
        gt=0,
        description=(
            "Transcript path: cumulative output-token exposure allowed in one "
            "reconstruction, counting thinking tokens. Checked before each call "
            "against the *worst case* of the ceiling that call may use, so the run is "
            "stopped before the spend, not after it."
        ),
    )
    # The walkthrough/staged and single-pass paths get their own, deliberately
    # generous, pair. Their call count is one stage-1b call *per screen* by
    # design, so a 40-screen capture legitimately makes dozens of calls and the
    # transcript ceiling would reject work that already succeeds. These exist as
    # a runaway stop, not as a cost optimiser: that pipeline is working and in
    # scope for nothing here, so the defaults are set above its observed
    # worst case rather than tuned.
    flow_max_walkthrough_provider_calls_per_run: int = Field(
        default=500,
        gt=0,
        description=(
            "Walkthrough/staged and single-pass paths: hardest limit on provider "
            "calls in one reconstruction. One stage-1b call per screen means this "
            "scales with the capture, so the default is a runaway stop above the "
            "planned operating range rather than a tuned budget. Raised from 200 "
            "to 500 when bounded batching made long captures processable: a "
            "1,200-observation capture of 200 distinct screens plans about 228 "
            "calls (20 stage-1 batches, 200 stage-1b calls, 8 stage-2 batches), "
            "which the old ceiling refused. Reaching this limit never truncates "
            "evidence or skips a screen — completed batches are checkpointed and "
            "the run stops with a resumable status."
        ),
    )
    flow_max_walkthrough_output_tokens_per_run: int = Field(
        default=4_000_000,
        gt=0,
        description=(
            "Walkthrough/staged and single-pass paths: cumulative output-token "
            "exposure allowed in one reconstruction. A runaway stop, as above."
        ),
    )

    # --- Bounded batching for a long walkthrough (F2) ---
    # `flow_max_segments` is a *refusal* threshold for one whole reconstruction.
    # These are the working size of one call inside it, which is a different
    # question: stage 1 and stage 2 used to send the entire catalogue and so
    # failed outright above the cap, while the two smallest captures that ever
    # succeeded carried 5 and 14 segments. Both bounds are enforced together
    # because they bound different failures — characters bound what a call must
    # read, segments bound how much it must answer about — and a capture of many
    # tiny screens exhausts the second while leaving the first untouched.
    # Raising these does not raise `flow_max_segments`; nothing here lets a
    # single call exceed what it can answer.
    flow_batch_max_segments: int = Field(
        default=60,
        gt=0,
        description=(
            "Segments one stage-1 batch may be asked about. A screen is never "
            "split, so a screen larger than this becomes a batch of its own."
        ),
    )
    flow_batch_max_chars: int = Field(
        default=24_000,
        gt=0,
        description="Characters one stage-1 batch may carry.",
    )
    # The third dimension, and the one the other two cannot see. Segments and
    # characters bound the *question* a stage-1 call is asked; this bounds the
    # *answer* it has to write, which is what the output ceiling constrains.
    # `app.flow.completeness` requires an element for every recorded control,
    # so a content-dense application can record a few observations that demand
    # hundreds of elements: a 108-segment capture of 16 screens recorded 384
    # controls, asked one call for 384 fully-cited elements, and was refused
    # with 46 - a complete, un-truncated answer to an impossible request.
    # Mirrors `app.flow.batching.DEFAULT_BATCH_MAX_ELEMENTS`; a test asserts
    # the two never drift.
    flow_batch_max_elements: int = Field(
        default=60,
        gt=0,
        description=(
            "Elements one stage-1 batch may be asked to write, counted as one "
            "per recorded control. A screen is never split, so a screen with "
            "more controls than this becomes a batch of its own."
        ),
    )
    flow_group_batch_max_segments: int = Field(
        default=120,
        gt=0,
        description=(
            "Segments one stage-1b call may be asked about when a single screen "
            "is too large for one call. Interaction groups are never split, so a "
            "group larger than this still gets a call of its own."
        ),
    )
    flow_group_batch_max_chars: int = Field(
        default=32_000,
        gt=0,
        description="Characters one stage-1b call may carry for an oversized screen.",
    )
    flow_movement_batch_max_items: int = Field(
        default=25,
        gt=0,
        description=("Recorded transitions one stage-2 batch may be asked to describe."),
    )

    # --- Bounded batching for a long document ---
    # The document path's equivalent of `flow_batch_max_segments`, and separate
    # from it for the reason the two paths are separate at all: a capture's
    # batch is a whole number of *observed screens*, because a recording says
    # which screen each observation belongs to. A document says no such thing,
    # so its unit is a window of consecutive segments and the bound has to be
    # expressed in those terms.
    #
    # Like every other bound here, this is the size of one call and NOT a
    # refusal threshold. `flow_max_segments` remains the refusal threshold for a
    # whole reconstruction, and raising these does not raise it: a document
    # above the cap keeps the loud failure it has always had, for the same
    # budget reason the transcript path states — the call count grows with the
    # segment count, so chunking makes an oversized input possible rather than
    # safe.
    flow_document_batch_max_segments: int = Field(
        default=60,
        gt=0,
        description=(
            "Segments one document screen-extraction call may be asked about. "
            "A document at or below this size is still reconstructed in a single "
            "call, which is the behaviour before document batching existed."
        ),
    )
    flow_document_batch_max_chars: int = Field(
        default=24_000,
        gt=0,
        description="Characters one document screen-extraction call may carry.",
    )
    flow_document_batch_overlap: int = Field(
        default=2,
        ge=0,
        description=(
            "Segments repeated as leading context at the head of the next "
            "document batch. Context only: an overlapped segment stays owned by "
            "exactly one batch, so nothing is counted or answered about twice. "
            "0 disables overlap."
        ),
    )

    # --- Whole-run input limits for the chunked paths ---
    # These replace `flow_max_segments` as the *acceptance* threshold for the
    # transcript and document paths. The distinction they exist to make:
    #
    #   flow_max_segments        - the largest catalogue ONE CALL may carry.
    #                              Still enforced by `app.flow.prompt`, and the
    #                              acceptance threshold for the unchunked paths.
    #   flow_max_total_segments  - the largest input ONE RUN may accept.
    #   flow_max_planned_chunks  - the most units ONE RUN may plan.
    #
    # Before these existed, a chunked path refused anything above
    # `flow_max_segments` — a per-call bound used as a whole-run one. A 600- or
    # 1,200-segment transcript was rejected outright although every stage that
    # would process it is bounded, checkpointed and reconciled. That refusal was
    # justified by cost rather than by any technical property, which is not a
    # correctness argument and is deliberately not the reason here.
    #
    # What these bound is technical. Segments, the chunk plan and the merged
    # evidence are all held in memory for the length of a run, and a run is one
    # synchronous request: the binding constraints are that request's wall clock
    # and the process's memory, not correctness, which is why they are
    # configurable rather than fixed. 2,000 segments is roughly 112 chunks at
    # `app.flow.transcript.CHUNK_MAX_SEGMENTS`, and the chunk ceiling admits
    # that while still catching a pathological bound — a chunk size
    # misconfigured to 1 would otherwise plan thousands of units.
    #
    # Note what these do NOT do: they do not raise
    # `flow_max_provider_calls_per_run`. A long transcript can still exhaust
    # that ceiling part-way, and since extraction is now checkpointed that is a
    # resumable stop rather than lost work — successive requests make progress.
    # Completing a very long transcript in a single run means raising that
    # ceiling deliberately, which is an operator decision and not this setting's
    # business.
    flow_max_total_segments: int = Field(
        default=2_000,
        gt=0,
        description=(
            "Largest source-segment count one chunked reconstruction will accept. "
            "Checked before any provider call and never satisfied by truncating, "
            "because dropping segments would break traceability silently. This is "
            "a whole-run limit and is deliberately not the size of one call."
        ),
    )
    flow_max_planned_chunks: int = Field(
        default=150,
        gt=0,
        description=(
            "Most chunks or batches one reconstruction may plan. A guard against a "
            "misconfigured chunk size turning a large input into thousands of "
            "units; checked after planning and before any provider call."
        ),
    )
    # The test-generation counterpart of `flow_resume_enabled`, and added for
    # the failure that proved the stage needed one: a ParcelPilot repair call
    # lost its connection after the first call had returned a complete,
    # parseable 110-case suite, and the run rolled back with 33,942 generated
    # output tokens inside it. The draft and the gate's findings are now kept
    # on their own transaction, so the next request repairs them instead of
    # regenerating the suite to rediscover the same defects.
    #
    # On by default, because the alternative is paying twice for work that was
    # already correct. Off restores the previous behaviour exactly: every
    # request makes its own first call. See `app.testgen.drafts` for the
    # conditions a draft must satisfy before it is reused at all.
    # --- Source-segment coverage policy (one place, not three) ---------------
    # Thresholds scattered through a prompt, a validator and a frontend drift
    # apart, and then nobody can say what the product promises. These are the
    # numbers `app.testgen.coverage.CoveragePolicy` is built from.
    #
    # The denominator is **behaviour-bearing** segments - the roles
    # `app.flow.source_coverage` classifies as requirement, rule or workflow -
    # never the raw catalogue. A real 110-case suite scored 74.2% against the
    # raw count and 86.9% against this one, and the difference was six running
    # headers and a note about how to read the document: segments a test must
    # not cite, because citing a page footer as evidence is fabrication.
    testgen_min_segment_coverage: float = Field(
        default=0.90,
        ge=0.0,
        le=1.0,
        description=(
            "Share of behaviour-bearing source segments a generated suite "
            "should cite. Below it, a bounded gap-filling pass asks for the "
            "named misses. Unreached targets are reported, never hidden."
        ),
    )
    testgen_min_rule_coverage: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description=(
            "Share of segments classified as a business rule that must be "
            "cited. 1.0 because a documented rule is the clearest kind of "
            "testable requirement there is."
        ),
    )
    testgen_min_screen_coverage: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Share of in-scope screens that must carry at least one case.",
    )
    testgen_max_gap_fill_passes: int = Field(
        default=1,
        ge=0,
        description=(
            "Bounded passes that may be spent asking for uncovered segments "
            "after the suite has otherwise passed every gate. 0 turns gap "
            "filling off and leaves the audit reporting only; each pass is one "
            "provider call that adds cases rather than regenerating the suite."
        ),
    )
    testgen_resume_enabled: bool = Field(
        default=True,
        description=(
            "Reuse a saved, refused test-suite draft from an earlier request "
            "for the same project when its flow version, prompt version, "
            "segment catalogue and provider schema all still match and no "
            "suite has been persisted. Off means every request regenerates."
        ),
    )
    flow_resume_enabled: bool = Field(
        default=True,
        description=(
            "Reuse durable per-batch checkpoints from an earlier run of the same "
            "project when their inputs and planner version still match. Off means "
            "every run starts from nothing, which is the behaviour before "
            "checkpointing existed."
        ),
    )
    # Stage 1 of the staged path is the one call whose answer grows with the
    # whole capture: every observed screen, with an element for every recorded
    # control. On Gemini 3 thinking is charged as output and counted inside the
    # ceiling, and a 40-segment walkthrough was truncated spending 10,292 of
    # `llm_max_output_tokens` (16,000) on thinking — leaving 5,689 for four
    # screens and twenty-eight controls. The stage before it on record had
    # already used 97.8% of the same ceiling. This gives that one stage room to
    # finish; no thinking level is set with it, deliberately, so the model's
    # reasoning on the working walkthrough path is unchanged.
    flow_stage1_thinking_level: ThinkingLevel | None = Field(
        default="high",
        description=(
            "Thinking level for staged stage 1 and its repair. `high` because "
            "this is the most substantive single call the walkthrough path "
            "makes - it reads a whole capture's observations and writes every "
            "screen with its controls - and because the level was previously "
            "UNSET, which is not the same as off: unset means the model's own "
            "default, which on Gemini 3 is unbounded and was measured consuming "
            "70-97% of the output ceiling in this project's own audit log. "
            "Stating it makes the cost a decision rather than a side effect. "
            "\n\n"
            "Thinking tokens bill as output and count INSIDE "
            "FLOW_STAGE1_MAX_OUTPUT_TOKENS, so this and that ceiling are chosen "
            "together. Set it to null to restore the previous behaviour of "
            "sending no thinking configuration at all."
        ),
    )
    # Re-asks allowed for the capture path's stage 1, independent of
    # FLOW_REPAIR_ATTEMPTS. `None` means "use the global", which is this
    # deployment's 0, so nothing about any existing run changes by adding this.
    #
    # It exists because the global is one number for two unlike failures. On
    # the transcript path a repair re-asks for a whole evidence batch and is
    # the most expensive call in a run, which is why the global is 0. Stage 1
    # of a capture fails differently: the rejection names the screens that are
    # short and by how many, the prompt already carries each missing control
    # with the segments that evidence it, and the repair hands the model its
    # own rejected answer back. That is the recoverable case, and at 0 it is
    # fatal - the run that prompted this had one call, one refusal and no
    # second chance, with the call already paid for.
    #
    # Bounded by the same `range` in `FlowReconstructionService._run_stage` as
    # every other repair count, so 1 means exactly two calls for that stage and
    # no loop is possible. Left unset by default: the deterministic fix for an
    # over-large ask is to divide it (FLOW_BATCH_MAX_ELEMENTS), and a repair is
    # a second full-price generation that should be chosen deliberately.
    flow_capture_repair_attempts: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Re-asks allowed for walkthrough stage 1 and its repair, "
            "independent of FLOW_REPAIR_ATTEMPTS. Unset means use the global "
            "value. 1 is the bounded recovery for a draft that is short of a "
            "screen's recorded controls; it costs a second generation of that "
            "batch."
        ),
    )
    flow_stage1_max_output_tokens: int = Field(
        default=32_000,
        gt=0,
        description=(
            "Output ceiling for staged stage 1 and its repair, counting thinking "
            "tokens. Sized from observed runs: the worst recorded thinking spend "
            "for this stage (11,382) plus a strict lower bound on the generated "
            "half (5,689) is 17,071, so 16,000 cannot hold even that. Billing is "
            "on actual tokens, so a run that already fits costs exactly what it "
            "costs today. Every other purpose is unaffected."
        ),
    )

    # --- Document path: per-purpose output ceilings ---
    # The document path had no per-purpose entry at all, so both of its stages
    # ran on the global `llm_max_output_tokens`. That is the setting the
    # reservation prices at, which is why one refused batch quoted a worst case
    # of 5.216 against 3.80 remaining. The defaults below are the values those
    # stages already ran with, so nothing about a request changes until an
    # operator lowers one - what changes is that lowering one is now possible
    # without lowering it for every other purpose too.
    flow_document_repair_attempts: int = Field(
        default=1,
        ge=0,
        description=(
            "Re-asks allowed per document stage, independent of "
            "FLOW_REPAIR_ATTEMPTS. One, because this stage fails in a way a "
            "re-ask fixes: the contract requires at least one element and one "
            "action across the draft, the rejection names exactly which was "
            "missing, and the repair prompt hands the model its own rejected "
            "answer and tells it to add what it left out. At the global 0 that "
            "recoverable failure was fatal - a real 31-segment run returned 3 "
            "screens with elements and no actions, and ended there with the "
            "call already paid for and nothing persisted. "
            "Bounded by the same `range` as every other repair, so one means "
            "exactly two calls for that stage and no loop is possible. Set 0 to "
            "restore the previous fail-fast behaviour."
        ),
    )
    flow_document_screens_max_output_tokens: int = Field(
        default=16_000,
        gt=0,
        description=(
            "Output ceiling for one document screen batch and its repair, "
            "counting thinking tokens. The recorded 60-segment batch used 10,980 "
            "(7,340 of it thinking), so 16,000 is roughly 1.5x the observed need. "
            "Lower it to cap the reservation - and therefore the worst-case cost - "
            "per batch, at the risk of truncating a dense batch."
        ),
    )
    flow_document_screens_thinking_level: ThinkingLevel | None = Field(
        default=None,
        description=(
            "Thinking control for the document screen stage. Unset means the "
            "model's own default, which is what the one recorded successful batch "
            "ran with. Thinking was 67% of that batch's output and bills as "
            "output, so setting 'low' is the single biggest cost lever here - and "
            "equally the one most likely to change reconstruction quality, which "
            "is why it is not lowered by default."
        ),
    )
    flow_document_navigation_max_output_tokens: int = Field(
        default=16_000,
        gt=0,
        description=(
            "Output ceiling for the single document navigation call and its "
            "repair. This stage answers about edges between screens the batches "
            "already declared, so its output grows with the merged screen count - "
            "the one stage of the document path with no sub-batching of its own."
        ),
    )
    flow_document_navigation_thinking_level: ThinkingLevel | None = Field(
        default=None,
        description=(
            "Thinking control for the document navigation stage. Unset means the "
            "model's own default, which is the existing behaviour."
        ),
    )

    # --- Transcript path: per-purpose output ceilings (M3) ---
    # One global ceiling is what truncated a real run: the same 16,000 served a
    # 36-segment extraction and a 3-segment second look, while Gemini 3 thinking
    # consumed 70-97% of it. Each stage now carries its own, sized from the
    # observed output of a real 150-segment run and configurable independently.
    transcript_extraction_max_output_tokens: int = Field(
        default=10_000,
        gt=0,
        description="Output ceiling for one chunk's evidence extraction call.",
    )
    transcript_second_look_max_output_tokens: int = Field(
        default=4_000,
        gt=0,
        description=(
            "Output ceiling for re-reading the few segments a chunk's first pass "
            "passed over. Much smaller because the catalogue is much smaller."
        ),
    )
    transcript_synthesis_max_output_tokens: int = Field(
        default=14_000,
        gt=0,
        description=(
            "Output ceiling for building the screens, elements, actions and rules "
            "from the merged findings. Navigation is a separate stage below."
        ),
    )
    transcript_navigation_max_output_tokens: int = Field(
        default=4_000,
        gt=0,
        description=(
            "Output ceiling for the navigation stage, which emits only edges "
            "between already-declared screens — a fraction of a whole flow."
        ),
    )
    transcript_coverage_repair_max_output_tokens: int = Field(
        default=10_000,
        gt=0,
        description="Output ceiling for the additive coverage repair.",
    )

    # --- Transcript path: per-purpose thinking level (Gemini 3) ---
    # Per purpose on purpose. Thinking is charged as output and counted inside
    # the ceiling above, so an unbounded default is both the truncation risk and
    # the bulk of the bill. These are Gemini-only: the value is passed to the
    # provider, and a provider with no such control ignores it.
    transcript_extraction_thinking_level: ThinkingLevel = Field(
        default="low",
        description=(
            "Thinking level for evidence extraction. Extraction is a reading task, "
            "not a reasoning one, so 'low' is the intended setting."
        ),
    )
    transcript_second_look_thinking_level: ThinkingLevel = Field(
        default="low", description="Thinking level for the second-look re-read."
    )
    transcript_synthesis_thinking_level: ThinkingLevel = Field(
        default="low",
        description=(
            "Thinking level for flow synthesis. The most reasoning-heavy transcript "
            "stage, so this is the first value to raise if the flow's structure "
            "suffers; it is kept at 'low' by default for cost."
        ),
    )
    transcript_navigation_thinking_level: ThinkingLevel = Field(
        default="low",
        description=(
            "Thinking level for the navigation stage. Its IDs are a closed "
            "catalogue it picks from rather than a namespace it must invent, so "
            "there is little for reasoning to add."
        ),
    )
    transcript_coverage_repair_thinking_level: ThinkingLevel = Field(
        default="low", description="Thinking level for the coverage repair."
    )
    # The evidence-batched representation stage. Synthesis reconstructs the
    # flow's shape from all the findings at once; this stage then represents the
    # requirements that shape did not carry, a bounded batch at a time. One call
    # asked to represent 172 requirement-bearing findings answered with 36 rules
    # and no actions, stopping well short of its ceiling — it condensed. Calls
    # here are proportional to the evidence that is actually missing, so a clean
    # synthesis costs none of them.
    transcript_representation_max_output_tokens: int = Field(
        default=6000,
        gt=0,
        description=(
            "Output ceiling for one batch of the representation stage. Sized for "
            "`app.flow.transcript.EVIDENCE_BATCH_MAX_ITEMS` findings' worth of claims."
        ),
    )
    transcript_representation_thinking_level: ThinkingLevel = Field(
        default="low", description="Thinking level for one representation batch."
    )
    transcript_evidence_batch_max_items: int = Field(
        default=20,
        gt=0,
        description=(
            "Findings handed to one representation call; mirrors "
            "`app.flow.transcript.EVIDENCE_BATCH_MAX_ITEMS`. Lower means more calls and "
            "more attention per finding."
        ),
    )
    transcript_max_representation_batches: int = Field(
        default=6,
        ge=0,
        description=(
            "Hardest limit on representation calls in one run; 0 disables the stage. A "
            "runaway stop, not the expected count — the stage already stops when the "
            "audit is satisfied, and only unrepresented findings are batched."
        ),
    )
    # Pacing, not a retry. A long conversation is many extraction calls, and
    # issuing them back-to-back is what turns a per-minute provider quota into a
    # 429 RESOURCE_EXHAUSTED — the one failure a bounded prompt cannot prevent,
    # because each individual request is already small. Spacing the calls keeps
    # the same work inside a rate the provider will serve. Transcript purposes
    # only: the walkthrough path is not paced and is unaffected.
    transcript_max_input_tokens_per_minute: int = Field(
        default=40_000,
        ge=0,
        description=(
            "Ceiling on estimated input tokens sent by transcript calls in any rolling "
            "60 seconds; 0 disables token pacing. Requests-per-minute pacing cannot see "
            "this dimension: a 429 arrived on a call whose preceding minute held ONE "
            "request, two seconds after a 26,131-token one returned. "
            "**This is not a provider quota and must not be read as one** — Google's "
            "quota for this model is unknown here, and the 429 response's own message, "
            "which names the exceeded quota, is deliberately not logged. The default is "
            "a self-imposed margin below our own measured peak of 45,394 input tokens "
            "in a 60-second window on a real 150-segment run. Set it from the actual "
            "quota once that is known."
        ),
    )
    transcript_min_call_interval_seconds: float = Field(
        default=6.0,
        ge=0.0,
        description=(
            "Minimum wall-clock gap between two transcript provider calls; 0 disables "
            "pacing. Only the remainder is waited, so a call that already took longer "
            "than the gap waits not at all — which is the usual case, and why this "
            "costs almost nothing in practice. A safety margin, not a claim about any "
            "particular provider quota: raise it if 429s persist."
        ),
    )
    # Two-call reconstruction: screens/elements/actions/rules first, then
    # navigation against a schema built from the IDs the first call actually
    # declared. Off by default, so the single-pass path stays the default for
    # every provider; the two strategies are otherwise interchangeable and
    # produce the same `Flow` through the same validators.
    # On by default. A single-call reconstruction asks one unrestricted response
    # to declare the screens and their actions *and* to cite those actions in
    # `navigation`, with nothing but prose holding the two halves together. A
    # live run on pasted text returned three edges citing actions their
    # from-screen never declared — `product-details -> add-to-cart-action`,
    # `cart -> checkout-action`, `checkout -> pay-action`. `Flow._check_references`
    # rejected the whole flow, which is right, and at `flow_repair_attempts = 0`
    # nothing re-asked, so the run was lost. The single-call schema cannot fix
    # this in principle: the IDs navigation must choose from do not exist until
    # the same response invents them.
    #
    # Staged splits the two, so stage 2 picks every `screen_id` and `action_id`
    # from an enumeration of what stage 1 actually declared - see
    # `app.flow.staged.build_navigation_model`, which narrows the action set per
    # source screen. The cost is the second call: two per prose reconstruction
    # rather than one, bounded by `flow_max_provider_calls_per_run` as before.
    # Set it to false to get the old single-call behaviour back; that path is
    # unchanged and still fully tested.
    flow_staged_generation: bool = Field(
        default=True,
        description=(
            "Reconstruct a flow in two provider calls (screens then navigation) "
            "instead of one, so navigation can only cite declared IDs. Doubles "
            "the calls per reconstruction. Disable for the older single-call "
            "path, which cannot constrain navigation references."
        ),
    )
    # Mixed-input reconstruction, opt-in. A project holding a conversation *and*
    # a specification or a capture gets the plain reconstruction today, so its
    # transcript half never reaches evidence extraction. Enabling this composes
    # the two existing pipelines: the shared reconstruction over every segment,
    # then extraction over the transcript-origin segments only, then the
    # existing additive representation stage.
    #
    # Off by default, and deliberately so: it adds extraction and representation
    # calls to a run that makes one today, and no existing project should start
    # spending them because a release shipped. A mixed run is held to the
    # *transcript* ceilings whatever else it contains — see
    # `app.flow.budget.RunBudget.from_settings`.
    flow_mixed_transcript_enabled: bool = Field(
        default=False,
        description=(
            "Run transcript evidence extraction over the transcript-origin "
            "segments of a project that also holds other source types. Adds "
            "provider calls; bounded by the transcript run budget."
        ),
    )
    # Diagnostics, off by default. A rejected artifact is rolled back with the
    # rest of a failed run and its raw output is deliberately kept out of
    # `error_details`, so nothing normally survives to explain the failure.
    # Set this to keep a local copy. Captures may contain source-derived text,
    # which is why they are files an operator opts into and never database rows.
    flow_debug_capture_dir: str | None = Field(
        default=None,
        description=(
            "Directory for rejected-output captures when a flow reconstruction "
            "fails validation. Unset disables capture entirely."
        ),
    )
    # Per-call cost telemetry, written outside the transaction so it survives a
    # rolled-back run — the case where `llm_calls` rows disappear and the most
    # expensive calls therefore left no record. Carries no prompt and no
    # credential; see `app.flow.telemetry`. On by default, because a budget that
    # cannot be measured cannot be managed.
    flow_telemetry_dir: str | None = Field(
        default="flow-telemetry",
        description=(
            "Directory for per-run JSONL provider-call telemetry (calls, tokens, "
            "thinking tokens, endpoint, limits). Unset disables it."
        ),
    )

    @property
    def flow_debug_capture_path(self) -> Path | None:
        """Absolute capture directory, resolved against the project root."""
        if not self.flow_debug_capture_dir:
            return None
        path = Path(self.flow_debug_capture_dir)
        return path if path.is_absolute() else (PROJECT_ROOT / path)

    # --- Test generation (M5) ---
    # Its own ceilings, not the flow path's: a test-generation run is a fixed
    # two calls at most (one generation, one repair), so reusing either flow
    # pair would mean a 200-call runaway stop guarding a 2-call workflow. The
    # repair count itself is deliberately NOT configurable — see
    # `app.testgen.service.MAX_REPAIR_ATTEMPTS`.
    #
    # `testgen_max_segments` mirrors `app.testgen.prompt.DEFAULT_MAX_SEGMENTS`.
    # The constant is deliberately not imported: configuration must not depend
    # on a feature package. A test asserts the two never drift.
    testgen_max_segments: int = Field(
        default=400,
        gt=0,
        description=(
            "Largest source-segment catalogue allowed in one test generation. Over "
            "the cap the prompt layer raises rather than truncating, because dropping "
            "segments would silently break the traceability contract."
        ),
    )
    # Two, which is the initial generation plus **one** repair, and is the whole
    # budget of a single request. `app.testgen.service.MAX_REPAIR_ATTEMPTS` is 1
    # and the loop is a `range`, so this cannot become a retry loop however the
    # setting is raised — raising it further buys nothing.
    #
    # It was 1 while repair was disabled for quality failures. Four live runs
    # then cost a full generation each and returned a short list of named,
    # correctable cases that nothing was allowed to act on, so every failure
    # needed a human and another paid call. Size failures are still excluded
    # from repair at any setting; see `app.core.errors.TestSuiteSizeError`.
    testgen_max_provider_calls_per_run: int = Field(
        default=2,
        gt=0,
        description=(
            "Provider calls allowed in one test generation: the initial call plus "
            "at most one repair. Set it to 1 to disable repair and make generation "
            "single-call. Size failures are excluded from repair at any setting."
        ),
    )
    # Two calls at the 16,000 per-call ceiling below. Sized to the call count
    # rather than raised hopefully: a repair returns the whole corrected suite,
    # so it needs the same ceiling the first call had. This is an *exposure*
    # bound, not a target — the observed cost of a generation is ~6,300
    # output tokens, and the project ledger still binds above it.
    testgen_max_output_tokens_per_run: int = Field(
        default=32_000,
        gt=0,
        description=(
            "Cumulative output-token exposure allowed in one test generation, "
            "counting thinking tokens. Two calls at the per-call ceiling below, "
            "matching `testgen_max_provider_calls_per_run`."
        ),
    )
    # 16,000, recalculated from the screen-coverage requirement rather than
    # raised hopefully. Measured offline: one compact QA case costs ~112 output
    # tokens and one developer case ~104.
    #
    #   required  (11 screens x 5 QA + 1 dev)  =  56 cases  ~=  6,300 tokens
    #   expected  (11 x 5-6 QA + a few dev)    =  ~60 cases ~=  7,000 tokens
    #   worst legal (11 x 8 QA + 12 dev)       = 100 cases  ~= 11,100 tokens
    #
    # 11,100 is 93% of a 12,000 ceiling, which leaves nothing for thinking or
    # for cases longer than the sample; at 16,000 it is 69%. The previous 12,000
    # was sized for a 36-case suite and cannot also be right for one that must
    # carry at least 56.
    #
    # This is still a backstop, not the control: the artifact is bounded by the
    # per-screen caps above. If it is ever reached, lower
    # `testgen_max_qa_cases_per_screen`, which costs coverage headroom rather
    # than coverage.
    testgen_max_output_tokens: int = Field(
        default=16_000,
        gt=0,
        description=(
            "Output ceiling for the initial generation call. On Gemini 3 this "
            "ceiling also covers thinking tokens. Sized so the largest suite the "
            "per-screen caps permit fits with headroom; reaching it means those "
            "caps are too high, not that this is too low."
        ),
    )
    # **Derived, not restated.** This used to carry its own literal 16,000 with
    # a description saying it was "equal to the initial ceiling" — two
    # independent numbers documented as being one. Raising
    # TESTGEN_MAX_OUTPUT_TOKENS to 40,000 therefore left this at 16,000, and a
    # live run on 2026-10-23 06:08 UTC paid for it: the generation went out at
    # 40,000 and the repair at 16,000, truncating at 15,983 output tokens with
    # MAX_TOKENS. A repair returns the *whole* corrected suite, so a ceiling
    # that cannot hold what the first call was allowed to produce cannot
    # succeed — and truncation is not repairable, so that call was unrecoverable
    # the moment it was sent.
    #
    # `None` now means "follow the generation ceiling", which is what the old
    # description promised. An explicit value still wins, so an operator who
    # deliberately wants a different repair ceiling sets one and nothing here
    # overrides it. Resolved in `_resolve_output_ceilings` below, which also
    # means the resolution happens once at construction rather than at each
    # call site.
    testgen_repair_max_output_tokens: int | None = Field(
        default=None,
        gt=0,
        description=(
            "Output ceiling for the repair call, when one is enabled and "
            "affordable. Unset it FOLLOWS TESTGEN_MAX_OUTPUT_TOKENS, because a "
            "repair returns the whole corrected suite rather than a patch and so "
            "needs at least what the first call was allowed to produce. Set it "
            "only to deviate from that deliberately; a value below the "
            "generation ceiling makes a repair that truncates, which no further "
            "re-ask can fix."
        ),
    )

    # --- Test generation: screen coverage, suite size and case shape (M5) ---
    # **QA coverage is per screen.** The approved flow is the specification, so
    # every screen in it is owed tests; a suite that covers three screens well
    # and leaves eight untested has not tested the flow. The absolute 24/12/36
    # caps this replaces could not express that — 24 QA cases satisfy them
    # whether they cover eleven screens or one.
    #
    # The suite minimum is therefore derived from the flow rather than
    # configured: 11 screens x 5 = at least 55 QA cases. Enforced
    # deterministically by `app.testgen.service._check_screen_coverage`, which
    # reports the shortfall screen by screen. Nothing is truncated or padded.
    testgen_min_qa_cases_per_screen: int = Field(
        default=5,
        gt=0,
        description=(
            "Fewest QA cases every screen in the approved flow must have. The "
            "suite minimum is this times the screen count, so it scales with the "
            "flow instead of needing a new number per project. A case counts for "
            "a screen only when its `screen_id` names that screen."
        ),
    )
    testgen_max_qa_cases_per_screen: int = Field(
        default=8,
        gt=0,
        description=(
            "Most QA cases one screen may have. Headroom above the minimum, so a "
            "screen with more meaningful behaviour can carry more without the "
            "suite becoming unbounded."
        ),
    )
    testgen_min_developer_cases: int = Field(
        default=1,
        gt=0,
        description=(
            "Fewest developer/unit cases in one suite. Not per-screen: a unit "
            "case targets a function, and functions do not map onto screens one "
            "for one. Raise it as developer coverage expands."
        ),
    )
    testgen_max_developer_cases: int = Field(
        default=12,
        gt=0,
        description="Most developer/unit cases in one generated suite.",
    )
    testgen_max_total_cases: int = Field(
        default=100,
        gt=0,
        description=(
            "Absolute backstop across both kinds, independent of the screen "
            "count: 11 screens at the 8-per-screen maximum plus 12 developer "
            "cases. A flow large enough to need more is a configuration "
            "decision, and the service refuses such a run *before* calling the "
            "provider rather than discovering it at the output ceiling."
        ),
    )
    testgen_estimated_output_tokens_per_case: int = Field(
        default=200,
        gt=0,
        description=(
            "How many output tokens one generated case is assumed to need, used "
            "to check that the case count a request demands can physically fit in "
            "the response ceiling BEFORE the call is paid for. Measured from this "
            "deployment's 32 recorded generations, which spent 150-350 output "
            "tokens per case including thinking, clustered near 200. "
            "\n\n"
            "Calibration matters in both directions and the middle of the "
            "observed range is the honest choice: at 350 the check would refuse "
            "an 11-screen flow this project has generated successfully, and at "
            "150 it would admit a 19-screen flow whose 96 required cases cannot "
            "be written in 16,000 tokens at any rate ever observed. At 200 with "
            "the default ceiling the effective maximum is 15 screens, below the "
            "19 the case-count backstop allows - a deliberate narrowing, because "
            "the alternative to refusing those four screens' worth is paying for "
            "a truncation that no repair can fix. Raise TESTGEN_MAX_OUTPUT_TOKENS "
            "to widen it, or generate a named screen subset."
        ),
    )
    testgen_include_test_relevant_segments: bool = Field(
        default=False,
        description=(
            "Supplement a test generation's catalogue with the source segments "
            "that are relevant to TESTING but which the approved flow does not "
            "cite - the document's own QA and developer coverage targets, its "
            "quality requirements, its in/out-of-scope boundaries and its "
            "statements that a behaviour has no requirement. Classified by "
            "app.flow.source_coverage, which reads generic document structure "
            "and knows nothing about any product. "
            "\n\n"
            "Why it is a choice and not the default. The catalogue has always "
            "been the approved flow's own citations, because material no flow "
            "version used is not evidence for anything the flow says - and "
            "sending a whole project's segments once spent a third of an input "
            "budget on 142 segments the flow never used. This admits a NAMED, "
            "classified subset instead, and admits nothing else: headers, "
            "metadata, document-interpretation notes and acceptance criteria "
            "stay out. "
            "\n\n"
            "What it cannot do. Directive segments are rendered under their own "
            "heading, are never evidence of application behaviour, and widen "
            "neither the screen set nor the approved flow - so a case for a "
            "screen the flow does not declare, or for behaviour it does not "
            "describe, is refused exactly as before. They do enter the citable "
            "catalogue, so a case written because the document asked for it can "
            "say so, and canonical-ID and catalogue-membership checks apply to "
            "them identically. "
            "\n\n"
            "It makes the prompt longer, so it changes what a generation costs: "
            "re-read GET .../tests/preflight after turning it on, and treat any "
            "earlier estimate as stale. False keeps the previous behaviour "
            "exactly, down to a byte-identical prompt."
        ),
    )
    testgen_source_ref_enum_max: int = Field(
        default=120,
        ge=0,
        description=(
            "Largest source catalogue that is sent to the provider as a JSON "
            "Schema `enum` of permitted segment IDs. At or below it, an ID "
            "outside the catalogue is UNEMITTABLE rather than merely rejected "
            "afterwards - which is what a live run needed: a QA case cited the "
            "literal string 'segment_id' and both provider calls were paid for "
            "before traceability refused it. "
            "\n\n"
            "Bounded because a schema is also a request the provider must "
            "accept, and this deployment has evidence that large constraint "
            "values are refused outright: `minItems: 15` drew a bare "
            "400 INVALID_ARGUMENT on every attempt while 1 and 2 always "
            "worked. Nothing establishes where a string `enum` stops being "
            "accepted, and a catalogue may hold up to TESTGEN_MAX_SEGMENTS "
            "(400). Above this bound the behaviour is unchanged from before the "
            "setting existed: the canonical format is still enforced when the "
            "response is parsed, and catalogue membership is still enforced by "
            "the traceability validator. 0 disables the enum entirely."
        ),
    )
    testgen_allow_screen_subset: bool = Field(
        default=True,
        description=(
            "Allow a generation request to name an explicit subset of the "
            "approved flow's screens, so a flow too large for one suite can be "
            "covered in bounded, reviewable parts. The subset must be stated by "
            "the caller - never inferred, never silently trimmed - and the stored "
            "version records it, so a partial suite can never be read as covering "
            "the whole flow. Turning it off restores whole-flow-only generation."
        ),
    )

    testgen_max_qa_steps: int = Field(
        default=6,
        gt=0,
        description=(
            "Most `steps` one QA case may list. A case needing more is really "
            "several cases, or one narrating its setup as steps."
        ),
    )
    testgen_max_developer_assertions: int = Field(
        default=5,
        gt=0,
        description="Most `assertions` one developer/unit case may list.",
    )

    testgen_thinking_level: ThinkingLevel = Field(
        default="low",
        description="Thinking level for the initial test-generation call.",
    )
    testgen_repair_thinking_level: ThinkingLevel = Field(
        default="low",
        description=(
            "Thinking level for the repair call. A repair fixes named, concrete "
            "problems rather than deciding what to test, so it needs no more."
        ),
    )

    # --- Execution service (Dev C's runner, reached over HTTP) ---
    # A separate FastAPI service that drives Playwright. This backend never
    # launches a browser: it POSTs one converted case at a time to
    # `/execute/functional` and records what comes back. Unset means execution
    # is not configured, and the API says so rather than guessing a host.
    execution_base_url: str | None = Field(
        default=None,
        description=(
            "Base URL of the execution service, e.g. http://127.0.0.1:8000. "
            "Unset disables the execution endpoints."
        ),
    )
    execution_run_deadline_seconds: float = Field(
        default=3600.0,
        gt=0,
        description=(
            "Longest a whole execution run may keep starting cases (R-16). Cases "
            "not started by then are recorded as not dispatched; the results "
            "already obtained are kept."
        ),
    )
    execution_timeout_seconds: float = Field(
        default=120.0,
        gt=0,
        description=(
            "Per-case HTTP timeout. One case drives a real browser, so this is "
            "generous - but bounded, because a hung run must not hold a request "
            "open forever. No retries: re-sending a case would repeat actions "
            "that change application state."
        ),
    )
    execution_max_concurrency: int = Field(
        default=2,
        ge=1,
        le=16,
        description=(
            "How many cases are dispatched at once. Low by default: each one is "
            "a browser against someone's application, and a test suite is not a "
            "load test."
        ),
    )
    #: How the runner is reached. `http` is the deployed arrangement and the
    #: default, so nothing about an existing installation changes.
    #:
    #: `local` imports the vendored copy of the *same* runner and executes in
    #: this process (see `app.execution.local`). That is what makes the
    #: integration checkable offline - the end-to-end test drives the real
    #: engine against a local HTML fixture - and it lets a single-machine
    #: deployment run execution without standing up a second service. It is
    #: opt-in because it means this process launches browsers, which is a
    #: deployment decision rather than a default.
    execution_mode: Literal["http", "local"] = Field(
        default="http",
        description=(
            "'http' POSTs each case to EXECUTION_BASE_URL. 'local' runs the "
            "vendored Phase 2 runner in this process; it needs playwright "
            "installed but no execution service."
        ),
    )
    execution_evidence_dir: str = Field(
        default="storage/execution-evidence",
        description=(
            "Where the local runner writes screenshots and network logs. Used "
            "only when EXECUTION_MODE=local; in http mode the execution service "
            "keeps its own evidence and serves it."
        ),
    )

    execution_allowed_private_hosts: list[str] = Field(
        default_factory=list,
        description=(
            "Hosts a test may open even though they resolve to a private or "
            "loopback address (a staging app on an internal network). Every other "
            "internal, loopback or metadata address is refused. Server-side only; "
            'a request can never add to it. JSON list, e.g. ["staging.local"].'
        ),
    )
    execution_block_private_targets: bool = Field(
        default=True,
        description=(
            "Refuse to send a browser to private, loopback, link-local (cloud "
            "metadata) and reserved addresses. Turn off only where the runners "
            "are network-isolated by other means."
        ),
    )

    # --- Walkthrough capture (Phase 1 ingestion) ---
    # A live browser a person drives so the application can be *shown*, recorded
    # as source evidence. Not Phase 2 execution, which drives a browser to check
    # an approved case: these settings bound operator sessions, not runs. The
    # SSRF rules above are shared deliberately - a browser launched at a URL is
    # a request from inside the network whichever feature asked for it.
    walkthrough_evidence_dir: str = Field(
        default="storage/walkthrough-evidence",
        description=(
            "Where review screenshots for a walkthrough are written, one folder "
            "per session. Deliberately separate from EXECUTION_EVIDENCE_DIR: "
            "these are for a human reviewing a recording, not proof of a verdict."
        ),
    )
    walkthrough_idle_timeout_seconds: float = Field(
        default=900.0,
        gt=0,
        description=(
            "Close a walkthrough's browser after this long with nothing "
            "observed and no navigation. A recording left open holds a real "
            "browser on the host; an explicit pause does not count as idle."
        ),
    )
    walkthrough_max_duration_seconds: float = Field(
        default=3600.0,
        gt=0,
        description=(
            "The hard limit on one walkthrough, counted from when recording "
            "begins rather than from the launch request, so a slow browser "
            "start is not charged to the operator. Collects a session that was "
            "paused and forgotten, which the idle timeout deliberately will not."
        ),
    )
    # --- Authenticated execution ---
    # Where a signed-in browser session is kept, and how long one is reused.
    # The credentials themselves are NEVER settings: they are read straight
    # from the environment by `app.execution.auth`, so no settings model, no
    # request body and no log can carry one. See that module's header.
    auth_state_dir: str = Field(
        default="storage/auth-state",
        description=(
            "Where Playwright storage state (the cookies that ARE a signed-in "
            "session) is written, one file per profile. As sensitive as the "
            "password; git-ignored, and outside the source tree."
        ),
    )
    auth_state_max_age_seconds: float = Field(
        default=43200.0,
        gt=0,
        description=(
            "How long a saved session is reused before it is re-established. "
            "Freshness is not validity - a session is still verified against "
            "the provider before a protected case runs - so this only bounds "
            "how stale a candidate may be. Twelve hours by default."
        ),
    )

    walkthrough_max_sessions: int = Field(
        default=2,
        ge=1,
        le=16,
        description=(
            "How many walkthroughs may record at once on this host. Each is a "
            "real browser, so an endpoint that launches them without a bound is "
            "a denial-of-service primitive. One per project is enforced "
            "separately and always."
        ),
    )

    # --- Demo API ---
    # The /demo walkthrough router (M1 + M2). It writes to the database and,
    # until the authenticated project API replaces it, is how projects are
    # created. Unset means: on in development, off in staging and production
    # (review item R-02). Set DEMO_API_ENABLED explicitly to override.
    auth_required: bool | None = Field(
        default=None,
        description=(
            "Require a bearer token on every API route except /health and "
            "/api/v1/me. Unset means on everywhere except APP_ENV=development."
        ),
    )
    auth_tokens: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Actor name -> SHA-256 hex digest of that actor's token, as JSON, e.g. "
            '{"human:priya": "<sha256 hex>"}. Digests only; never the token.'
        ),
    )

    @field_validator("auth_tokens")
    @classmethod
    def _check_auth_tokens(cls, value: dict[str, str]) -> dict[str, str]:
        """Actor names that can be recorded, digests that can match, no sharing.

        A malformed digest can never match, so a typo would silently lock that
        person out; an empty name would record their acts under ""; and two
        actors sharing a digest would make whichever came last win.
        """
        cleaned: dict[str, str] = {}
        for actor, token_digest in value.items():
            name = actor.strip()
            if not name or len(name) > 120:
                raise ValueError("AUTH_TOKENS: actor names must be 1-120 characters")
            normalized = str(token_digest).strip().lower()
            if not re.fullmatch(r"[0-9a-f]{64}", normalized):
                raise ValueError(
                    f"AUTH_TOKENS[{name!r}] is not a SHA-256 hex digest (64 hex characters)"
                )
            if name in cleaned:
                raise ValueError(f"AUTH_TOKENS: actor {name!r} is listed twice")
            if normalized in cleaned.values():
                raise ValueError("AUTH_TOKENS: two actors share one token digest")
            cleaned[name] = normalized
        return cleaned

    execution_service_token: SecretStr | None = Field(
        default=None,
        description=(
            "Bearer token this app sends to the execution service "
            "(EXECUTION_MODE=http). The service holds only its digest."
        ),
    )
    max_upload_bytes: int = Field(
        default=50 * 1024 * 1024,
        ge=1,
        description=(
            "Largest upload accepted, in bytes (default 50 MB). Larger uploads are "
            "refused with 413 before they are read into memory."
        ),
    )
    llm_stale_reservation_minutes: int = Field(
        default=60,
        ge=1,
        description=(
            "Age after which an LLM budget reservation with no reconciliation is "
            "settled by the sweeper (R-08). A reservation whose call may still be "
            "running is also held until LLM_TIMEOUT_SECONDS x (LLM_MAX_RETRIES + 1) "
            "has passed, whatever this says."
        ),
    )
    llm_stale_reservation_action: Literal["charge", "release"] = Field(
        default="charge",
        description=(
            "What the sweeper does with a stale reservation: charge its worst "
            "case (fails closed: the call may have been billed) or release it."
        ),
    )
    max_pdf_pages: int = Field(
        default=1000,
        ge=1,
        description="Most pages read from one PDF (R-06); longer PDFs are refused.",
    )
    max_docx_unpacked_bytes: int = Field(
        default=200 * 1024 * 1024,
        ge=1,
        description=(
            "Largest total uncompressed size of a DOCX archive (R-06), so a small "
            "zip bomb cannot exhaust memory."
        ),
    )
    max_audio_seconds: int = Field(
        default=2 * 60 * 60,
        ge=1,
        description=(
            "Longest audio recording sent for transcription, in seconds (R-06). "
            "Exact for WAV and FLAC; for compressed formats a lower bound from "
            "the file size is checked."
        ),
    )
    max_table_rows: int = Field(
        default=20_000,
        ge=1,
        description=(
            "Most data rows read from one CSV or spreadsheet (R-06). A table is "
            "ingested one segment per row, so the row count - not the byte count - "
            "is what decides how many segments a file becomes."
        ),
    )
    max_table_cells: int = Field(
        default=500_000,
        ge=1,
        description=(
            "Most populated cells read from one CSV or spreadsheet (R-06). Bounds "
            "a file that is within the row limit but thousands of columns wide, "
            "which the row limit alone does not catch."
        ),
    )
    max_xlsx_sheets: int = Field(
        default=100,
        ge=1,
        description="Most worksheets read from one workbook (R-06).",
    )
    max_xlsx_unpacked_bytes: int = Field(
        default=200 * 1024 * 1024,
        ge=1,
        description=(
            "Largest total uncompressed size of an XLSX archive (R-06). An XLSX is "
            "a zip, so this is the DOCX guard applied to the same hazard."
        ),
    )
    max_html_bytes: int = Field(
        default=20 * 1024 * 1024,
        ge=1,
        description=(
            "Largest HTML document parsed, in bytes (R-06). Markup expands into "
            "far more parser events than its size suggests, so it is bounded "
            "below MAX_UPLOAD_BYTES."
        ),
    )
    max_html_elements: int = Field(
        default=200_000,
        ge=1,
        description=(
            "Most elements read from one HTML document (R-06). Bounds a small file "
            "built from deeply nested or generated markup."
        ),
    )
    demo_api_enabled: bool | None = None

    @model_validator(mode="after")
    def _price_card_matches_provider(self) -> "Settings":
        if (
            self.app_env != "development"
            and self.llm_budget_enforced
            and self.llm_provider != "offline-fake"
            and self.llm_provider != self.llm_price_card_provider
            and not all(model in self.llm_model_prices for model in self.provider_models())
        ):
            raise ValueError(
                f"LLM_PROVIDER={self.llm_provider} but the LLM_PRICE_* rates are for "
                f"{self.llm_price_card_provider} (LLM_PRICE_CARD_PROVIDER). Set the rates "
                "for the provider's model and LLM_PRICE_CARD_PROVIDER to match, or list "
                "every configured model in LLM_MODEL_PRICES, or the enforced budget "
                "would be priced at the wrong rates."
            )
        return self

    def provider_models(self) -> list[str]:
        """The model ids the configured provider calls, for pricing (R-10)."""
        if self.llm_provider == "gemini":
            return [
                self.gemini_model_flow,
                self.gemini_model_tests,
                self.gemini_model_transcription,
            ]
        if self.llm_provider == "openrouter":
            return [m for m in (self.openrouter_model_flow, self.openrouter_model_tests) if m]
        if self.llm_provider == "anthropic":
            return [self.llm_model_flow, self.llm_model_tests]
        return []

    @model_validator(mode="after")
    def _transcription_is_priced_as_gemini(self) -> "Settings":
        """Audio always goes to Gemini, whatever LLM_PROVIDER says.

        With credentials that let it run, an enforced budget and a card for
        another provider, the transcription model needs its own LLM_MODEL_PRICES
        entry, or every recording would be charged at that provider's rates.
        """
        can_transcribe = self.gemini_api_key is not None or self.gemini_use_vertex
        if (
            self.app_env != "development"
            and self.llm_budget_enforced
            and can_transcribe
            and self.llm_price_card_provider != "gemini"
            and self.gemini_model_transcription not in self.llm_model_prices
        ):
            raise ValueError(
                f"audio transcription runs on {self.gemini_model_transcription} (Gemini) but "
                f"the LLM_PRICE_* rates are for {self.llm_price_card_provider}. Add "
                f"{self.gemini_model_transcription!r} to LLM_MODEL_PRICES, or unset the "
                "Gemini credentials if this deployment does not transcribe audio."
            )
        return self

    def tests_model(self) -> str | None:
        """The model test generation is sent to: the provider's tests model.

        OpenRouter's is optional and falls back to its flow model, as before.
        `None` for the offline provider, which names no model.
        """
        if self.llm_provider == "gemini":
            return self.gemini_model_tests
        if self.llm_provider == "openrouter":
            return self.openrouter_model_tests or self.openrouter_model_flow
        if self.llm_provider == "anthropic":
            return self.llm_model_tests
        return None

    def default_model(self) -> str | None:
        """The model a call that names none is sent to: the provider's flow model."""
        models = self.provider_models()
        return models[0] if models else None

    @model_validator(mode="after")
    def _resolve_auth(self) -> "Settings":
        if self.auth_required is None:
            self.auth_required = self.app_env != "development"
        return self

    @model_validator(mode="after")
    def _resolve_demo_api(self) -> "Settings":
        if self.demo_api_enabled is None:
            self.demo_api_enabled = self.app_env == "development"
        return self

    # --- resolution and guards, once, at construction ---

    @model_validator(mode="after")
    def _resolve_output_ceilings(self) -> "Settings":
        """Fill the derived output ceilings, then refuse unsupported ones.

        **Why this is here rather than at the call sites.** Every per-purpose
        ceiling used to be an independent literal, and two of them were
        documented as being equal while nothing made them equal. That is the
        defect this method exists to remove: a derived value is derived in one
        place, at construction, so `Settings` hands out numbers that are
        already consistent and no caller has to remember the relationship.

        Two steps, in order:

        1. `testgen_repair_max_output_tokens` follows
           `testgen_max_output_tokens` when it is `None`. **`None` is the
           sentinel, deliberately, and not `model_fields_set`.** That looked
           like the more precise test and is not: pydantic-settings reports the
           field as "set" even when no argument, environment variable or `.env`
           entry supplied it, so a `model_fields_set` check resolved on the
           `_env_file` path and silently skipped on the environment-variable
           path — leaving the field `None` and the resolution to a fallback
           elsewhere. `None` cannot drift like that, because an explicitly
           configured ceiling is never `None`.
        2. Every ceiling is checked against the **effective** supported
           maximum, which is `llm_max_output_tokens_supported` when set and the
           configured model's own documented ceiling otherwise. A ceiling above
           it fails **here**, naming the setting and both numbers, instead of
           becoming a provider error on a call that has already been priced and
           reserved.
        3. Every configured `thinking_level` is checked against the model's
           supported set. An unsupported level **fails** rather than being sent
           and ignored: a silently dropped level is indistinguishable from one
           that was honoured, so an operator who set `high` and got the default
           would have no way to tell. `LLM_THINKING_STRICT=false` turns that
           into a pass, for running against a model the table does not know.

        Deliberately purpose-specific in both directions: nothing in this
        method raises any other stage's ceiling, and the check does not lower
        one either — it refuses, because silently clamping would make
        `GET /api/v1/llm/configuration` and preflight report a ceiling the
        provider was never asked for.
        """
        if self.testgen_repair_max_output_tokens is None:
            self.testgen_repair_max_output_tokens = self.testgen_max_output_tokens

        # **Only the explicit scalar is checked here.** The model-derived
        # ceiling and the thinking-level check live at the provider boundary
        # (`app.llm.capabilities.validate_model_limits`, called by
        # `app.llm.factory.get_provider`) because this module must import
        # nothing from `app.llm` - `tests/test_config.py` pins that layering,
        # and the model's capabilities are provider knowledge, not
        # configuration. Both run before any call is made, so a misconfigured
        # ceiling or level still fails loudly and for free.
        supported = self.llm_max_output_tokens_supported
        if supported is not None:
            for name in _OUTPUT_CEILING_SETTINGS:
                ceiling = getattr(self, name, None)
                if ceiling is not None and ceiling > supported:
                    raise ValueError(
                        f"{name.upper()}={ceiling} exceeds "
                        f"LLM_MAX_OUTPUT_TOKENS_SUPPORTED={supported}. Lower "
                        "the ceiling, or raise the supported maximum once a "
                        "call at the new value has been observed to succeed - "
                        "see that setting's description and "
                        "app.llm.capabilities."
                    )
        return self

    #: Whether each secondary envelope was derived rather than configured.
    #: Private attributes, not `model_fields_set`: assigning a derived value in
    #: `_resolve_budget_envelopes` *adds* the field to `model_fields_set`, so
    #: after resolution every envelope reads as "explicitly set" and the
    #: distinction the budget endpoint needs is gone. The same trap, in a
    #: different disguise, as the one `_resolve_output_ceilings` documents.
    _output_token_envelope_derived: bool = PrivateAttr(default=False)
    _calls_envelope_derived: bool = PrivateAttr(default=False)

    @model_validator(mode="after")
    def _resolve_budget_envelopes(self) -> "Settings":
        """Fill the secondary call and output-token envelopes from the money ceiling.

        **Why this exists.** Both envelopes documented themselves as sized
        "just above what the money ceiling can buy" and nothing made that true.
        They were literals against a 400 ceiling; the ceiling moved to 1,000
        and they did not, so the token envelope - a backstop for a price list
        misconfigured to zero - silently became the guard that bound first,
        while every report still read as though cost were in force. Deriving
        them here is the same remedy `_resolve_output_ceilings` applies to
        `testgen_repair_max_output_tokens`: one place owns the relationship, so
        `Settings` cannot hand out two numbers that contradict each other.

        `None` is the sentinel, for the reason given at length in
        `_resolve_output_ceilings`: pydantic-settings reports a field as "set"
        even when nothing supplied it, so `model_fields_set` resolves on the
        `_env_file` path and skips on the environment-variable path. An
        explicitly configured envelope is never `None`.

        The zero-price case is the one the derivation cannot express, and it is
        also the only case these envelopes exist for: with the output price at
        zero there is no quantity the ceiling buys, and cost cannot bind. The
        historical literals are used there instead, so the guard that is meant
        to catch that exact misconfiguration is never itself unbounded by it.

        Deliberately not a refusal, unlike the output-ceiling check above: a
        pinned envelope *below* what the money ceiling buys is a legitimate
        choice (a deployment that wants token exposure to bind first), so it is
        honoured and reported - see `budget_envelope_basis` - rather than
        rejected.
        """
        exact = self._affordable_output_tokens_exact()
        affordable = None if exact is None else int(exact)
        if self.llm_project_max_output_tokens is None:
            self._output_token_envelope_derived = True
            self.llm_project_max_output_tokens = (
                _BUDGET_UNPRICED_MAX_OUTPUT_TOKENS
                if exact is None
                # Rounded from the UNTRUNCATED quantity, not from the reported
                # integer: 400 at 300 per 1M buys 1,333,333.33 tokens, and
                # truncating before applying the headroom turns a clean
                # 1,400,000 envelope into 1,399,999. The reported "affordable"
                # figure is still truncated, because a fraction of a token
                # cannot be bought.
                else round(exact * _BUDGET_ENVELOPE_HEADROOM)
            )
        if self.llm_project_max_calls is None:
            self._calls_envelope_derived = True
            self.llm_project_max_calls = (
                _BUDGET_UNPRICED_MAX_CALLS
                if affordable is None
                else max(int(self.deployment_max_cost_inr / _BUDGET_CURRENCY_PER_CALL), 1)
            )
        return self

    @property
    def deployment_max_cost_inr(self) -> float:
        """THE money ceiling: admitted cumulative spend for the whole deployment.

        `llm_deployment_max_cost_inr` is the same number under an accurate name
        and wins when set; `llm_project_max_cost_inr` is the historical name and
        the default, so an existing `.env` keeps meaning what it already meant.
        They are one allowance, never two.

        Here rather than only in `app.llm.ledger.ProjectBudgetLedger` because
        the envelope derivation above needs the same number, and a second copy
        of "which name wins" is how two numbers that must agree stop agreeing.
        The ledger reads this property.
        """
        if self.llm_deployment_max_cost_inr is not None:
            return self.llm_deployment_max_cost_inr
        return self.llm_project_max_cost_inr

    @property
    def inr_per_million_output_tokens(self) -> float:
        """The output rate in the budget's own currency, zero included."""
        return self.llm_price_output_per_million_usd * self.llm_usd_to_inr

    def _affordable_output_tokens_exact(self) -> float | None:
        """Unrounded output tokens the money ceiling buys, or `None` when unpriced.

        Separate from the public property so the envelope derivation rounds
        once, from the exact quantity, rather than compounding the property's
        truncation with its own.
        """
        rate = self.inr_per_million_output_tokens
        if rate <= 0:
            return None
        return self.deployment_max_cost_inr / rate * 1_000_000

    @property
    def affordable_output_tokens(self) -> int | None:
        """Output tokens the money ceiling buys outright, or `None` when unpriced.

        `None` means the output price is zero, so the ceiling buys an unbounded
        quantity and cost can never bind - which is the single scenario the
        secondary envelopes are kept for.
        """
        exact = self._affordable_output_tokens_exact()
        return None if exact is None else int(exact)

    @property
    def llm_project_calls_envelope(self) -> int:
        """The call envelope, always an `int`.

        The typed accessor callers use, for the reason
        `testgen_repair_output_ceiling` exists: re-applying a fallback at each
        call site is how the derived number and its source drifted apart.
        """
        if self.llm_project_max_calls is None:  # pragma: no cover
            return _BUDGET_UNPRICED_MAX_CALLS
        return self.llm_project_max_calls

    @property
    def llm_project_output_token_envelope(self) -> int:
        """The output-token envelope, always an `int`. See the accessor above."""
        if self.llm_project_max_output_tokens is None:  # pragma: no cover
            return _BUDGET_UNPRICED_MAX_OUTPUT_TOKENS
        return self.llm_project_max_output_tokens

    @property
    def budget_envelope_basis(self) -> dict[str, object]:
        """How each secondary envelope got its number, for the budget endpoint.

        Reported because "which guard is actually in force" stopped being
        readable once the two could disagree. `binds_before_cost` is the
        inverted state this derivation removes: an envelope that stops below
        what the money ceiling buys is the thing refusing the call, whatever
        the cost figures alongside it suggest.
        """
        affordable = self.affordable_output_tokens
        tokens = self.llm_project_output_token_envelope
        return {
            "cost_ceiling": self.deployment_max_cost_inr,
            "currency": self.llm_price_currency,
            "inr_per_million_output_tokens": self.inr_per_million_output_tokens,
            "affordable_output_tokens": affordable,
            "output_tokens": tokens,
            "output_tokens_derived": self._output_token_envelope_derived,
            "calls": self.llm_project_calls_envelope,
            "calls_derived": self._calls_envelope_derived,
            "priced": affordable is not None,
            "binds_before_cost": affordable is not None and tokens <= affordable,
        }

    @property
    def configured_output_ceilings(self) -> dict[str, int]:
        """Every per-purpose output ceiling, by setting name.

        The input to the model-capability check at the provider boundary, and
        to `GET /api/v1/llm/configuration`. Exposed as data so the list of
        guarded purposes lives in one place rather than being restated by each
        reader.
        """
        return {
            name: ceiling
            for name in _OUTPUT_CEILING_SETTINGS
            if (ceiling := getattr(self, name, None)) is not None
        }

    @property
    def configured_thinking_levels(self) -> dict[str, str]:
        """Every per-purpose thinking level that is actually set, by setting name."""
        return {
            name: level
            for name in _THINKING_LEVEL_SETTINGS
            if (level := getattr(self, name, None)) is not None
        }

    @property
    def testgen_repair_output_ceiling(self) -> int:
        """The repair ceiling, always an `int`.

        `testgen_repair_max_output_tokens` is `int | None` so that "unset" can
        mean "follow the generation ceiling", and `_resolve_output_ceilings`
        has already filled it on every construction path. This property is the
        typed accessor callers use, so no call site has to narrow the optional
        or re-apply the fallback — re-applying it in two places is how the two
        numbers drifted apart in the first place.
        """
        if self.testgen_repair_max_output_tokens is None:  # pragma: no cover
            # Genuinely unreachable now that the validator keys off `None`
            # rather than `model_fields_set`. Kept as a typed floor so a
            # `Settings` built by some future path that skipped validation
            # still answers an int, rather than handing the provider `None` and
            # having it read as "no ceiling".
            return self.testgen_max_output_tokens
        return self.testgen_repair_max_output_tokens


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached `Settings` instance.

    Cached so that `.env` is parsed exactly once per process. For tests that
    need to override values, call `get_settings.cache_clear()` first.
    """
    return Settings()
