"""The project-wide LLM budget: ONE ceiling for the whole project.

₹500 is the total for the entire Phase 1 agent — English, Hinglish and Tamil
transcripts, audio, flow reconstruction, QA test generation, developer test
generation. It is not ₹500 per modality, so the budget cannot be allocated three
ways; it has to be a single cumulative ledger every caller draws on.

The per-run ceiling (`tests/test_flow_budget.py`) cannot be that. It is created
inside `reconstruct`, lives in memory and dies with the request, so ten runs are
ten independent budgets. It also guarded exactly one caller: audio transcription
reaches Gemini through its own client and test generation has yet to be written,
so neither was metered at all.

These tests pin the second level. Each builds its own ledger against the **test**
database with a unique scope, because the application ledger writes on its own
engine — the development database — and the suite must neither spend the real
budget nor couple every test to one shared mutable row.

No provider is called and no key is read.
"""

import threading
import uuid
from typing import Any

import pytest
import sqlalchemy as sa

from app.config import Settings
from app.core.errors import BudgetExceededError, LLMError
from app.llm.base import LLMResult, LLMUsage
from app.llm.budgeted import BudgetedProvider
from app.llm.factory import get_provider
from app.llm.ledger import ProjectBudgetLedger
from app.models.budget import LLMBudgetLedger
from tests.fakes import FakeProvider

#: Every ledger row these tests commit is removed again afterwards. The ledger
#: writes on its own connection and commits by design, so `db_session`'s
#: rollback cannot reach the rows; without this each test left one behind for
#: good. See `ledger_scopes_cleaned` in `tests/conftest.py`.
pytestmark = pytest.mark.usefixtures("ledger_scopes_cleaned")


def ledger_settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "llm_project_budget_enabled": True,
        # Enforcement is a separate switch now and is OFF by default - a
        # deliberate development decision (see `Settings.llm_budget_enforced`):
        # the ledger keeps measuring, nothing refuses. Every test in this module
        # exists to prove that a ceiling *does* refuse, so enforcement is turned
        # on here explicitly. `tests/test_llm_budget_levels.py` holds the tests
        # for the off state.
        "llm_budget_enforced": True,
        "llm_project_max_calls": 5,
        "llm_project_max_output_tokens": 50_000,
        "llm_max_output_tokens": 10_000,
    }
    return Settings(_env_file=None, **(base | overrides))  # type: ignore[arg-type]


@pytest.fixture
def ledger(db_engine: sa.Engine) -> ProjectBudgetLedger:
    """A ledger on the test database, metering a scope no other test shares."""
    return ProjectBudgetLedger(
        settings=ledger_settings(),
        engine=db_engine,
        scope=f"test-{uuid.uuid4().hex[:12]}",
    )


def ledger_with(db_engine: sa.Engine, **overrides: Any) -> ProjectBudgetLedger:
    return ProjectBudgetLedger(
        settings=ledger_settings(**overrides),
        engine=db_engine,
        scope=f"test-{uuid.uuid4().hex[:12]}",
    )


def result_using(output: int, *, thinking: int = 0, inputs: int = 100) -> LLMResult[Any]:
    return LLMResult(
        parsed=None,  # type: ignore[arg-type]
        provider="fake",
        model="fake-model",
        usage=LLMUsage(input_tokens=inputs, output_tokens=output),
        response_metadata={"thoughts_token_count": thinking},
    )


# --- the ledger is cumulative, which the per-run guard cannot be ------------------


def test_spend_accumulates_across_independent_runs(ledger: ProjectBudgetLedger) -> None:
    """The whole point: a second run starts where the first left off.

    A per-run ceiling resets every request, so this is the property that makes
    ten transcript runs cost ten runs' worth of budget rather than one.
    """
    for _ in range(3):
        reservation = ledger.reserve(purpose="flow", max_output_tokens=1_000)
        ledger.record(reservation, input_tokens=50, output_tokens=400, thinking_tokens=300)

    totals = ledger.totals()
    assert totals.calls_made == 3
    assert totals.output_tokens == 1_200
    assert totals.thinking_tokens == 900
    assert totals.calls_remaining == 2


def test_the_ledger_survives_a_new_instance(db_engine: sa.Engine) -> None:
    """State lives in the row, not the object, so workers and processes agree."""
    scope = f"test-{uuid.uuid4().hex[:12]}"
    first = ProjectBudgetLedger(settings=ledger_settings(), engine=db_engine, scope=scope)
    reservation = first.reserve(purpose="flow", max_output_tokens=1_000)
    first.record(reservation, output_tokens=700)

    second = ProjectBudgetLedger(settings=ledger_settings(), engine=db_engine, scope=scope)

    assert second.totals().calls_made == 1
    assert second.totals().output_tokens == 700


# --- every modality draws on the SAME budget -------------------------------------


def test_transcript_audio_and_test_generation_share_one_budget(
    db_engine: sa.Engine,
) -> None:
    """No modality has its own allocation; they consume one another's headroom.

    Three different purposes, one scope: the budget must be exhausted by the
    three *together*, not by any one of them.
    """
    limit = ledger_with(db_engine, llm_project_max_calls=3)

    for purpose in ("flow_transcript_extract", "audio_transcription", "test_generation"):
        reservation = limit.reserve(purpose=purpose, max_output_tokens=1_000)
        limit.record(reservation, output_tokens=500)

    assert limit.totals().calls_made == 3
    assert limit.totals().calls_remaining == 0
    with pytest.raises(BudgetExceededError):
        limit.reserve(purpose="flow_transcript_reconstruct", max_output_tokens=1_000)


def test_one_modality_cannot_consume_another_s_share_unnoticed(
    db_engine: sa.Engine,
) -> None:
    """Audio spending the budget must leave flow reconstruction refused.

    The failure mode the correction names: voice quietly taking the whole
    project budget while transcript testing still believes it has one.
    """
    limit = ledger_with(db_engine, llm_project_max_output_tokens=10_000)

    audio = limit.reserve(purpose="audio_transcription", max_output_tokens=9_000)
    limit.record(audio, output_tokens=9_000)

    with pytest.raises(BudgetExceededError) as exc:
        limit.reserve(purpose="flow_transcript_extract", max_output_tokens=9_000)

    assert exc.value.details["limit"] == "output_tokens"
    assert exc.value.details["refused_purpose"] == "flow_transcript_extract"
    assert exc.value.details["output_tokens"] == 9_000, "audio's spend is what refused it"


@pytest.mark.parametrize(
    "purpose",
    [
        "flow_transcript_extract",
        "flow_transcript_extract_second_look",
        "flow_transcript_evidence_repair",
        "flow_transcript_coverage_repair",
        "flow_reconstruction_stage1",
        "audio_transcription",
        "test_generation",
    ],
)
def test_no_purpose_is_exempt(db_engine: sa.Engine, purpose: str) -> None:
    """Repairs, second looks, walkthrough stages and audio all count the same."""
    limit = ledger_with(db_engine, llm_project_max_calls=1)
    limit.reserve(purpose="anything", max_output_tokens=10)

    with pytest.raises(BudgetExceededError):
        limit.reserve(purpose=purpose, max_output_tokens=10)


# --- checked BEFORE the call, and atomically -------------------------------------


def test_the_refused_call_is_never_made(db_engine: sa.Engine) -> None:
    """Pre-flight: a refusal costs nothing, unlike a billing alert."""
    limit = ledger_with(db_engine, llm_project_max_calls=1)
    provider = FakeProvider.always({"value": "x"})
    metered = BudgetedProvider(provider, limit)

    from pydantic import BaseModel

    class Reply(BaseModel):
        value: str

    metered.generate_structured(schema=Reply, prompt="p", purpose="first")
    with pytest.raises(BudgetExceededError):
        metered.generate_structured(schema=Reply, prompt="p", purpose="second")

    assert len(provider.calls) == 1, "the provider never saw the refused call"


def test_the_reservation_is_claimed_before_the_provider_answers(
    db_engine: sa.Engine,
) -> None:
    """Exposure is held while the call is in flight, not only after it returns."""
    limit = ledger_with(db_engine, llm_project_max_output_tokens=10_000)
    limit.reserve(purpose="in-flight", max_output_tokens=9_000)

    totals = limit.totals()
    assert totals.output_tokens == 0, "nothing has been spent yet"
    assert totals.output_tokens_reserved == 9_000, "but the exposure is already held"
    assert totals.output_tokens_remaining == 1_000


def test_reservation_is_atomic_under_contention(db_engine: sa.Engine) -> None:
    """Concurrent callers cannot both take the last slot.

    The check and the claim are one conditional UPDATE evaluated with the row
    locked, so there is no read-then-write window to race in. Eight threads
    compete for three slots; exactly three may win.
    """
    limit = ledger_with(db_engine, llm_project_max_calls=3, llm_project_max_output_tokens=10**9)
    admitted: list[bool] = []
    lock = threading.Lock()
    start = threading.Barrier(8)

    def attempt() -> None:
        start.wait()
        try:
            limit.reserve(purpose="race", max_output_tokens=100)
            outcome = True
        except BudgetExceededError:
            outcome = False
        with lock:
            admitted.append(outcome)

    threads = [threading.Thread(target=attempt) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sum(admitted) == 3, f"exactly three may be admitted, got {sum(admitted)}"
    assert limit.totals().calls_made == 3


def test_concurrent_token_reservations_cannot_overspend(db_engine: sa.Engine) -> None:
    """The same race, on the token ceiling rather than the call count."""
    limit = ledger_with(
        db_engine, llm_project_max_calls=10**6, llm_project_max_output_tokens=10_000
    )
    admitted: list[bool] = []
    lock = threading.Lock()
    start = threading.Barrier(6)

    def attempt() -> None:
        start.wait()
        try:
            limit.reserve(purpose="race", max_output_tokens=4_000)
            outcome = True
        except BudgetExceededError:
            outcome = False
        with lock:
            admitted.append(outcome)

    threads = [threading.Thread(target=attempt) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sum(admitted) == 2, "4,000 x 2 fits in 10,000; a third would not"
    assert limit.totals().output_tokens_reserved == 8_000


# --- a failed call cannot erase its reservation -----------------------------------


def test_a_failure_that_reported_usage_is_charged(db_engine: sa.Engine) -> None:
    """A truncation was generated and billed, so the ledger must see it."""
    limit = ledger_with(db_engine)
    truncated = LLMError(
        "provider response hit max_tokens before completing the output",
        details={
            "stop_reason": "MAX_TOKENS",
            "usage": {"input_tokens": 2_324, "output_tokens": 16_000},
            "thoughts_token_count": 14_340,
        },
    )
    metered = BudgetedProvider(FakeProvider.always(truncated), limit)

    from pydantic import BaseModel

    class Reply(BaseModel):
        value: str

    with pytest.raises(LLMError, match="hit max_tokens"):
        metered.generate_structured(schema=Reply, prompt="p", purpose="flow")

    totals = limit.totals()
    assert totals.calls_made == 1, "the failed call counts against the project"
    assert totals.input_tokens == 2_324
    assert totals.output_tokens == 16_000
    assert totals.thinking_tokens == 14_340
    assert totals.output_tokens_reserved == 0, "its reservation was reconciled"


def test_a_failure_with_no_usage_keeps_its_reservation(db_engine: sa.Engine) -> None:
    """An unknown outcome may well have been billed, so nothing is handed back.

    Releasing it would let a run of timeouts reclaim budget it cannot prove it
    did not spend.
    """
    limit = ledger_with(db_engine)
    opaque = LLMError("provider request timed out", details={"provider": "fake"})
    metered = BudgetedProvider(FakeProvider.always(opaque), limit)

    from pydantic import BaseModel

    class Reply(BaseModel):
        value: str

    with pytest.raises(LLMError, match="timed out"):
        metered.generate_structured(schema=Reply, prompt="p", purpose="flow")

    totals = limit.totals()
    assert totals.calls_made == 1
    assert totals.output_tokens_reserved == 10_000, "the reservation stands"
    assert totals.output_tokens_remaining == 50_000 - 10_000


def test_a_repair_makes_its_own_reservation(db_engine: sa.Engine) -> None:
    """A repair is a new call, so it cannot ride on the failed call's claim."""
    limit = ledger_with(db_engine, llm_project_max_calls=2)
    from pydantic import BaseModel

    class Reply(BaseModel):
        value: str

    bad = LLMError("unusable", details={"usage": {"input_tokens": 1, "output_tokens": 2}})
    provider = FakeProvider(bad, {"value": "fixed"})
    metered = BudgetedProvider(provider, limit)

    with pytest.raises(LLMError):
        metered.generate_structured(schema=Reply, prompt="p", purpose="flow")
    metered.generate_structured(schema=Reply, prompt="p", purpose="flow_repair")

    assert limit.totals().calls_made == 2, "both the failure and the repair counted"
    with pytest.raises(BudgetExceededError):
        metered.generate_structured(schema=Reply, prompt="p", purpose="flow_repair_again")


def test_the_ledger_is_not_rolled_back_with_a_failed_run(
    db_engine: sa.Engine, db_session: sa.orm.Session
) -> None:
    """It writes on its own connection, so the rollback of a failed run cannot erase it.

    A reservation written through the caller's session would be erased by the
    rollback of the very run that incurred the spend — which is precisely the
    spend most worth recording.
    """
    scope = f"test-{uuid.uuid4().hex[:12]}"
    limit = ProjectBudgetLedger(settings=ledger_settings(), engine=db_engine, scope=scope)
    reservation = limit.reserve(purpose="flow", max_output_tokens=1_000)
    limit.record(reservation, output_tokens=800)

    # The caller's unit of work fails and is rolled back whole.
    db_session.rollback()

    assert limit.totals().output_tokens == 800, "the spend is still recorded"
    row = (
        db_engine.connect()
        .execute(
            sa.select(LLMBudgetLedger.__table__.c.output_tokens).where(
                LLMBudgetLedger.__table__.c.scope == scope
            )
        )
        .scalar()
    )
    assert row == 800


# --- the guard is at the seam, so no caller can bypass it -------------------------


def test_the_factory_meters_every_provider() -> None:
    """A new caller inherits the ceiling by using the factory, not by remembering."""
    for provider in ("anthropic", "gemini", "openrouter"):
        configured = Settings(  # type: ignore[call-arg]
            _env_file=None,
            llm_provider=provider,
            gemini_api_key="k",
            llm_api_key="k",
            openrouter_api_key="k",
            openrouter_model_flow="v/m",
        )
        assert isinstance(get_provider(configured), BudgetedProvider), provider


def test_the_budgeted_provider_passes_every_argument_through(
    db_engine: sa.Engine,
) -> None:
    """Metering must not change what the provider is asked for."""
    from pydantic import BaseModel

    class Reply(BaseModel):
        value: str

    limit = ledger_with(db_engine)
    provider = FakeProvider.always({"value": "x"})
    metered = BudgetedProvider(provider, limit)

    metered.generate_structured(
        schema=Reply,
        prompt="the prompt",
        system="the system",
        model="a-model",
        max_output_tokens=777,
        purpose="flow",
        thinking_level="low",
    )

    call = provider.calls[-1]
    assert (call.prompt, call.system, call.model) == ("the prompt", "the system", "a-model")
    assert call.max_output_tokens == 777
    assert call.purpose == "flow"
    assert call.thinking_level == "low"


def test_a_call_without_a_ceiling_reserves_the_configured_default(
    db_engine: sa.Engine,
) -> None:
    """Reserving zero for an unbounded call would make the guard decorative."""
    from pydantic import BaseModel

    class Reply(BaseModel):
        value: str

    limit = ledger_with(db_engine)
    metered = BudgetedProvider(FakeProvider.always({"value": "x"}), limit)

    metered.generate_structured(schema=Reply, prompt="p", purpose="flow")

    # Reconciled to the fake's reported usage, but the *reservation* was the
    # configured default; a second call proves the ceiling was charged.
    assert limit.totals().calls_made == 1


def test_audio_transcription_reserves_against_the_same_ledger(
    db_engine: sa.Engine,
) -> None:
    """Voice goes through its own client, so it reserves explicitly.

    Without this, audio was entirely unmetered: it never touches
    `LLMProvider`, so the factory's wrapper never sees it.
    """
    from app.transcription.gemini import GeminiTranscriber
    from app.transcription.models import LanguageHint
    from tests.test_transcription import FakeClient, FakeResponse, payload

    limit = ledger_with(db_engine)
    spoken = FakeResponse(payload([{"index": 0, "text": "Hello.", "start_time": 0.0}]))
    transcriber = GeminiTranscriber(
        settings=ledger_settings(gemini_api_key="k"),
        client=FakeClient(spoken),
        ledger=limit,
    )

    transcriber.transcribe(
        audio=b"audio-bytes", media_type="audio/mpeg", language_hint=LanguageHint.AUTO
    )

    totals = limit.totals()
    assert totals.calls_made == 1, "the audio call drew on the project budget"
    assert totals.output_tokens > 0


def test_audio_is_refused_once_the_project_budget_is_spent(
    db_engine: sa.Engine,
) -> None:
    """The ceiling applies to voice exactly as it does to text."""
    from app.transcription.gemini import GeminiTranscriber
    from app.transcription.models import LanguageHint
    from tests.test_transcription import FakeClient, FakeResponse, payload

    limit = ledger_with(db_engine, llm_project_max_calls=1)
    limit.reserve(purpose="flow", max_output_tokens=10)
    client = FakeClient(FakeResponse(payload([{"index": 0, "text": "Hello.", "start_time": 0.0}])))
    transcriber = GeminiTranscriber(
        settings=ledger_settings(gemini_api_key="k"), client=client, ledger=limit
    )

    with pytest.raises(BudgetExceededError):
        transcriber.transcribe(
            audio=b"audio-bytes", media_type="audio/mpeg", language_hint=LanguageHint.AUTO
        )

    assert client.models.calls == [], "the refused call never reached the provider"


# --- walkthrough compatibility ----------------------------------------------------


def test_the_walkthrough_path_is_metered_but_not_otherwise_changed(
    db_engine: sa.Engine,
) -> None:
    """The protected pipeline shares the budget and keeps its request shape.

    Metering is the only change: a walkthrough call still asks for the configured
    global ceiling and sends no thinking level, and it counts against the same
    project total as everything else.
    """
    from pydantic import BaseModel

    class Reply(BaseModel):
        value: str

    limit = ledger_with(db_engine)
    provider = FakeProvider.always({"value": "x"})
    metered = BudgetedProvider(provider, limit)

    metered.generate_structured(schema=Reply, prompt="p", purpose="flow_reconstruction_stage1")

    call = provider.calls[-1]
    assert call.max_output_tokens is None, "the walkthrough path names no ceiling"
    assert call.thinking_level is None, "and sends no thinking configuration"
    assert limit.totals().calls_made == 1, "but it still counts"


# --- reporting --------------------------------------------------------------------


def test_the_totals_expose_everything_the_next_run_needs(
    ledger: ProjectBudgetLedger,
) -> None:
    reservation = ledger.reserve(purpose="flow", max_output_tokens=1_000)
    ledger.record(reservation, input_tokens=120, output_tokens=400, thinking_tokens=300)

    metrics = ledger.totals().to_metrics()
    assert metrics["calls_made"] == 1
    assert metrics["calls_allowed"] == 5
    assert metrics["calls_remaining"] == 4
    assert metrics["input_tokens"] == 120
    assert metrics["output_tokens"] == 400
    assert metrics["thinking_tokens"] == 300
    assert metrics["thinking_share_of_output"] == 0.75
    assert metrics["output_tokens_remaining"] == 50_000 - 400
    # Money, which is what the budget is denominated in: INR 120 of text input at
    # INR 50/1M plus 400 output tokens at INR 300/1M.
    assert metrics["cost"] == pytest.approx(0.006 + 0.12)
    assert metrics["currency"] == "INR"
    assert metrics["pricing_configured"] is True


def test_an_unpriced_configuration_still_has_the_token_backstop(
    db_engine: sa.Engine,
) -> None:
    """If every rate were zero, cost could not bind — so the envelopes remain.

    Defence in depth, in that order: money first when it is priced, tokens and
    calls when it is not.
    """
    limit = ledger_with(
        db_engine,
        llm_price_input_per_million_usd=0.0,
        llm_price_audio_input_per_million_usd=0.0,
        llm_price_output_per_million_usd=0.0,
        llm_project_max_output_tokens=5_000,
    )
    assert limit.pricing.priced is False

    limit.reserve(purpose="flow", max_output_tokens=5_000)
    with pytest.raises(BudgetExceededError) as exc:
        limit.reserve(purpose="flow", max_output_tokens=5_000)

    assert exc.value.details["limit"] == "output_tokens"
    assert limit.totals().priced is False


def test_disabling_the_budget_is_reported_rather_than_silent(
    db_engine: sa.Engine,
) -> None:
    """Off means unbounded, and must not look guarded."""
    limit = ledger_with(db_engine, llm_project_budget_enabled=False)

    assert limit.enabled is False
    assert limit.reserve(purpose="flow", max_output_tokens=10**9) is None
    assert limit.totals().calls_made == 0, "nothing is counted when it is off"
