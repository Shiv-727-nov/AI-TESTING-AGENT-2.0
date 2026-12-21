"""Budget ledger: R-08 (a call never sent costs nothing) and R-11 (envelope, lock order).

Same pattern as `tests/test_llm_project_budget.py`: a ledger on the test
database with a scope of its own, no provider called.
"""

from __future__ import annotations

from decimal import Decimal

import pytest
import sqlalchemy as sa
from pydantic import BaseModel

from app.config import Settings
from app.core.errors import LLMError, LLMNotSentError
from app.llm.budgeted import BudgetedProvider
from app.llm.context import RunCostEnvelope
from tests.fakes import FakeProvider
from tests.test_llm_project_budget import ledger_with

pytestmark = pytest.mark.usefixtures("ledger_scopes_cleaned")


class Reply(BaseModel):
    value: str


def test_a_call_refused_before_sending_releases_everything(db_engine: sa.Engine) -> None:
    limit = ledger_with(db_engine)
    refused = LLMNotSentError("no API key is configured", details={"setting": "LLM_API_KEY"})
    metered = BudgetedProvider(FakeProvider.always(refused), limit)

    for _ in range(10):  # each used to keep 10,000 tokens reserved for ever
        with pytest.raises(LLMError):
            metered.generate_structured(schema=Reply, prompt="p", purpose="flow")

    totals = limit.totals()
    assert totals.output_tokens_reserved == 0
    assert totals.cost_inr_reserved == 0
    assert totals.calls_made == 0, "an attempt refused locally is not a call made"


def test_a_missing_key_is_a_not_sent_error() -> None:
    from app.llm.anthropic import AnthropicProvider

    provider = AnthropicProvider(settings=Settings(_env_file=None, llm_api_key=None))
    with pytest.raises(LLMNotSentError):
        provider._build_client()


def test_a_database_failure_in_reserve_gives_the_run_its_claim_back(
    db_engine: sa.Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    limit = ledger_with(db_engine)
    envelope = RunCostEnvelope(Decimal(100))

    class Broken:
        def begin(self):
            raise sa.exc.OperationalError("SELECT", {}, Exception("connection lost"))

    monkeypatch.setattr(type(limit), "engine", property(lambda self: Broken()))
    with pytest.raises(sa.exc.OperationalError):
        limit.reserve(purpose="flow", max_output_tokens=1_000, run=envelope)

    assert envelope.reserved_inr == 0


# --- R-10: the price card must be for the provider in use ------------------------


def test_production_refuses_an_enforced_budget_priced_for_another_provider() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="LLM_PRICE_CARD_PROVIDER"):
        Settings(
            _env_file=None,
            app_env="production",
            llm_provider="anthropic",
            llm_budget_enforced=True,
        )


def test_a_matching_price_card_is_accepted() -> None:
    settings = Settings(
        _env_file=None,
        app_env="production",
        llm_provider="anthropic",
        llm_price_card_provider="anthropic",
        llm_budget_enforced=True,
    )
    assert settings.llm_price_card_provider == "anthropic"


# --- R-09: a failure after the response was served carries its usage ---------------


def test_an_anthropic_refusal_after_generation_is_charged() -> None:
    from app.llm.budgeted import usage_from_error
    from tests.test_llm_anthropic import FakeParsedMessage, FakeUsage, provider_for

    provider = provider_for(
        FakeParsedMessage(None, stop_reason="max_tokens", usage=FakeUsage(output_tokens=4000))
    )
    with pytest.raises(LLMError) as exc:
        provider.generate_structured(schema=Reply, prompt="p", purpose="flow")
    assert usage_from_error(exc.value)["output_tokens"] == 4000


def test_an_openrouter_error_inside_a_200_is_charged_for_what_it_produced() -> None:
    from app.llm.budgeted import usage_from_error
    from tests import test_llm_openrouter as orr

    provider = orr.provider_for(
        orr.FakeResponse(
            None,
            finish_reason="error",
            error={"code": 502},
            usage=orr.FakeUsage(completion_tokens=900),
        )
    )
    with pytest.raises(LLMError) as exc:
        provider.generate_structured(schema=Reply, prompt="p", purpose="flow")
    assert usage_from_error(exc.value)["output_tokens"] == 900


# --- R-08: every reservation is a row, and a stale one is settled ----------------


def _held(db_engine: sa.Engine, reservation) -> int:
    from app.models.budget import LLMBudgetReservation

    table = LLMBudgetReservation.__table__
    with db_engine.begin() as connection:
        return connection.execute(
            sa.select(sa.func.count()).select_from(table).where(table.c.id == reservation.id)
        ).scalar_one()


def _age(db_engine: sa.Engine, reservation, minutes: int) -> None:
    from app.models.budget import LLMBudgetReservation

    table = LLMBudgetReservation.__table__
    with db_engine.begin() as connection:
        connection.execute(
            sa.update(table)
            .where(table.c.id == reservation.id)
            .values(created_at=sa.func.now() - sa.text(f"interval '{minutes} minutes'"))
        )


def test_a_reservation_is_a_row_until_it_is_settled(db_engine: sa.Engine) -> None:
    limit = ledger_with(db_engine)
    reservation = limit.reserve(purpose="flow", max_output_tokens=1_000, project_id=None, run=None)
    assert reservation is not None and reservation.id is not None
    assert _held(db_engine, reservation) == 1

    limit.record(reservation, input_tokens=10, output_tokens=20)
    assert _held(db_engine, reservation) == 0
    assert limit.totals().cost_inr_reserved == 0


def test_settling_twice_does_not_release_twice(db_engine: sa.Engine) -> None:
    limit = ledger_with(db_engine)
    first = limit.reserve(purpose="flow", max_output_tokens=1_000, project_id=None, run=None)
    second = limit.reserve(purpose="flow", max_output_tokens=1_000, project_id=None, run=None)
    assert first is not None and second is not None

    limit.record(first, usage_known=False, billable=False)
    limit.record(first, usage_known=False, billable=False)  # a duplicate

    totals = limit.totals()
    assert totals.cost_inr_reserved == second.reserved_inr, "the other call's claim is intact"
    assert totals.output_tokens_reserved == 1_000


def test_an_unknown_outcome_is_kept_then_charged_by_the_sweeper(db_engine: sa.Engine) -> None:
    from datetime import timedelta

    limit = ledger_with(db_engine)
    reservation = limit.reserve(purpose="flow", max_output_tokens=1_000, project_id=None, run=None)
    assert reservation is not None
    limit.record(reservation, usage_known=False, billable=True)  # a timeout
    assert limit.totals().cost_inr_reserved == reservation.reserved_inr, "failing closed"

    # Not stale yet: the sweeper leaves it alone.
    assert limit.sweep_stale(older_than=timedelta(minutes=60)).settled == 0

    _age(db_engine, reservation, 90)
    result = limit.sweep_stale(older_than=timedelta(minutes=60), action="charge")
    assert result.settled >= 1
    totals = limit.totals()
    assert totals.cost_inr_reserved == 0
    assert totals.cost_inr == reservation.reserved_inr, "the worst case is now spent"
    assert _held(db_engine, reservation) == 0

    # A late record finds it gone and does nothing.
    limit.record(reservation, input_tokens=1, output_tokens=1)
    assert limit.totals().cost_inr == reservation.reserved_inr


def test_a_call_that_may_still_be_running_is_not_swept(db_engine: sa.Engine) -> None:
    """An `open` reservation younger than the longest call keeps its claim."""
    from datetime import timedelta

    limit = ledger_with(db_engine)
    live = limit.reserve(purpose="flow", max_output_tokens=1_000, project_id=None, run=None)
    kept = limit.reserve(purpose="flow", max_output_tokens=1_000, project_id=None, run=None)
    assert live is not None and kept is not None
    limit.record(kept, usage_known=False, billable=True)  # the call is over
    ceiling_minutes = int(limit.in_flight_ceiling().total_seconds() // 60)
    _age(db_engine, live, ceiling_minutes - 1)
    _age(db_engine, kept, ceiling_minutes - 1)

    result = limit.sweep_stale(older_than=timedelta(minutes=1), action="release")
    assert result.settled == 1
    assert _held(db_engine, live) == 1, "its record is still coming"
    assert _held(db_engine, kept) == 0

    # It finishes: its real usage is charged, not lost to the sweeper.
    limit.record(live, input_tokens=10, output_tokens=10)
    assert limit.totals().cost_inr > 0


def test_the_sweeper_can_release_instead(db_engine: sa.Engine) -> None:
    from datetime import timedelta

    limit = ledger_with(db_engine)
    reservation = limit.reserve(purpose="flow", max_output_tokens=1_000, project_id=None, run=None)
    assert reservation is not None
    _age(db_engine, reservation, 90)  # a process that died mid-call

    limit.sweep_stale(older_than=timedelta(minutes=60), action="release")
    totals = limit.totals()
    assert (totals.cost_inr_reserved, totals.cost_inr) == (0, 0)
    assert totals.output_tokens_reserved == 0


def test_recompute_reserved_matches_the_rows(db_engine: sa.Engine) -> None:
    from app.models.budget import LLMBudgetLedger

    limit = ledger_with(db_engine)
    reservation = limit.reserve(purpose="flow", max_output_tokens=1_000, project_id=None, run=None)
    assert reservation is not None
    table = LLMBudgetLedger.__table__
    with db_engine.begin() as connection:  # an orphaned pre-upgrade total
        connection.execute(
            sa.update(table)
            .where(table.c.scope == limit.scope)
            .values(cost_inr_reserved=table.c.cost_inr_reserved + 5)
        )

    assert limit.recompute_reserved() >= 1
    assert limit.totals().cost_inr_reserved == reservation.reserved_inr


# --- R-10: each model is priced at its own rates ---------------------------------


def test_a_listed_model_is_reserved_and_charged_at_its_own_rates(db_engine: sa.Engine) -> None:
    limit = ledger_with(
        db_engine,
        llm_model_prices={"big-model": {"input": 5, "output": 25}},
    )
    cheap = limit.reserve(
        purpose="flow", max_output_tokens=1_000, project_id=None, run=None, model="other"
    )
    dear = limit.reserve(
        purpose="flow", max_output_tokens=1_000, project_id=None, run=None, model="big-model"
    )
    assert cheap is not None and dear is not None
    # 1,000 output tokens: $3/M on the card, $25/M for the listed model, at 100 INR/USD.
    assert cheap.reserved_inr == Decimal("0.300000")
    assert dear.reserved_inr == Decimal("2.500000")

    limit.record(dear, input_tokens=0, output_tokens=100)
    limit.record(cheap, usage_known=False, billable=False)
    assert limit.totals().cost_inr == Decimal("0.250000"), "reconciled at the same rates"


def test_an_enforced_budget_starts_when_every_model_has_its_own_rates() -> None:
    settings = Settings(
        _env_file=None,
        app_env="production",
        llm_provider="anthropic",
        llm_budget_enforced=True,
        llm_price_card_provider="gemini",
        llm_model_flow="m1",
        llm_model_tests="m2",
        llm_model_prices={"m1": {"input": 5, "output": 25}, "m2": {"input": 1, "output": 5}},
        auth_tokens={"ci": "0" * 64},
    )
    assert settings.default_model() == "m1"


# --- R-11: the input estimate -------------------------------------------------------


def test_dense_scripts_are_estimated_at_about_a_token_per_character() -> None:
    from app.llm.pricing import estimate_text_tokens

    hindi = "उपयोगकर्ता लॉग इन करता है" * 10
    latin = "x" * len(hindi)
    assert estimate_text_tokens(hindi, chars_per_token=3.0) > 2 * estimate_text_tokens(
        latin, chars_per_token=3.0
    )


def test_a_long_recording_reserves_for_its_length() -> None:
    import io
    import wave

    from app.transcription.gemini import _audio_input_estimate

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(1)
        writer.setframerate(8000)
        writer.writeframes(b"\x80" * 8000 * 600)  # ten minutes
    assert _audio_input_estimate(buffer.getvalue(), "audio/wav", floor=100) == 600 * 32
    assert _audio_input_estimate(buffer.getvalue(), "audio/wav", floor=50_000) == 50_000


def test_a_compressed_recording_reserves_from_an_upper_bound() -> None:
    """An hour at 64 kbit/s is reserved as at least an hour, never twelve minutes."""
    from app.transcription.gemini import _audio_input_estimate

    hour_at_64k = b"\x00" * (64_000 // 8 * 3600)
    assert _audio_input_estimate(hour_at_64k, "audio/mpeg", floor=1) >= 3600 * 32
    # Bounded by the longest audio the provider accepts.
    huge = b"\x00" * (200 * 1024 * 1024)
    assert _audio_input_estimate(huge, "audio/mpeg", floor=1) <= int(9.5 * 3600 * 32) + 1


def test_the_tests_model_follows_the_provider() -> None:
    def make(**kw):
        return Settings(_env_file=None, **kw)

    assert make(llm_provider="gemini", gemini_model_tests="g-t").tests_model() == "g-t"
    assert make(llm_provider="anthropic", llm_model_tests="a-t").tests_model() == "a-t"
    assert make(llm_provider="openrouter", openrouter_model_flow="v/f").tests_model() == "v/f", (
        "OpenRouter's tests model is optional and falls back to the flow model"
    )
    assert make(llm_provider="offline-fake").tests_model() is None


def test_audio_on_another_provider_s_price_card_needs_its_own_rates() -> None:
    import pytest
    from pydantic import ValidationError

    base = {
        "_env_file": None,
        "app_env": "production",
        "llm_provider": "anthropic",
        "llm_budget_enforced": True,
        "llm_price_card_provider": "anthropic",
        "gemini_api_key": "__SECRET__",
        "auth_tokens": {"ci": "0" * 64},
    }
    with pytest.raises(ValidationError, match="transcription"):
        Settings(**base)
    model = Settings(_env_file=None).gemini_model_transcription
    Settings(**base, llm_model_prices={model: {"input": 1, "output": 2, "audio_input": 3}})
    # No Gemini credentials: nothing is transcribed, so nothing to price.
    Settings(**{k: v for k, v in base.items() if k != "gemini_api_key"})


def test_a_record_and_a_sweep_on_one_reservation_do_not_deadlock(
    db_engine: sa.Engine, caplog: pytest.LogCaptureFixture
) -> None:
    """The sweeper holds the reservation row, then takes the ledger rows. A
    `record` arriving between those steps must wait on the reservation row
    without holding a ledger row, or the two would deadlock."""
    import threading

    from app.models.budget import LLMBudgetLedger, LLMBudgetReservation

    limit = ledger_with(db_engine)
    reservation = limit.reserve(purpose="flow", max_output_tokens=1_000, project_id=None, run=None)
    assert reservation is not None
    reservations = LLMBudgetReservation.__table__
    ledger = LLMBudgetLedger.__table__

    with db_engine.connect() as sweeper:
        transaction = sweeper.begin()
        sweeper.execute(sa.text("SET LOCAL lock_timeout = '3s'"))
        # Step 1 of a sweep: the reservation row.
        sweeper.execute(
            sa.select(reservations.c.id)
            .where(reservations.c.id == reservation.id)
            .with_for_update()
        )
        recorder = threading.Thread(
            target=limit.record, args=(reservation,), kwargs={"input_tokens": 1, "output_tokens": 1}
        )
        recorder.start()
        recorder.join(timeout=0.5)
        assert recorder.is_alive(), "the record waits on the reservation row"
        # Step 2: the ledger rows. Times out (lock_timeout) if `record` holds one.
        sweeper.execute(
            sa.select(ledger.c.scope)
            .where(ledger.c.scope.in_(reservation.claimed_scopes))
            .order_by(ledger.c.scope)
            .with_for_update()
        )
        sweeper.execute(sa.delete(reservations).where(reservations.c.id == reservation.id))
        transaction.commit()
    recorder.join(timeout=10)
    assert not recorder.is_alive()
    # The sweep settled it (here: deleted without charging); the late record
    # found it gone and changed nothing.
    assert _held(db_engine, reservation) == 0
    assert limit.totals().cost_inr == 0
    # A deadlock is resolved by Postgres aborting one side; `record` swallows
    # that with a warning, so its absence is what shows there was none.
    assert not [r for r in caplog.records if "could not reconcile" in r.getMessage()]
