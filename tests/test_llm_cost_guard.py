"""The money ceiling: ₹400 of a ₹500 project total, enforced before every call.

Token and call envelopes bound *usage*. Only a price turns them into a promise
about rupees, and the arithmetic says the envelopes alone were never that
promise: at ₹300 per million output tokens the old 3,000,000-token ceiling was
₹900, more than twice the whole budget, so it could not bind and enforced
nothing.

Verified rates, Gemini 3 Flash Preview (Global Standard), USD per 1M tokens:

    text/image/video input   $0.50   ->  ₹50  at ₹100/USD
    audio input              $1.00   ->  ₹100
    output INCLUDING reasoning $3.00 ->  ₹300

The last line is the one that is easy to get wrong: Google prices output
including reasoning, and this project's own audit log shows thinking is 70-97% of
output on Gemini 3, so pricing content only would understate nearly every call.

No provider is called and no key is read. Each test meters its own ledger scope
against the test database, because the application ledger writes on its own
engine — the development database — and the suite must not spend the real budget.
"""

import json
import threading
import uuid
from decimal import Decimal
from typing import Any

import pytest
import sqlalchemy as sa
from pydantic import BaseModel

from app.config import Settings
from app.core.errors import BudgetExceededError, LLMError
from app.llm.budgeted import BudgetedProvider
from app.llm.ledger import ProjectBudgetLedger
from app.llm.pricing import InputModality, Pricing, estimate_text_tokens
from tests.fakes import FakeProvider

#: Every ledger row these tests commit is removed again afterwards. The ledger
#: writes on its own connection and commits by design, so `db_session`'s
#: rollback cannot reach the rows; without this each test left one behind for
#: good. See `ledger_scopes_cleaned` in `tests/conftest.py`.
pytestmark = pytest.mark.usefixtures("ledger_scopes_cleaned")

#: The rates as money per single token, derived once so a test asserts against
#: the published figures rather than against the implementation's own output.
INR_PER_TEXT_INPUT_TOKEN = Decimal("0.50") * 100 / 1_000_000
INR_PER_AUDIO_INPUT_TOKEN = Decimal("1.00") * 100 / 1_000_000
INR_PER_OUTPUT_TOKEN = Decimal("3.00") * 100 / 1_000_000


class Reply(BaseModel):
    value: str


def _schema_inr(prompt_chars: int) -> Decimal:
    """What `Reply`'s JSON schema adds to a reservation (R-11: it is sent as input)."""
    schema_chars = len(json.dumps(Reply.model_json_schema(), separators=(",", ":")))
    with_schema = -(-(prompt_chars + schema_chars) // 3)
    without = -(-prompt_chars // 3)
    return Decimal(with_schema - without) * INR_PER_TEXT_INPUT_TOKEN


def cost_settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "llm_project_budget_enabled": True,
        # Enforcement is a separate switch now and is OFF by default - a
        # deliberate development decision (see `Settings.llm_budget_enforced`):
        # the ledger keeps measuring, nothing refuses. Every test in this module
        # exists to prove that a ceiling *does* refuse, so enforcement is turned
        # on here explicitly. `tests/test_llm_budget_levels.py` holds the tests
        # for the off state.
        "llm_budget_enforced": True,
        "llm_project_max_cost_inr": 400.0,
        # Deliberately out of the way, so a refusal in these tests is always the
        # money ceiling unless a test says otherwise.
        "llm_project_max_calls": 10**6,
        "llm_project_max_output_tokens": 10**9,
        "llm_max_output_tokens": 10_000,
        "llm_estimated_chars_per_token": 3.0,
        "llm_audio_estimated_input_tokens": 150_000,
    }
    return Settings(_env_file=None, **(base | overrides))  # type: ignore[arg-type]


def ledger_with(db_engine: sa.Engine, **overrides: Any) -> ProjectBudgetLedger:
    return ProjectBudgetLedger(
        settings=cost_settings(**overrides),
        engine=db_engine,
        scope=f"cost-{uuid.uuid4().hex[:12]}",
    )


# --- the rates themselves ----------------------------------------------------------


def test_the_rates_match_the_published_price_list() -> None:
    pricing = Pricing.from_settings(cost_settings())

    assert pricing.input_rate(InputModality.TEXT) == INR_PER_TEXT_INPUT_TOKEN
    assert pricing.input_rate(InputModality.AUDIO) == INR_PER_AUDIO_INPUT_TOKEN
    assert pricing.output_rate == INR_PER_OUTPUT_TOKEN
    assert pricing.currency == "INR"


def test_a_million_output_tokens_costs_three_hundred_rupees() -> None:
    """The figure the whole budget turns on."""
    pricing = Pricing.from_settings(cost_settings())
    assert pricing.actual_cost(output_tokens=1_000_000) == Decimal("300.000000")


def test_output_pricing_covers_reasoning() -> None:
    """Thinking is billed as output, so it must not be priced separately or free.

    Callers pass thinking inside `output_tokens`; this pins that 100,000 output
    tokens cost the same whether 0 or 76,000 of them were reasoning, which is
    what "output including reasoning" means.
    """
    pricing = Pricing.from_settings(cost_settings())

    assert pricing.actual_cost(output_tokens=100_000) == Decimal("30.000000")
    # The real run's ratio: 76% thinking, already inside the same total.
    assert pricing.actual_cost(output_tokens=100_000) == pricing.actual_cost(
        output_tokens=24_000 + 76_000
    )


def test_audio_input_costs_twice_text_input() -> None:
    pricing = Pricing.from_settings(cost_settings())

    text = pricing.actual_cost(input_tokens=1_000_000, modality=InputModality.TEXT)
    audio = pricing.actual_cost(input_tokens=1_000_000, modality=InputModality.AUDIO)

    assert text == Decimal("50.000000")
    assert audio == Decimal("100.000000")


def test_a_reservation_rounds_up_and_an_actual_cost_rounds_to_nearest() -> None:
    """A ceiling must never be crossed by a rounding artefact.

    Reserving rounds up, so the hold is always at least the true cost.
    Reconciliation rounds to nearest, because it records a fact and systematically
    rounding every call upward would drift the ledger away from the invoice.
    """
    pricing = Pricing.from_settings(cost_settings())

    assert pricing.worst_case_cost(estimated_input_tokens=1, max_output_tokens=0) == Decimal(
        "0.000050"
    )
    assert pricing.cost(input_tokens=1) >= pricing.actual_cost(input_tokens=1)


def test_the_input_estimate_over_counts_rather_than_under_counts() -> None:
    """Admission control must err toward refusing, not toward admitting."""
    # 300 characters at 3 chars/token is 100 tokens; a real tokenizer would
    # usually yield fewer, so the hold is generous.
    assert estimate_text_tokens("x" * 300, chars_per_token=3.0) == 100
    assert estimate_text_tokens("x", chars_per_token=3.0) == 1, "never rounds to zero"
    assert estimate_text_tokens("", chars_per_token=3.0) == 0


# --- what a call reserves ----------------------------------------------------------


def test_a_text_call_reserves_the_correct_inr(db_engine: sa.Engine) -> None:
    """Worst case = estimated input x text rate + output ceiling x output rate."""
    ledger = ledger_with(db_engine)
    prompt = "x" * 3_000  # 1,000 estimated input tokens at 3 chars/token
    metered = BudgetedProvider(FakeProvider.always(LLMError("stop")), ledger)

    with pytest.raises(LLMError):
        metered.generate_structured(
            schema=Reply, prompt=prompt, purpose="flow", max_output_tokens=10_000
        )

    expected = Decimal(1_000) * INR_PER_TEXT_INPUT_TOKEN + Decimal(10_000) * INR_PER_OUTPUT_TOKEN
    assert expected == Decimal("3.050000")
    expected += _schema_inr(3_000)
    # The failure reported no usage and no status, so the hold stands in full —
    # which is exactly what makes it observable here.
    assert ledger.totals().cost_inr_reserved == expected


def test_an_audio_call_reserves_at_the_audio_rate(db_engine: sa.Engine) -> None:
    """Voice is dearer per input token and must be held as such."""
    from app.transcription.gemini import GeminiTranscriber
    from app.transcription.models import LanguageHint
    from tests.test_transcription import FakeClient, FakeResponse, payload

    ledger = ledger_with(db_engine)
    spoken = FakeResponse(payload([{"index": 0, "text": "Hello.", "start_time": 0.0}]))
    transcriber = GeminiTranscriber(
        settings=cost_settings(gemini_api_key="k"),
        client=FakeClient(spoken),
        ledger=ledger,
    )

    transcriber.transcribe(audio=b"bytes", media_type="audio/mpeg", language_hint=LanguageHint.AUTO)

    # Reconciled to the fake's real usage: 900 audio input + 450 output.
    expected = Decimal(900) * INR_PER_AUDIO_INPUT_TOKEN + Decimal(450) * INR_PER_OUTPUT_TOKEN
    assert ledger.totals().cost_inr == expected
    assert ledger.totals().cost_inr_reserved == 0


def test_the_audio_reservation_uses_the_audio_rate_not_the_text_rate(
    db_engine: sa.Engine,
) -> None:
    """Pinned directly on the ledger, so the modality cannot be lost in wiring."""
    ledger = ledger_with(db_engine)

    reservation = ledger.reserve(
        purpose="audio_transcription",
        max_output_tokens=16_000,
        estimated_input_tokens=150_000,
        modality=InputModality.AUDIO,
    )

    assert reservation is not None
    expected = Decimal(150_000) * INR_PER_AUDIO_INPUT_TOKEN + Decimal(16_000) * INR_PER_OUTPUT_TOKEN
    assert expected == Decimal("19.800000")
    assert reservation.reserved_inr == expected
    assert reservation.modality is InputModality.AUDIO


# --- refusal happens before the provider ------------------------------------------


def test_a_call_whose_estimate_exceeds_the_remaining_budget_is_refused(
    db_engine: sa.Engine,
) -> None:
    """Refused on money, before the provider is touched."""
    ledger = ledger_with(db_engine, llm_project_max_cost_inr=3.0)
    provider = FakeProvider.always({"value": "x"})
    metered = BudgetedProvider(provider, ledger)

    # 10,000 output tokens alone is ₹3.00, and the input estimate pushes it over.
    with pytest.raises(BudgetExceededError) as exc:
        metered.generate_structured(
            schema=Reply, prompt="x" * 3_000, purpose="flow", max_output_tokens=10_000
        )

    assert provider.calls == [], "the provider never saw the refused call"
    assert exc.value.details["limit"] == "cost_inr"
    assert exc.value.details["cost_allowed"] == 3.0
    assert exc.value.details["refused_estimated_cost"] == pytest.approx(
        3.05 + float(_schema_inr(3_000))
    )
    assert exc.value.details["refused_purpose"] == "flow"


def test_the_money_ceiling_binds_before_the_token_envelope(
    db_engine: sa.Engine,
) -> None:
    """Which is why the 3,000,000-token envelope was dead weight.

    With the real ₹400 ceiling and the real rates, money runs out at 1,333,333
    output tokens — so a token envelope above that can never be what refuses a
    call.
    """
    ledger = ledger_with(db_engine, llm_project_max_output_tokens=3_000_000)

    # Spend the whole budget in one 1,333,334-token hold.
    with pytest.raises(BudgetExceededError) as exc:
        ledger.reserve(purpose="flow", max_output_tokens=1_333_334)

    assert exc.value.details["limit"] == "cost_inr", "money, not tokens"


def test_the_budget_is_refused_at_the_boundary_not_near_it(
    db_engine: sa.Engine,
) -> None:
    """Exact arithmetic: ₹3.00 admits a ₹3.00 call and refuses the next paisa."""
    ledger = ledger_with(db_engine, llm_project_max_cost_inr=3.0)

    # Exactly ₹3.00: 10,000 output tokens, no input.
    assert ledger.reserve(purpose="flow", max_output_tokens=10_000) is not None
    with pytest.raises(BudgetExceededError):
        ledger.reserve(purpose="flow", max_output_tokens=1)


# --- reconciliation ----------------------------------------------------------------


def test_a_successful_call_is_charged_its_real_cost(db_engine: sa.Engine) -> None:
    """The hold is released and replaced by what the provider actually reported."""
    ledger = ledger_with(db_engine)
    metered = BudgetedProvider(FakeProvider.always({"value": "x"}), ledger)

    metered.generate_structured(
        schema=Reply, prompt="x" * 3_000, purpose="flow", max_output_tokens=10_000
    )

    # FakeProvider reports 1,200 input / 850 output with 64 cached.
    expected = Decimal(1_200) * INR_PER_TEXT_INPUT_TOKEN + Decimal(850) * INR_PER_OUTPUT_TOKEN
    totals = ledger.totals()
    assert totals.cost_inr == expected
    assert totals.cost_inr_reserved == 0, "the worst-case hold was released"
    assert totals.cost_remaining == Decimal(400) - expected


def test_a_200_the_application_rejects_still_costs_money(db_engine: sa.Engine) -> None:
    """Requirement: a successful response we then refuse was generated and billed.

    A truncation is the expensive case — a full ceiling of output, including
    thinking — and it must be charged, not released.
    """
    ledger = ledger_with(db_engine)
    truncated = LLMError(
        "provider response hit max_tokens before completing the output",
        details={
            "stop_reason": "MAX_TOKENS",
            "usage": {"input_tokens": 2_324, "output_tokens": 16_000},
            "thoughts_token_count": 14_340,
        },
    )
    metered = BudgetedProvider(FakeProvider.always(truncated), ledger)

    with pytest.raises(LLMError, match="hit max_tokens"):
        metered.generate_structured(schema=Reply, prompt="p", purpose="flow")

    expected = Decimal(2_324) * INR_PER_TEXT_INPUT_TOKEN + Decimal(16_000) * INR_PER_OUTPUT_TOKEN
    assert expected == Decimal("4.916200")
    totals = ledger.totals()
    assert totals.cost_inr == expected
    assert totals.thinking_tokens == 14_340
    assert totals.cost_inr_reserved == 0


def test_a_schema_rejection_is_charged_too(db_engine: sa.Engine) -> None:
    """Same principle: the model answered, we rejected the answer, Google charged."""
    ledger = ledger_with(db_engine)
    metered = BudgetedProvider(FakeProvider.always({"wrong": "shape"}), ledger)

    with pytest.raises(LLMError):
        metered.generate_structured(schema=Reply, prompt="p", purpose="flow")

    # FakeProvider's own LLMError carries no usage, so the hold stands rather
    # than being released speculatively — the conservative branch.
    assert ledger.totals().cost_inr_reserved > 0


@pytest.mark.parametrize("status_code", [400, 401, 403, 404, 429, 500, 503])
def test_a_provider_rejection_releases_its_hold_and_costs_nothing(
    db_engine: sa.Engine, status_code: int
) -> None:
    """Google does not charge for a 4xx/5xx: nothing was generated."""
    ledger = ledger_with(db_engine)
    rejected = LLMError(
        "provider rejected the request",
        details={"provider": "fake", "status_code": status_code},
    )
    metered = BudgetedProvider(FakeProvider.always(rejected), ledger)

    with pytest.raises(LLMError):
        metered.generate_structured(schema=Reply, prompt="p", purpose="flow")

    totals = ledger.totals()
    assert totals.cost_inr == 0, "no tokens were produced, so nothing is charged"
    assert totals.cost_inr_reserved == 0, "and the hold is released"
    assert totals.calls_made == 1, "the attempt is still counted"


def test_an_unknown_outcome_fails_closed(db_engine: sa.Engine) -> None:
    """No usage and no status: the call may have been served and charged.

    Releasing speculatively would let a run of timeouts reclaim budget it cannot
    prove it did not spend, so the hold stands.
    """
    ledger = ledger_with(db_engine)
    timeout = LLMError("provider request timed out", details={"provider": "fake"})
    metered = BudgetedProvider(FakeProvider.always(timeout), ledger)

    with pytest.raises(LLMError, match="timed out"):
        metered.generate_structured(schema=Reply, prompt="p", purpose="flow")

    assert ledger.totals().cost_inr_reserved > 0, "the hold is kept"
    assert ledger.totals().cost_committed > 0


# --- one pool, every modality ------------------------------------------------------


def test_transcript_audio_and_test_generation_draw_on_one_rupee_pool(
    db_engine: sa.Engine,
) -> None:
    """₹500 is a project total, so the three must exhaust it together."""
    ledger = ledger_with(db_engine, llm_project_max_cost_inr=10.0)

    # ₹3.00 each: 10,000 output tokens, no input estimate.
    for purpose in ("flow_transcript_extract", "audio_transcription", "test_generation"):
        assert ledger.reserve(purpose=purpose, max_output_tokens=10_000) is not None

    assert ledger.totals().cost_committed == Decimal("9.000000")
    assert ledger.totals().cost_remaining == Decimal("1.000000")
    with pytest.raises(BudgetExceededError) as exc:
        ledger.reserve(purpose="flow_transcript_reconstruct", max_output_tokens=10_000)
    assert exc.value.details["limit"] == "cost_inr"


def test_audio_can_exhaust_the_budget_the_transcript_path_needs(
    db_engine: sa.Engine,
) -> None:
    """No modality has a reserved share; the ledger is what says what is left."""
    ledger = ledger_with(db_engine, llm_project_max_cost_inr=20.0)

    ledger.reserve(
        purpose="audio_transcription",
        max_output_tokens=16_000,
        estimated_input_tokens=150_000,
        modality=InputModality.AUDIO,
    )

    assert ledger.totals().cost_remaining == Decimal("0.200000")
    with pytest.raises(BudgetExceededError):
        ledger.reserve(purpose="flow_transcript_extract", max_output_tokens=10_000)


# --- retries and repairs ------------------------------------------------------------


def test_a_repair_reserves_its_own_cost(db_engine: sa.Engine) -> None:
    """A repair is another generation, so it makes its own reservation and pays.

    Two attempts, two reservations, two entries in `calls_made`. The failed 400
    costs nothing — Google does not charge for it — but it does not buy the repair
    a free pass either.
    """
    ledger = ledger_with(db_engine)
    failed = LLMError("unusable", details={"status_code": 400})
    provider = FakeProvider(failed, {"value": "fixed"})
    metered = BudgetedProvider(provider, ledger)

    with pytest.raises(LLMError):
        metered.generate_structured(
            schema=Reply, prompt="p", purpose="flow", max_output_tokens=10_000
        )
    after_rejection = ledger.totals()
    assert after_rejection.calls_made == 1
    assert after_rejection.cost_inr == 0, "a 4xx is not billed"
    assert after_rejection.cost_inr_reserved == 0, "and its hold was released"

    metered.generate_structured(
        schema=Reply, prompt="p", purpose="flow_repair", max_output_tokens=10_000
    )

    after_repair = ledger.totals()
    assert after_repair.calls_made == 2, "the repair reserved separately"
    assert after_repair.cost_inr > 0, "and was charged its own real usage"


def test_a_repair_is_refused_when_the_budget_cannot_cover_one_more_call(
    db_engine: sa.Engine,
) -> None:
    """The ceiling applies to the repair exactly as to the first attempt.

    ₹3.00 admits one 10,000-token call. Once its real cost is charged, a second
    call's ₹3.00 worst case no longer fits, so the repair is refused before the
    provider is reached.
    """
    ledger = ledger_with(db_engine, llm_project_max_cost_inr=3.0 + float(_schema_inr(0)))
    provider = FakeProvider.always({"value": "x"})
    metered = BudgetedProvider(provider, ledger)

    metered.generate_structured(schema=Reply, prompt="", purpose="flow", max_output_tokens=10_000)
    assert ledger.totals().cost_inr > 0

    with pytest.raises(BudgetExceededError) as exc:
        metered.generate_structured(
            schema=Reply, prompt="", purpose="flow_repair", max_output_tokens=10_000
        )

    assert exc.value.details["limit"] == "cost_inr"
    assert len(provider.calls) == 1, "the repair never reached the provider"


def test_a_retry_cannot_reuse_a_spent_hold(db_engine: sa.Engine) -> None:
    """Each attempt reserves separately; a hold is never shared."""
    ledger = ledger_with(db_engine)

    first = ledger.reserve(purpose="flow", max_output_tokens=10_000)
    second = ledger.reserve(purpose="flow_repair", max_output_tokens=10_000)

    assert first is not None and second is not None
    assert ledger.totals().cost_inr_reserved == Decimal("6.000000")
    assert ledger.totals().calls_made == 2


# --- concurrency -------------------------------------------------------------------


def test_concurrent_reservations_cannot_exceed_the_inr_ceiling(
    db_engine: sa.Engine,
) -> None:
    """The money check and the claim are one locked UPDATE, so they cannot race.

    Ten threads each want ₹3.00 against a ₹10.00 ceiling: exactly three may win,
    and the committed total must never exceed the ceiling.
    """
    ledger = ledger_with(db_engine, llm_project_max_cost_inr=10.0)
    admitted: list[bool] = []
    lock = threading.Lock()
    start = threading.Barrier(10)

    def attempt() -> None:
        start.wait()
        try:
            ledger.reserve(purpose="race", max_output_tokens=10_000)
            outcome = True
        except BudgetExceededError:
            outcome = False
        with lock:
            admitted.append(outcome)

    threads = [threading.Thread(target=attempt) for _ in range(10)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sum(admitted) == 3, f"three x INR 3.00 fits in INR 10.00, got {sum(admitted)}"
    totals = ledger.totals()
    assert totals.cost_committed == Decimal("9.000000")
    assert totals.cost_committed <= ledger.max_cost_inr, "the ceiling held"


def test_concurrent_mixed_modalities_share_the_ceiling(db_engine: sa.Engine) -> None:
    """Text and audio racing for the same rupees; neither gets a private share."""
    ledger = ledger_with(db_engine, llm_project_max_cost_inr=10.0)
    admitted: list[str] = []
    lock = threading.Lock()
    start = threading.Barrier(8)

    def attempt(index: int) -> None:
        audio = index % 2 == 0
        start.wait()
        try:
            ledger.reserve(
                purpose="audio" if audio else "text",
                max_output_tokens=10_000,
                estimated_input_tokens=10_000 if audio else 0,
                modality=InputModality.AUDIO if audio else InputModality.TEXT,
            )
            with lock:
                admitted.append("audio" if audio else "text")
        except BudgetExceededError:
            pass

    threads = [threading.Thread(target=attempt, args=(i,)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert ledger.totals().cost_committed <= ledger.max_cost_inr
    assert admitted, "some calls must be admitted"


# --- the walkthrough path ----------------------------------------------------------


def test_the_walkthrough_path_is_priced_but_its_request_is_unchanged(
    db_engine: sa.Engine,
) -> None:
    """The protected pipeline pays into the same pool and asks for the same thing.

    Metering is the only change: no per-purpose ceiling, no thinking level, and
    the request is byte-identical in those respects.
    """
    ledger = ledger_with(db_engine)
    provider = FakeProvider.always({"value": "x"})
    metered = BudgetedProvider(provider, ledger)

    metered.generate_structured(schema=Reply, prompt="p", purpose="flow_reconstruction_stage1")

    call = provider.calls[-1]
    assert call.max_output_tokens is None
    assert call.thinking_level is None
    assert ledger.totals().cost_inr > 0, "but it is charged"


def test_a_walkthrough_call_with_no_ceiling_reserves_the_configured_default(
    db_engine: sa.Engine,
) -> None:
    """Reserving nothing for an unbounded call would make the guard decorative."""
    ledger = ledger_with(db_engine)
    failing = LLMError("stop", details={"provider": "fake"})
    metered = BudgetedProvider(FakeProvider.always(failing), ledger)

    with pytest.raises(LLMError):
        metered.generate_structured(schema=Reply, prompt="p", purpose="flow_reconstruction_stage1")

    # `llm_max_output_tokens` is 10,000 here, so the hold is at least ₹3.00.
    assert ledger.totals().cost_inr_reserved >= Decimal("3.000000")
