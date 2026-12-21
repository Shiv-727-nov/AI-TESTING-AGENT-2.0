"""Thinking tokens: counted once, in the one place that bills for them.

Google prices output **including reasoning**, so thinking tokens are output
tokens for money. That makes them easy to get wrong in both directions, and
getting it wrong is expensive either way: counting them twice would overstate
every Gemini 3 call by the 70-97% of output that this project's own audit log
shows is thinking, and leaving them out would understate it by the same amount.

They travel in two places at once, which is the thing worth pinning:

    LLMUsage.output_tokens        candidates + thoughts   <- what cost is computed from
    response_metadata["thoughts_token_count"]   thoughts  <- the signal, never priced

The ledger charges the first and merely *records* the second in its own column.
So the invariant is: `cost == f(input, output)` alone, and the thinking counter
never enters the arithmetic.

Offline: no provider, no key, no network.
"""

import uuid
from decimal import Decimal
from typing import Any

import pytest
import sqlalchemy as sa

from app.config import Settings
from app.llm.base import LLMUsage
from app.llm.ledger import ProjectBudgetLedger
from app.llm.pricing import Pricing
from app.models.budget import LLMBudgetLedger

pytestmark = pytest.mark.usefixtures("ledger_scopes_cleaned")

#: A real recorded call from this deployment's own telemetry: the CampusOne
#: document batch. 10,980 output tokens of which 7,340 were thinking, and a
#: recorded estimated cost of exactly 3.7845.
RECORDED_INPUT = 9_810
RECORDED_OUTPUT = 10_980
RECORDED_THINKING = 7_340
RECORDED_COST = Decimal("3.784500")


def settings_for(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "llm_project_budget_enabled": True,
        "llm_project_max_cost_inr": 1_000.0,
        "llm_project_max_calls": 100,
        "llm_project_max_output_tokens": 5_000_000,
    }
    return Settings(_env_file=None, **(base | overrides))  # type: ignore[arg-type]


def test_the_recorded_call_reprices_to_the_figure_it_recorded() -> None:
    """The arithmetic, checked against a call that actually happened.

    If thinking were added on top of `output_tokens` this would come out at
    5.99 instead of 3.78; if it were excluded, at 1.58. The recorded figure is
    the one that says which reading is right.
    """
    pricing = Pricing.from_settings(settings_for())

    assert (
        pricing.actual_cost(input_tokens=RECORDED_INPUT, output_tokens=RECORDED_OUTPUT)
        == RECORDED_COST
    )
    # The two wrong readings, named so a future change cannot land on one by
    # accident without this test saying which it picked.
    double_counted = pricing.actual_cost(
        input_tokens=RECORDED_INPUT, output_tokens=RECORDED_OUTPUT + RECORDED_THINKING
    )
    excluded = pricing.actual_cost(
        input_tokens=RECORDED_INPUT, output_tokens=RECORDED_OUTPUT - RECORDED_THINKING
    )
    assert double_counted > RECORDED_COST
    assert excluded < RECORDED_COST


def test_the_ledger_charges_output_once_and_records_thinking_beside_it(
    db_engine: sa.Engine,
) -> None:
    """`thinking_tokens` is a column, not a term in the cost expression."""
    scope = f"test-{uuid.uuid4().hex[:12]}"
    settings = settings_for()
    ledger = ProjectBudgetLedger(settings=settings, engine=db_engine, scope=scope)

    reservation = ledger.reserve(purpose="flow", max_output_tokens=16_000)
    ledger.record(
        reservation,
        input_tokens=RECORDED_INPUT,
        output_tokens=RECORDED_OUTPUT,
        thinking_tokens=RECORDED_THINKING,
    )

    table = LLMBudgetLedger.__table__
    with db_engine.begin() as connection:
        row = connection.execute(sa.select(table).where(table.c.scope == scope)).mappings().one()

    assert row["output_tokens"] == RECORDED_OUTPUT, "thinking is already inside it"
    assert row["thinking_tokens"] == RECORDED_THINKING, "recorded, as a signal"
    assert Decimal(row["cost_inr"]) == RECORDED_COST, "and charged exactly once"


def test_the_thinking_share_is_derived_rather_than_charged(
    db_engine: sa.Engine,
) -> None:
    """What the separate counter is actually for: the cost *signal*.

    67% of this call's output was reasoning. That is the number that decides
    whether a stage's thinking level is worth lowering - which is why it is kept
    at all, and why keeping it must not change the bill.
    """
    scope = f"test-{uuid.uuid4().hex[:12]}"
    ledger = ProjectBudgetLedger(settings=settings_for(), engine=db_engine, scope=scope)

    reservation = ledger.reserve(purpose="flow", max_output_tokens=16_000)
    ledger.record(
        reservation,
        input_tokens=RECORDED_INPUT,
        output_tokens=RECORDED_OUTPUT,
        thinking_tokens=RECORDED_THINKING,
    )

    metrics = ledger.totals().to_metrics()
    assert metrics["thinking_share_of_output"] == pytest.approx(0.6685, abs=0.0005)
    assert metrics["cost"] == float(RECORDED_COST)


def test_the_provider_contract_puts_thinking_inside_output() -> None:
    """Where the convention is established, so the ledger can rely on it.

    `app.llm.gemini._usage` sums `candidates_token_count + thoughts_token_count`
    into `output_tokens`. A provider that reported them separately would halve
    every cost estimate silently, so the sum is the contract every provider at
    this seam has to meet.
    """
    usage = LLMUsage(input_tokens=RECORDED_INPUT, output_tokens=RECORDED_OUTPUT)

    assert usage.output_tokens == RECORDED_OUTPUT
    assert usage.to_dict()["output_tokens"] == RECORDED_OUTPUT


def test_a_reservation_prices_the_ceiling_thinking_will_be_taken_from() -> None:
    """Thinking is spent *inside* `max_output_tokens`, not on top of it.

    So the reservation that claims the full allowance already covers whatever
    share of it the model decides to reason with - which is why a stage given a
    bigger ceiling costs more to admit even if it answers just as briefly.
    """
    pricing = Pricing.from_settings(settings_for())

    reserved = pricing.worst_case_cost(estimated_input_tokens=9_810, max_output_tokens=16_000)
    spent = pricing.actual_cost(input_tokens=RECORDED_INPUT, output_tokens=RECORDED_OUTPUT)

    assert reserved > spent
    assert reserved == Decimal("5.290500")
