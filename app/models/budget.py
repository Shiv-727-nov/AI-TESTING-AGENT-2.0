"""The project-wide LLM spend ledger (M3, cost control).

One row per budget scope, holding the cumulative counters every LLM call in the
project draws against. A table rather than process memory for three reasons, and
each one is a failure the per-run guard could not prevent:

* **It must be cumulative.** A per-run ceiling resets every request, so ten
  transcript runs are ten independent budgets and the project total is
  unbounded.
* **It must be shared across modalities and processes.** Transcript
  reconstruction, audio transcription and test generation are different code
  paths — and uvicorn may run several workers — so the only place they can agree
  on one number is storage.
* **It must survive a rolled-back run.** A reservation written through the
  caller's session would be erased by the rollback of the very run that spent
  the money, so `app.llm.ledger` writes here on its **own** connection and
  commits immediately.

There is deliberately no foreign key to a project or a run: this ledger outlives
both, and a reservation must not be deletable by cascading from either.
"""

import uuid
from datetime import datetime
from decimal import Decimal

import sqlalchemy as sa
from sqlalchemy.orm import Mapped, mapped_column

from app.db import Base
from app.models.mixins import TimestampMixin

#: The single scope every caller uses today. A column rather than a constant so
#: a later milestone can meter a tenant or an environment separately without a
#: migration, and so the row is addressable by name.
DEFAULT_BUDGET_SCOPE = "project"


class LLMBudgetLedger(TimestampMixin, Base):
    """Cumulative LLM spend for one budget scope.

    `scope` is the primary key, so the row is found without a lookup table and
    `INSERT ... ON CONFLICT DO NOTHING` is enough to create it.

    Counters are split into *spent* and *reserved* on purpose. A call reserves
    its worst-case output allowance before it is made and reconciles afterwards,
    so the guard refuses a call that *could* exceed the budget rather than
    reporting one that already has. `output_tokens_reserved` is therefore
    outstanding exposure, not history: it rises on reserve and falls on
    reconcile. A call that fails without reporting usage deliberately keeps its
    reservation, because an unknown outcome may well have been billed.
    """

    __tablename__ = "llm_budget_ledger"

    scope: Mapped[str] = mapped_column(sa.String(64), primary_key=True)

    #: Every provider call admitted, including repairs and retries.
    calls_made: Mapped[int] = mapped_column(sa.BigInteger, default=0, server_default="0")
    input_tokens: Mapped[int] = mapped_column(sa.BigInteger, default=0, server_default="0")
    #: Content plus thinking, because both bill as output.
    output_tokens: Mapped[int] = mapped_column(sa.BigInteger, default=0, server_default="0")
    #: The thinking share, tracked separately because it is the cost signal.
    thinking_tokens: Mapped[int] = mapped_column(sa.BigInteger, default=0, server_default="0")
    #: Worst-case output allowance held by calls still in flight.
    output_tokens_reserved: Mapped[int] = mapped_column(
        sa.BigInteger, default=0, server_default="0"
    )

    #: Money, which is what the budget is actually denominated in: a token
    #: envelope cannot guarantee a rupee figure, because 3,000,000 output tokens
    #: is ₹900 — more than the whole project has.
    #:
    #: `NUMERIC`, never a float: the ceiling comparison happens in SQL against
    #: these columns, and a budget check that depended on binary representation
    #: error would be the same mistake the source transcript itself warns about
    #: for monetary totals. 18 digits with 6 decimal places holds a fraction of a
    #: paisa per call and a total far beyond any plausible budget.
    cost_inr: Mapped[Decimal] = mapped_column(
        sa.Numeric(18, 6), default=Decimal(0), server_default="0"
    )
    #: Worst-case cost held by calls still in flight, released on reconcile.
    cost_inr_reserved: Mapped[Decimal] = mapped_column(
        sa.Numeric(18, 6), default=Decimal(0), server_default="0"
    )

    __table_args__ = (
        sa.CheckConstraint("calls_made >= 0", name="calls_made_non_negative"),
        sa.CheckConstraint("input_tokens >= 0", name="input_tokens_non_negative"),
        sa.CheckConstraint("output_tokens >= 0", name="output_tokens_non_negative"),
        sa.CheckConstraint("thinking_tokens >= 0", name="thinking_tokens_non_negative"),
        sa.CheckConstraint(
            "output_tokens_reserved >= 0", name="output_tokens_reserved_non_negative"
        ),
        sa.CheckConstraint("cost_inr >= 0", name="cost_inr_non_negative"),
        sa.CheckConstraint("cost_inr_reserved >= 0", name="cost_inr_reserved_non_negative"),
    )


#: A reservation whose call is still in flight.
RESERVATION_OPEN = "open"
#: A call whose outcome is unknown (timeout, dropped connection): it may have
#: been billed, so the claim is deliberately kept until the sweeper settles it.
RESERVATION_KEPT = "kept"


class LLMBudgetReservation(Base):
    """One admitted call's outstanding claim on the ledger (R-08).

    The ledger rows hold only totals, so before this table a reservation that
    was never reconciled - the process died mid-call, or the outcome was
    unknown - could not be found again: its worst case stayed in
    `cost_inr_reserved` for ever. Here each claim is a row, written in the same
    transaction as the totals and deleted in the same transaction that settles
    it, so `sum(cost_inr) == ledger.cost_inr_reserved` for each scope and the
    sweeper (`BudgetLedger.sweep_stale`) can settle what is left behind.
    """

    __tablename__ = "llm_budget_reservations"

    id: Mapped[uuid.UUID] = mapped_column(sa.Uuid, primary_key=True, default=uuid.uuid4)
    #: Every ledger row the call claimed against, in `scope` order.
    scopes: Mapped[list[str]] = mapped_column(sa.JSON, nullable=False)
    output_tokens: Mapped[int] = mapped_column(sa.BigInteger, nullable=False)
    cost_inr: Mapped[Decimal] = mapped_column(sa.Numeric(18, 6), nullable=False)
    purpose: Mapped[str | None] = mapped_column(sa.String(120), nullable=True)
    state: Mapped[str] = mapped_column(
        sa.String(16), nullable=False, default=RESERVATION_OPEN, server_default=RESERVATION_OPEN
    )
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
    )

    __table_args__ = (
        sa.CheckConstraint("state IN ('open', 'kept')", name="reservation_state_known"),
        sa.Index("ix_llm_budget_reservations_created_at", "created_at"),
    )
