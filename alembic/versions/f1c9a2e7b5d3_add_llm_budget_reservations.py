"""add llm_budget_reservations

One row per outstanding LLM budget reservation (review item R-08), so a claim
left behind by a process that died mid-call, or by a call whose outcome was
unknown, can be found and settled by the stale-reservation sweeper instead of
holding budget for ever.

No backfill is possible: reservations taken before this table existed are only
a total in `llm_budget_ledger.cost_inr_reserved`. Run
`python -m app.llm.sweep --reset-orphaned-totals` once after upgrading, with no
calls in flight, to release them.

Revision ID: f1c9a2e7b5d3
Revises: e8a3c0d41b77
Create Date: 2026-12-08

"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "f1c9a2e7b5d3"
down_revision: str | None = "e8a3c0d41b77"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "llm_budget_reservations",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("scopes", sa.JSON(), nullable=False),
        sa.Column("output_tokens", sa.BigInteger(), nullable=False),
        sa.Column("cost_inr", sa.Numeric(18, 6), nullable=False),
        sa.Column("purpose", sa.String(length=120), nullable=True),
        sa.Column("state", sa.String(length=16), server_default="open", nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "state IN ('open', 'kept')",
            name=op.f("ck_llm_budget_reservations_reservation_state_known"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_llm_budget_reservations")),
    )
    op.create_index(
        "ix_llm_budget_reservations_created_at",
        "llm_budget_reservations",
        ["created_at"],
    )


def downgrade() -> None:
    op.drop_index("ix_llm_budget_reservations_created_at", table_name="llm_budget_reservations")
    op.drop_table("llm_budget_reservations")
