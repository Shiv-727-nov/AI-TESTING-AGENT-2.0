"""price the llm budget ledger in INR

Revision ID: 70f994729c0a
Revises: 7d2f3eeb3ebd
Create Date: 2026-10-03 16:58:14.518369

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '70f994729c0a'
down_revision: Union[str, None] = '7d2f3eeb3ebd'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # NUMERIC, not a float: the budget ceiling is compared against these columns
    # in SQL, and a money check that depended on binary representation error
    # would be unreliable at exactly the boundary it exists to guard.
    op.add_column('llm_budget_ledger', sa.Column('cost_inr', sa.Numeric(precision=18, scale=6), server_default='0', nullable=False))
    op.add_column('llm_budget_ledger', sa.Column('cost_inr_reserved', sa.Numeric(precision=18, scale=6), server_default='0', nullable=False))
    # Added explicitly: autogenerate does not emit CHECK constraints for new
    # columns, so without these the model and the database would disagree and
    # `alembic check` would keep reporting a diff.
    op.create_check_constraint(
        'cost_inr_non_negative', 'llm_budget_ledger', 'cost_inr >= 0'
    )
    op.create_check_constraint(
        'cost_inr_reserved_non_negative', 'llm_budget_ledger', 'cost_inr_reserved >= 0'
    )


def downgrade() -> None:
    op.drop_constraint(
        'ck_llm_budget_ledger_cost_inr_reserved_non_negative', 'llm_budget_ledger'
    )
    op.drop_constraint('ck_llm_budget_ledger_cost_inr_non_negative', 'llm_budget_ledger')
    op.drop_column('llm_budget_ledger', 'cost_inr_reserved')
    op.drop_column('llm_budget_ledger', 'cost_inr')
