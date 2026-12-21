"""Add HITL capability token hash columns to execution_runs and hitl_sessions.

Revision ID: 0003_hitl_security_and_redis
Revises: 0002_hitl_sessions
Create Date: 2026-12-03
"""

from alembic import op
import sqlalchemy as sa

revision = "0003_hitl_security_and_redis"
down_revision = "0002_hitl_sessions"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "execution_runs",
        sa.Column("hitl_capability_hash", sa.String(length=128), nullable=True),
    )
    op.add_column(
        "hitl_sessions",
        sa.Column("access_token_hash", sa.String(length=128), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("hitl_sessions", "access_token_hash")
    op.drop_column("execution_runs", "hitl_capability_hash")
