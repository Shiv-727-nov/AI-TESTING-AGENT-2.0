"""Add HitlSessionRecord table for Human-in-the-Loop auth tracking.

Revision ID: 0002_hitl_sessions
Revises: 0001_initial_schema
Create Date: 2026-12-03
"""

from alembic import op
import sqlalchemy as sa

revision = "0002_hitl_sessions"
down_revision = "0001_initial_schema"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "hitl_sessions",
        sa.Column("session_id", sa.String(length=64), primary_key=True),
        sa.Column("run_id", sa.String(length=64), sa.ForeignKey("execution_runs.run_id", ondelete="CASCADE"), nullable=False),
        sa.Column("test_id", sa.String(length=128), nullable=False),
        sa.Column("browser_engine", sa.String(length=32), nullable=False),
        sa.Column("page_url", sa.String(length=1024), nullable=False),
        sa.Column("intended_url", sa.String(length=1024), nullable=False),
        sa.Column("challenge_kind", sa.String(length=64), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("occurred", sa.Boolean(), nullable=False),
        sa.Column("verification_succeeded", sa.Boolean(), nullable=False),
        sa.Column("resumed", sa.Boolean(), nullable=False),
        sa.Column("challenge_transitions", sa.Integer(), nullable=False),
        sa.Column("verification_signals_json", sa.JSON(), nullable=False),
        sa.Column("error_message", sa.Text(), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("resolved_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("ix_hitl_sessions_run_id", "hitl_sessions", ["run_id"])


def downgrade() -> None:
    op.drop_index("ix_hitl_sessions_run_id", table_name="hitl_sessions")
    op.drop_table("hitl_sessions")
