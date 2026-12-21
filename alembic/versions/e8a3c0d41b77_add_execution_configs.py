"""add execution_configs

Per-project execution configuration, so the Execution Setup screen saves to the
API instead of to one browser's `localStorage`. A configuration kept in the
browser is not a configuration: it is invisible to the backend that dispatches
the run, lost on another machine, and unreadable by the run record that should
say what settings produced it.

One row per project, `project_id` as the primary key, so saving is an upsert and
there is no version history to disambiguate. Every column is nullable or
defaulted: a project with no row runs on the API-side defaults, which is exactly
what every project did before this table existed. No backfill, and nothing about
an existing project changes.

`ON DELETE CASCADE` because the configuration is part of the project and has no
meaning without it - unlike an execution record, which is evidence and lives on
`processing_runs`.

What is deliberately *not* a column: the browser, the viewport, screenshot and
video capture, load and security scanning. The Phase 2 runner launches headless
Chromium at 1440x900 and always captures screenshots and network logs, none of
it a request parameter, so a column for any of them would be a control that
changes nothing. See `app.models.execution`.

Revision ID: e8a3c0d41b77
Revises: d4f2b8c71a93
Create Date: 2026-10-26

"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "e8a3c0d41b77"
down_revision: str | None = "d4f2b8c71a93"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "execution_configs",
        sa.Column("project_id", sa.Uuid(), nullable=False),
        sa.Column("base_url_override", sa.String(length=2048), nullable=True),
        sa.Column(
            "include_exploratory",
            sa.Boolean(),
            server_default=sa.false(),
            nullable=False,
        ),
        sa.Column("timeout_seconds", sa.Float(), nullable=True),
        sa.Column("max_concurrency", sa.Integer(), nullable=True),
        sa.Column("environment_label", sa.String(length=120), nullable=True),
        sa.Column("updated_by", sa.String(length=120), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("project_id"),
    )


def downgrade() -> None:
    op.drop_table("execution_configs")
