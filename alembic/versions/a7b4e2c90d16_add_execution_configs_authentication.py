"""add execution_configs.authentication

Where a project declares its own authentication: which profiles exist, which
routes each protects, how a session is obtained, and whether every case runs
signed in.

**Why a column rather than a setting.** Authentication was previously decided
by a regular expression over each case's prose, with the profile hard-coded to
the literal `"google"` - so every project on the platform was told it needed a
Google session, and a case whose purpose was to *test* a sign-in form was
refused one because it said "sign in". Neither of those is fixable without
somewhere for a project to state what is actually true of it. This is that
somewhere.

**A declaration, never a credential.** A profile names the profile; the secret
is read from the environment at execution time by `app.execution.auth`. This
column is returned by `GET /execution/config` and copied into run summaries, so
a password in it would be a password in both.

`NOT NULL DEFAULT '{}'` rather than nullable, so a project that has declared
nothing and a project with no row at all read identically - both are the empty
policy, which is what every project was before this column existed. No
backfill, and nothing about an existing project changes: the empty policy
requires no case to be signed in, so no stored suite's readiness moves because
of this migration.

Revision ID: a7b4e2c90d16
Revises: f1c9a2e7b5d3
Create Date: 2026-12-23

"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "a7b4e2c90d16"
down_revision = "f1c9a2e7b5d3"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "execution_configs",
        sa.Column(
            "authentication",
            JSONB(),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
    )


def downgrade() -> None:
    op.drop_column("execution_configs", "authentication")
