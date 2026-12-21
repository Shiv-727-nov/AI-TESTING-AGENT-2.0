"""add test_case_versions.generation_scope

A generated suite may now be asked for a named subset of the approved flow's
screens, because the case limits make a large flow unaskable as a whole: at five
minimum QA cases per screen against a hundred-case backstop, nineteen screens is
the largest flow one request can satisfy, and a long document reconstructs to far
more.

A partial suite that does not *say* it is partial is worse than no suite, so the
scope is recorded on the version itself rather than only on the processing run
that produced it: a reviewer approving a suite, an exporter rendering it and a
later generation reading its parent all see the row, and none of them should have
to join a run to find out whether the whole flow was covered.

Nullable, and left `NULL` for every existing row. That is not a gap: before this
column existed a generation covered the whole approved flow, which is exactly
what `NULL` is defined to mean here - see `app.testgen.selection.SCOPE_WHOLE_FLOW`.
No backfill, no rewrite, and nothing about an existing version changes.

`test_case_versions` rows are append-only, enforced by
`forbid_artifact_version_mutation`, which rejects any UPDATE touching a column
other than `is_current`. Adding a column is a DDL change rather than a row
mutation, so the trigger is unaffected, and the new column is written on INSERT.

Revision ID: d4f2b8c71a93
Revises: c7e21f6048ab
Create Date: 2026-10-22

"""

from collections.abc import Sequence
from typing import Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "d4f2b8c71a93"
down_revision: Union[str, None] = "c7e21f6048ab"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "test_case_versions",
        sa.Column("generation_scope", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("test_case_versions", "generation_scope")
