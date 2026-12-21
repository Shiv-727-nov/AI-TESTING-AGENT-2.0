"""add processing_runs.test_case_version_id

Revision ID: 9a1c4e7b52d8
Revises: 70f994729c0a
Create Date: 2026-10-08 00:00:00.000000

Closes the gap `docs/ARCHITECTURE.md` -> Deferred recorded as
"`processing_runs` records `flow_version_id` only, so a test-generation run
cannot yet record the artifact it produced".

Strictly additive. The column is nullable with no server default, so every
existing row — and every future flow-reconstruction run, which never sets it —
reads NULL and no backfill is needed. Nothing is dropped, renamed or
re-typed, and no existing query changes: `flow_version_id` and its index are
untouched, so M3 and M4 behave exactly as before.

The index mirrors `ix_processing_runs_flow_version_id`: the lookup it serves is
"which run produced this suite?", the same shape the flow side already indexes.
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '9a1c4e7b52d8'
down_revision: Union[str, None] = '70f994729c0a'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        'processing_runs',
        sa.Column('test_case_version_id', sa.Uuid(), nullable=True),
    )
    # Named explicitly with op.f so the name matches the naming convention the
    # rest of the schema was created with, and so autogenerate sees no diff.
    op.create_foreign_key(
        op.f('fk_processing_runs_test_case_version_id_test_case_versions'),
        'processing_runs',
        'test_case_versions',
        ['test_case_version_id'],
        ['id'],
    )
    op.create_index(
        op.f('ix_processing_runs_test_case_version_id'),
        'processing_runs',
        ['test_case_version_id'],
    )


def downgrade() -> None:
    op.drop_index(
        op.f('ix_processing_runs_test_case_version_id'), table_name='processing_runs'
    )
    op.drop_constraint(
        op.f('fk_processing_runs_test_case_version_id_test_case_versions'),
        'processing_runs',
        type_='foreignkey',
    )
    op.drop_column('processing_runs', 'test_case_version_id')
