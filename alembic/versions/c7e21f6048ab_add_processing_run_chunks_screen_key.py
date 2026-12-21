"""add processing_run_chunks.screen_key for stage-1b checkpoints

Stage 1b asks for one screen's actions at a time, and for an oversized screen it
asks in several sub-batches. A checkpoint of that work therefore answers about a
particular *screen*, not just about a position in a sequence, and the record has
to say which one.

The segment fingerprint already pins it implicitly — two screens can never share
an interaction segment, so a matching fingerprint is a matching screen — but
that makes the identity derivable rather than stated. Stating it is what lets an
operator read which screen failed without resolving fingerprints, and it is a
second, independent condition that reuse must satisfy.

Nullable, so every row the stage-1 and stage-2 checkpoints already wrote stays
valid: those answer about a batch of screens rather than about one, and they
leave it unset.

Revision ID: c7e21f6048ab
Revises: b3d7c1a95e42
Create Date: 2026-10-19

"""

from collections.abc import Sequence
from typing import Union

import sqlalchemy as sa
from alembic import op

revision: str = "c7e21f6048ab"
down_revision: Union[str, None] = "b3d7c1a95e42"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "processing_run_chunks",
        sa.Column("screen_key", sa.Text(), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("processing_run_chunks", "screen_key")
