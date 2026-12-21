"""add processing_run_chunks for durable long-walkthrough checkpoints

A long capture is reconstructed in bounded batches (`app.flow.batching`), and
until now nothing partial survived a failure: the router commits only on
success, so a failed run rolled back its own `processing_runs` row along with
every `llm_calls` record. A capture needing two hundred calls therefore started
from nothing after any interruption.

This table is the checkpoint. One row per batch per run, holding the batch's
stable identity, the segments it covered, its status, and the structured output
it produced — enough to reuse a completed batch without re-asking the provider,
and nothing more.

**Reuse is gated on a fingerprint.** `input_fingerprint` is a digest of the
batch's own segment IDs and `planner_version` is the batching contract's
version, so a checkpoint is only reused when the inputs and the processing rules
it was produced under still match. A changed capture, a changed bound or a
changed planner invalidates it rather than silently mixing eras.

**No prompt and no page content is stored.** `output` holds the validated
structured artifact the stage returned, which is already what gets persisted
into a `FlowVersion`; raw prompts and raw model text are deliberately absent,
exactly as `LLMError.raw_output` is kept out of `processing_runs.error_details`.

Compatible with existing records: a new table only, no column added to or
changed on any existing one, so every run already in the database reads as it
did.

Revision ID: b3d7c1a95e42
Revises: 9a1c4e7b52d8
Create Date: 2026-10-19

"""

from collections.abc import Sequence
from typing import Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql
from sqlalchemy.dialects.postgresql import JSONB

revision: str = "b3d7c1a95e42"
down_revision: Union[str, None] = "9a1c4e7b52d8"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

#: Mirrors `app.models.enums.ChunkStatus`. Named so the type can be dropped
#: cleanly on downgrade.
_STATUS_ENUM = "processing_run_chunk_status"


def upgrade() -> None:
    # Labels are frozen here on purpose: a migration must not import app code.
    # `create_type=False` so `create_table` does not try to create the type a
    # second time — the explicit `create` below owns that, with `checkfirst` so
    # a partially-applied upgrade can be re-run.
    status = postgresql.ENUM(
        "pending",
        "completed",
        "failed",
        name=_STATUS_ENUM,
        create_type=False,
    )
    status.create(op.get_bind(), checkfirst=True)

    op.create_table(
        "processing_run_chunks",
        sa.Column(
            "id",
            sa.UUID(as_uuid=True),
            primary_key=True,
            server_default=sa.text("gen_random_uuid()"),
        ),
        sa.Column(
            "processing_run_id",
            sa.UUID(as_uuid=True),
            sa.ForeignKey("processing_runs.id", ondelete="CASCADE"),
            nullable=False,
        ),
        # The batch's stable identity: which stage, and which batch of it.
        sa.Column("purpose", sa.String(64), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("status", status, nullable=False),
        # What it covered and under what rules, so reuse can be validated.
        sa.Column("segment_ids", JSONB(), nullable=False, server_default=sa.text("'[]'::jsonb")),
        sa.Column("input_fingerprint", sa.String(64), nullable=False),
        sa.Column("planner_version", sa.Integer(), nullable=False),
        sa.Column("prompt_version", sa.Integer(), nullable=True),
        # The validated structured artifact. No prompt, no raw model text.
        sa.Column("output", JSONB(), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("error_details", JSONB(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        # One row per batch per run, which is what makes a retry idempotent:
        # a re-run of the same batch updates its checkpoint instead of adding
        # a second one.
        sa.UniqueConstraint(
            "processing_run_id",
            "purpose",
            "chunk_index",
            name="uq_processing_run_chunks_run_purpose_index",
        ),
    )
    op.create_index(
        "ix_processing_run_chunks_run_status",
        "processing_run_chunks",
        ["processing_run_id", "status"],
    )


def downgrade() -> None:
    op.drop_index("ix_processing_run_chunks_run_status", table_name="processing_run_chunks")
    op.drop_table("processing_run_chunks")
    sa.Enum(name=_STATUS_ENUM).drop(op.get_bind(), checkfirst=True)
