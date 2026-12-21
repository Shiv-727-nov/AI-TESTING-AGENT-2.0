from __future__ import annotations

import uuid
from datetime import datetime
from typing import TYPE_CHECKING, Any

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db import Base
from app.models.enums import ChunkStatus, ProcessingRunStatus, pg_enum
from app.models.mixins import TimestampMixin, UUIDPrimaryKeyMixin

if TYPE_CHECKING:
    from app.models.artifact import FlowVersion, TestCaseVersion
    from app.models.document import Document
    from app.models.llm_call import LLMCall
    from app.models.project import Project


processing_run_documents = sa.Table(
    "processing_run_documents",
    Base.metadata,
    sa.Column(
        "processing_run_id",
        sa.Uuid,
        sa.ForeignKey("processing_runs.id", ondelete="CASCADE"),
        primary_key=True,
    ),
    sa.Column(
        "document_id",
        sa.Uuid,
        sa.ForeignKey("documents.id"),
        primary_key=True,
        index=True,
    ),
)


class ProcessingRun(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "processing_runs"

    project_id: Mapped[uuid.UUID] = mapped_column(
        sa.ForeignKey("projects.id", ondelete="CASCADE"), index=True
    )
    status: Mapped[ProcessingRunStatus] = mapped_column(
        pg_enum(ProcessingRunStatus, "processing_run_status"),
        default=ProcessingRunStatus.QUEUED,
        server_default=ProcessingRunStatus.QUEUED.value,
    )
    input_summary: Mapped[dict[str, Any]] = mapped_column(
        JSONB, default=dict, server_default=sa.text("'{}'::jsonb")
    )
    flow_version_id: Mapped[uuid.UUID | None] = mapped_column(
        sa.ForeignKey("flow_versions.id"), index=True
    )
    #: The test suite a test-generation run produced, as `flow_version_id` is
    #: the flow a reconstruction run produced. Nullable, and null for every run
    #: that is not a test-generation run — a reconstruction never sets it, so
    #: adding it changed nothing about M3's runs.
    test_case_version_id: Mapped[uuid.UUID | None] = mapped_column(
        sa.ForeignKey("test_case_versions.id"), index=True
    )
    error_message: Mapped[str | None] = mapped_column(sa.Text)
    error_details: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    started_at: Mapped[datetime | None] = mapped_column(sa.DateTime(timezone=True))
    completed_at: Mapped[datetime | None] = mapped_column(sa.DateTime(timezone=True))

    project: Mapped[Project] = relationship(back_populates="processing_runs")
    documents: Mapped[list[Document]] = relationship(
        secondary=processing_run_documents, back_populates="processing_runs", passive_deletes=True
    )
    flow_version: Mapped[FlowVersion | None] = relationship()
    test_case_version: Mapped[TestCaseVersion | None] = relationship()
    llm_calls: Mapped[list[LLMCall]] = relationship(
        back_populates="processing_run", passive_deletes=True
    )
    #: The bounded batches of a long reconstruction. Empty for a run that
    #: needed no batching, which is every run before this existed.
    chunks: Mapped[list[ProcessingRunChunk]] = relationship(
        back_populates="processing_run",
        cascade="all, delete-orphan",
        order_by="ProcessingRunChunk.chunk_index",
    )


class ProcessingRunChunk(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """One bounded batch of a long reconstruction, checkpointed durably.

    A capture needing two hundred provider calls used to start from nothing
    after any interruption: the router commits only on success, so a failure
    rolled back the run row and every call record with it. A completed batch is
    recorded here instead, on its own transaction, so a resumed run can reuse it
    rather than paying for it twice.

    **Reuse is gated, never assumed.** `input_fingerprint` digests the batch's
    own segment IDs and `planner_version` records the batching contract it was
    produced under. A checkpoint is reused only when both still match, so a
    re-ingested capture, a changed bound or a changed planner invalidates it
    instead of mixing two eras of output into one flow.

    **Idempotent by constraint.** `(processing_run_id, purpose, chunk_index)` is
    unique, so re-processing a batch updates its row rather than adding a second
    one, and a retry cannot leave two answers for one batch.

    **No prompt and no page content.** `output` is the validated structured
    artifact the stage returned — the same shape that reaches a `FlowVersion`.
    Raw model text and raw prompts are deliberately absent, for the reason
    `LLMError.raw_output` is kept out of `processing_runs.error_details`.
    """

    __tablename__ = "processing_run_chunks"
    __table_args__ = (
        sa.UniqueConstraint(
            "processing_run_id",
            "purpose",
            "chunk_index",
            name="uq_processing_run_chunks_run_purpose_index",
        ),
        sa.Index(
            "ix_processing_run_chunks_run_status",
            "processing_run_id",
            "status",
        ),
    )

    processing_run_id: Mapped[uuid.UUID] = mapped_column(
        sa.ForeignKey("processing_runs.id", ondelete="CASCADE"),
        nullable=False,
    )
    #: Which stage this batch belongs to, as the service's purpose constants
    #: name it, so one run's stage-1 and stage-2 batches never collide.
    purpose: Mapped[str] = mapped_column(sa.String(64), nullable=False)
    chunk_index: Mapped[int] = mapped_column(sa.Integer, nullable=False)
    status: Mapped[ChunkStatus] = mapped_column(
        pg_enum(ChunkStatus, "processing_run_chunk_status"),
        nullable=False,
        default=ChunkStatus.PENDING,
    )
    segment_ids: Mapped[list[str]] = mapped_column(
        JSONB, nullable=False, default=list, server_default=sa.text("'[]'::jsonb")
    )
    input_fingerprint: Mapped[str] = mapped_column(sa.String(64), nullable=False)
    #: Which screen this batch answered about, for a stage-1b checkpoint.
    #: Unset for a stage-1 or stage-2 batch, which answer about several.
    screen_key: Mapped[str | None] = mapped_column(sa.Text)
    planner_version: Mapped[int] = mapped_column(sa.Integer, nullable=False)
    prompt_version: Mapped[int | None] = mapped_column(sa.Integer)
    output: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    error_message: Mapped[str | None] = mapped_column(sa.Text)
    error_details: Mapped[dict[str, Any] | None] = mapped_column(JSONB)

    processing_run: Mapped[ProcessingRun] = relationship(back_populates="chunks")
