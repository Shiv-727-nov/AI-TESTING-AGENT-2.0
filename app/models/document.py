from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db import Base
from app.models.enums import SourceType, pg_enum
from app.models.mixins import TimestampMixin, UUIDPrimaryKeyMixin

if TYPE_CHECKING:
    from app.models.processing import ProcessingRun
    from app.models.project import Project


class Document(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "documents"

    project_id: Mapped[uuid.UUID] = mapped_column(
        sa.ForeignKey("projects.id", ondelete="CASCADE"), index=True
    )
    filename: Mapped[str] = mapped_column(sa.String(512))
    source_type: Mapped[SourceType] = mapped_column(pg_enum(SourceType, "source_type"))
    storage_path: Mapped[str] = mapped_column(sa.String(1024))
    # `metadata` is reserved on declarative classes, hence the trailing underscore.
    metadata_: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, default=dict, server_default=sa.text("'{}'::jsonb")
    )

    project: Mapped[Project] = relationship(back_populates="documents")
    segments: Mapped[list[SourceSegment]] = relationship(
        back_populates="document", passive_deletes=True, order_by="SourceSegment.ordinal"
    )
    # passive_deletes keeps the ORM from silently removing run lineage rows;
    # the DB foreign key then blocks deleting a document used by a run.
    processing_runs: Mapped[list[ProcessingRun]] = relationship(
        secondary="processing_run_documents", back_populates="documents", passive_deletes=True
    )


class SourceSegment(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "source_segments"
    __table_args__ = (
        sa.UniqueConstraint("document_id", "ordinal"),
        sa.CheckConstraint("ordinal >= 0", name="ordinal_non_negative"),
        sa.CheckConstraint("page IS NULL OR page >= 1", name="page_positive"),
        sa.CheckConstraint("start_time IS NULL OR start_time >= 0", name="start_time_non_negative"),
        sa.CheckConstraint(
            "start_time IS NULL OR end_time IS NULL OR end_time >= start_time",
            name="end_time_after_start_time",
        ),
    )

    document_id: Mapped[uuid.UUID] = mapped_column(
        sa.ForeignKey("documents.id", ondelete="CASCADE")
    )
    # Globally unique so JSONB artifacts can cite a segment by this ID alone.
    segment_id: Mapped[str] = mapped_column(sa.String(64), unique=True)
    text: Mapped[str] = mapped_column(sa.Text)
    source_type: Mapped[SourceType] = mapped_column(pg_enum(SourceType, "source_type"))
    page: Mapped[int | None] = mapped_column(sa.Integer)
    start_time: Mapped[float | None] = mapped_column(sa.Double)
    end_time: Mapped[float | None] = mapped_column(sa.Double)
    ordinal: Mapped[int] = mapped_column(sa.Integer)
    metadata_: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, default=dict, server_default=sa.text("'{}'::jsonb")
    )

    document: Mapped[Document] = relationship(back_populates="segments")
