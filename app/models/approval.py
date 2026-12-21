"""Append-only approval audit log.

The migration installs a trigger rejecting UPDATE and DELETE on this table,
so it intentionally has no `updated_at`.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

import sqlalchemy as sa
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db import Base
from app.models.enums import ApprovalAction, ArtifactType, pg_enum
from app.models.mixins import CreatedAtMixin, UUIDPrimaryKeyMixin

if TYPE_CHECKING:
    from app.models.project import Project


class ApprovalRecord(UUIDPrimaryKeyMixin, CreatedAtMixin, Base):
    __tablename__ = "approval_records"
    __table_args__ = (
        sa.Index("ix_approval_records_artifact", "artifact_type", "artifact_version_id"),
    )

    project_id: Mapped[uuid.UUID] = mapped_column(
        sa.ForeignKey("projects.id", ondelete="RESTRICT"), index=True
    )
    artifact_type: Mapped[ArtifactType] = mapped_column(pg_enum(ArtifactType, "artifact_type"))
    # Polymorphic: points at flow_versions.id or test_case_versions.id depending
    # on artifact_type, so no single foreign key is possible.
    artifact_version_id: Mapped[uuid.UUID] = mapped_column(sa.Uuid)
    action: Mapped[ApprovalAction] = mapped_column(pg_enum(ApprovalAction, "approval_action"))
    actor: Mapped[str] = mapped_column(sa.String(255))
    comment: Mapped[str | None] = mapped_column(sa.Text)

    project: Mapped[Project] = relationship(back_populates="approval_records")
