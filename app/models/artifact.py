"""Versioned, immutable JSONB artifacts (flows and test cases).

Rows are append-only: the migration installs a trigger rejecting any UPDATE
that changes a column other than `is_current` / `updated_at`.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db import Base
from app.models.enums import ArtifactOrigin, pg_enum
from app.models.mixins import TimestampMixin, UUIDPrimaryKeyMixin

if TYPE_CHECKING:
    from app.models.project import Project


class ArtifactVersionMixin:
    version_no: Mapped[int] = mapped_column(sa.Integer)
    origin: Mapped[ArtifactOrigin] = mapped_column(pg_enum(ArtifactOrigin, "artifact_origin"))
    artifact: Mapped[dict[str, Any]] = mapped_column(JSONB)
    created_by: Mapped[str] = mapped_column(sa.String(255))
    is_current: Mapped[bool] = mapped_column(sa.Boolean, default=False, server_default=sa.false())


def _artifact_table_args(table: str) -> tuple[sa.SchemaItem, ...]:
    return (
        sa.UniqueConstraint("project_id", "version_no"),
        sa.CheckConstraint("version_no >= 1", name="version_no_positive"),
        sa.CheckConstraint(
            "parent_version_id IS NULL OR parent_version_id <> id", name="parent_not_self"
        ),
        sa.Index(
            f"uq_{table}_current_per_project",
            "project_id",
            unique=True,
            postgresql_where=sa.text("is_current"),
        ),
    )


class FlowVersion(UUIDPrimaryKeyMixin, ArtifactVersionMixin, TimestampMixin, Base):
    __tablename__ = "flow_versions"
    __table_args__ = _artifact_table_args("flow_versions")

    project_id: Mapped[uuid.UUID] = mapped_column(sa.ForeignKey("projects.id", ondelete="CASCADE"))
    parent_version_id: Mapped[uuid.UUID | None] = mapped_column(
        sa.ForeignKey("flow_versions.id"), index=True
    )

    project: Mapped[Project] = relationship(back_populates="flow_versions")
    parent_version: Mapped[FlowVersion | None] = relationship(remote_side="FlowVersion.id")


class TestCaseVersion(UUIDPrimaryKeyMixin, ArtifactVersionMixin, TimestampMixin, Base):
    __tablename__ = "test_case_versions"
    __table_args__ = _artifact_table_args("test_case_versions")

    project_id: Mapped[uuid.UUID] = mapped_column(sa.ForeignKey("projects.id", ondelete="CASCADE"))
    parent_version_id: Mapped[uuid.UUID | None] = mapped_column(
        sa.ForeignKey("test_case_versions.id"), index=True
    )

    #: What this suite claims to cover: the whole approved flow, or an
    #: explicitly named subset of its screens. Nullable, and `NULL` on every row
    #: written before screen subsets existed - which is correct for them, since a
    #: whole-flow generation was the only kind there was. Written on INSERT only:
    #: these rows are append-only, enforced by a trigger.
    #:
    #: Metadata about the generation rather than part of the artifact, so it
    #: lives in its own column: `artifact` is read back through
    #: `TestSuite.model_validate`, which forbids extra keys.
    generation_scope: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)

    project: Mapped[Project] = relationship(back_populates="test_case_versions")
    parent_version: Mapped[TestCaseVersion | None] = relationship(remote_side="TestCaseVersion.id")
