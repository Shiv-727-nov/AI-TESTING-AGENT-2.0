from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

import sqlalchemy as sa
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db import Base
from app.models.enums import ProjectStatus, pg_enum
from app.models.mixins import TimestampMixin, UUIDPrimaryKeyMixin

if TYPE_CHECKING:
    from app.models.approval import ApprovalRecord
    from app.models.artifact import FlowVersion, TestCaseVersion
    from app.models.document import Document
    from app.models.llm_call import LLMCall
    from app.models.processing import ProcessingRun
    from app.models.website import Website


class Project(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "projects"

    website_id: Mapped[uuid.UUID] = mapped_column(
        sa.ForeignKey("websites.id", ondelete="RESTRICT"), index=True
    )
    name: Mapped[str] = mapped_column(sa.String(255))
    description: Mapped[str | None] = mapped_column(sa.Text)
    status: Mapped[ProjectStatus] = mapped_column(
        pg_enum(ProjectStatus, "project_status"),
        default=ProjectStatus.DRAFT,
        server_default=ProjectStatus.DRAFT.value,
    )

    website: Mapped[Website] = relationship(back_populates="projects")
    documents: Mapped[list[Document]] = relationship(back_populates="project", passive_deletes=True)
    processing_runs: Mapped[list[ProcessingRun]] = relationship(
        back_populates="project", passive_deletes=True
    )
    flow_versions: Mapped[list[FlowVersion]] = relationship(
        back_populates="project", passive_deletes=True, order_by="FlowVersion.version_no"
    )
    test_case_versions: Mapped[list[TestCaseVersion]] = relationship(
        back_populates="project", passive_deletes=True, order_by="TestCaseVersion.version_no"
    )
    approval_records: Mapped[list[ApprovalRecord]] = relationship(
        back_populates="project", order_by="ApprovalRecord.created_at"
    )
    llm_calls: Mapped[list[LLMCall]] = relationship(back_populates="project", passive_deletes=True)
