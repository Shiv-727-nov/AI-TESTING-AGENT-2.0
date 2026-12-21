"""SQLAlchemy ORM models.

Importing this package registers every table on `app.db.Base.metadata`,
which is what Alembic autogenerate compares against.
"""

from app.models.approval import ApprovalRecord
from app.models.artifact import FlowVersion, TestCaseVersion
from app.models.budget import DEFAULT_BUDGET_SCOPE, LLMBudgetLedger, LLMBudgetReservation
from app.models.document import Document, SourceSegment
from app.models.enums import (
    ApprovalAction,
    ArtifactOrigin,
    ArtifactType,
    LLMCallStatus,
    ProcessingRunStatus,
    ProjectStatus,
    SourceType,
)
from app.models.execution import ExecutionConfig
from app.models.llm_call import LLMCall
from app.models.processing import ProcessingRun, ProcessingRunChunk, processing_run_documents
from app.models.project import Project
from app.models.website import Website

__all__ = [
    "DEFAULT_BUDGET_SCOPE",
    "ApprovalAction",
    "ApprovalRecord",
    "ArtifactOrigin",
    "ArtifactType",
    "Document",
    "ExecutionConfig",
    "FlowVersion",
    "LLMBudgetLedger",
    "LLMBudgetReservation",
    "LLMCall",
    "LLMCallStatus",
    "ProcessingRun",
    "ProcessingRunChunk",
    "ProcessingRunStatus",
    "Project",
    "ProjectStatus",
    "SourceSegment",
    "SourceType",
    "TestCaseVersion",
    "Website",
    "processing_run_documents",
]
