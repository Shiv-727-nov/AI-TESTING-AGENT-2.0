"""Closed value sets persisted as PostgreSQL native enum types.

Adding a value later requires a migration (`ALTER TYPE ... ADD VALUE`);
removing or renaming one requires recreating the type.
"""

from enum import StrEnum

import sqlalchemy as sa


class ProjectStatus(StrEnum):
    DRAFT = "draft"
    INPUTS_READY = "inputs_ready"
    FLOW_GENERATING = "flow_generating"
    FLOW_REVIEW = "flow_review"
    FLOW_APPROVED = "flow_approved"
    TESTS_GENERATING = "tests_generating"
    TESTS_REVIEW = "tests_review"
    TESTS_APPROVED = "tests_approved"
    EXPORTED = "exported"


class ProcessingRunStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ChunkStatus(StrEnum):
    """Where one batch of a long reconstruction got to.

    `PENDING` is a batch the planner created but no call has answered yet, so a
    resumed run knows to process it. `COMPLETED` carries reusable output.
    `FAILED` carries a diagnostic and is always reprocessed rather than reused.
    """

    PENDING = "pending"
    COMPLETED = "completed"
    FAILED = "failed"


class SourceType(StrEnum):
    PDF = "pdf"
    DOCX = "docx"
    XLSX = "xlsx"
    CSV = "csv"
    TEXT = "text"
    MARKDOWN = "markdown"
    HTML = "html"
    TRANSCRIPT = "transcript"
    AUDIO = "audio"
    VIDEO = "video"


class ArtifactOrigin(StrEnum):
    AI_GENERATED = "ai_generated"
    HUMAN_EDITED = "human_edited"


class ArtifactType(StrEnum):
    FLOW = "flow"
    TEST_CASES = "test_cases"


class ApprovalAction(StrEnum):
    APPROVED = "approved"
    REJECTED = "rejected"
    CHANGES_REQUESTED = "changes_requested"


class LLMCallStatus(StrEnum):
    PENDING = "pending"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


def pg_enum(enum_cls: type[StrEnum], name: str) -> sa.Enum:
    """Native PG enum whose labels are the Python enum *values* (not member names)."""
    return sa.Enum(
        enum_cls,
        name=name,
        native_enum=True,
        validate_strings=True,
        values_callable=lambda cls: [member.value for member in cls],
    )
