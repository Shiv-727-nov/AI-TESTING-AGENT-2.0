"""Request/response models for the demo API.

Segment payloads reuse the existing `app.schemas.SourceSegment` contract — the
models here only wrap it with the website / project / document envelopes the
demo screens need.

Domain wording: a **website** is the application or site context, and a
**project is a testing scope within that application** (an application can
have several: "Authentication Screens", "Checkout and Payment", ...).
"""

from datetime import datetime
from enum import StrEnum
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field

from app.schemas import SourceSegment
from app.schemas.common import NonEmptyStr
from app.schemas.enums import SourceType

#: Sample input used for the demo; also the pre-filled example in Swagger.
SAMPLE_DOCUMENT = """Login Screen

The user enters their email and password.
The user clicks the Login button.
The system validates the credentials.
If the credentials are valid, the user is redirected to Dashboard.
If the credentials are invalid, an error message is displayed.
"""

SAMPLE_FILENAME = "login.txt"


class WebsiteCreate(BaseModel):
    """The application or site being tested."""

    name: NonEmptyStr = Field(examples=["Demo E-Commerce Application"])
    base_url: NonEmptyStr = Field(examples=["https://demo-shop.example.com"])


class WebsiteOut(BaseModel):
    id: UUID
    name: str
    base_url: str
    created_at: datetime
    project_count: int


class ProjectCreate(BaseModel):
    """A testing scope within an application — not a whole application."""

    website_id: UUID
    name: NonEmptyStr = Field(
        examples=["Authentication Screens"],
        description="The testing scope, e.g. 'Authentication Screens' or 'Checkout and Payment'.",
    )
    description: str | None = Field(
        default=None, examples=["Login and registration flows for the demo shop"]
    )


class ProjectOut(BaseModel):
    id: UUID
    website_id: UUID
    website_name: str
    name: str
    description: str | None
    status: str
    created_at: datetime
    document_count: int
    segment_count: int
    #: Screens in the current flow version, and QA + developer cases in the
    #: current test-suite version. Zero until the project reaches that stage.
    screen_count: int = 0
    test_count: int = 0


class DocumentOut(BaseModel):
    id: UUID
    project_id: UUID
    filename: str
    source_type: str
    storage_path: str
    adapter: str | None
    segment_count: int
    created_at: datetime
    document_metadata: dict[str, Any] = Field(
        default_factory=dict, description="Adapter metadata: page counts, speakers, encoding, ..."
    )


class InputFormat(StrEnum):
    """What an input's content *is*, as distinct from the file it arrived in.

    A closed vocabulary with one member, deliberately. A recorded conversation
    is routinely circulated as a PDF or a DOCX, and such a document is
    indistinguishable from an ordinary one by anything M2 records — same
    `source_type`, same adapter, same segment metadata, differing only in the
    words. Guessing from the words would be a language heuristic, so the kind is
    stated instead, and this is the only kind worth stating today: it is what
    selects the transcript reconstruction in M3.

    Omitting it changes nothing, which is what keeps every existing input on the
    path it already takes. It never changes which adapter parses the bytes.
    """

    TRANSCRIPT = "transcript"


class IngestTextRequest(BaseModel):
    """Paste text (or Markdown, a transcript, JSON) straight into ingestion."""

    project_id: UUID
    filename: NonEmptyStr = Field(default=SAMPLE_FILENAME, examples=[SAMPLE_FILENAME])
    text: NonEmptyStr = Field(default=SAMPLE_DOCUMENT, examples=[SAMPLE_DOCUMENT])
    source_type: SourceType | None = Field(
        default=None,
        description="Optional hint. Normally inferred from the filename extension.",
    )
    input_format: InputFormat | None = Field(
        default=None,
        description=(
            "What the content is, when the file type does not say it. Set "
            "`transcript` for a recorded conversation; leave unset otherwise. "
            "Does not change which adapter parses the input."
        ),
    )


class IngestionOut(BaseModel):
    """What M2 produced, in the order the pipeline produced it."""

    project_id: UUID
    document_id: UUID
    filename: str
    source_type: str
    adapter: str
    segment_count: int
    segments: list[SourceSegment]
    pipeline: list[str] = Field(
        description="The stages this input actually went through, for the walkthrough."
    )


class DocumentSegmentsOut(BaseModel):
    """Segments grouped under the document they came from (traceability)."""

    document_id: UUID
    filename: str
    source_type: str
    segment_count: int
    segments: list[SourceSegment]


class ProjectSegmentsOut(BaseModel):
    project_id: UUID
    project_name: str
    document_count: int
    segment_count: int
    documents: list[DocumentSegmentsOut]


class DatabaseStatus(BaseModel):
    """Connection facts only — never a password or any other secret."""

    connected: bool
    driver: str
    host: str | None = None
    port: int | None = None
    database: str | None = None
    user: str | None = None
    alembic_revision: str | None = None
    tables: list[str] = Field(default_factory=list)
    row_counts: dict[str, int] = Field(default_factory=dict)
    error: str | None = None


class StatusOut(BaseModel):
    app: str
    version: str
    environment: str
    database: DatabaseStatus
    supported_inputs: list[str]
