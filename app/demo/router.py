"""Demo API for walking through M1 and M2.

Thin HTTP wrapper: every ingestion call goes through the existing
`app.ingestion.IngestionService`. There is no ingestion, normalization,
segmentation or ID logic in this module — only request handling, the existing
ORM models, and response shaping.

Pipeline the endpoints demonstrate::

    Website (application) -> Project (testing scope) -> Document
      -> adapter -> normalization -> segmentation -> PostgreSQL
"""

from typing import Annotated
from uuid import UUID

import sqlalchemy as sa
from fastapi import APIRouter, Depends, File, Form, HTTPException, Response, UploadFile, status
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app import __version__
from app.api.paging import Page, set_total
from app.config import get_settings
from app.core.errors import AppError
from app.db import count_of, get_db
from app.demo.schemas import (
    SAMPLE_DOCUMENT,
    SAMPLE_FILENAME,
    DatabaseStatus,
    DocumentOut,
    DocumentSegmentsOut,
    IngestionOut,
    IngestTextRequest,
    InputFormat,
    ProjectCreate,
    ProjectOut,
    ProjectSegmentsOut,
    StatusOut,
    WebsiteCreate,
    WebsiteOut,
)
from app.ingestion import IngestionService, RawInput
from app.ingestion.audio import is_audio_input
from app.ingestion.service import IngestionResult
from app.models import (
    Document,
    FlowVersion,
    Project,
    SourceSegment,
    TestCaseVersion,
    Website,
)
from app.schemas import SourceSegment as SourceSegmentSchema
from app.transcription.base import AudioTranscriber
from app.transcription.models import LanguageHint

router = APIRouter(prefix="/demo", tags=["demo"])

# One service instance: it is stateless and only holds the adapter registry.
_service = IngestionService()

DbSession = Annotated[Session, Depends(get_db)]

COUNTED_TABLES = ("websites", "projects", "documents", "source_segments")


def _segment_payload(row: SourceSegment) -> SourceSegmentSchema:
    """ORM row -> the existing SourceSegment contract."""
    return SourceSegmentSchema.model_validate(
        {
            "segment_id": row.segment_id,
            "text": row.text,
            "source_type": row.source_type.value,
            "ordinal": row.ordinal,
            "page": row.page,
            "start_time": row.start_time,
            "end_time": row.end_time,
            "metadata": row.metadata_,
        }
    )


def _segments_of(db: Session, document_id: UUID) -> list[SourceSegment]:
    return list(
        db.execute(
            sa.select(SourceSegment)
            .where(SourceSegment.document_id == document_id)
            .order_by(SourceSegment.ordinal)
        ).scalars()
    )


def _get_project(db: Session, project_id: UUID) -> Project:
    project = db.get(Project, project_id)
    if project is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"project {project_id} not found")
    return project


def _document_payload(db: Session, document: Document, *, count: int | None = None) -> DocumentOut:
    if count is None:
        count = db.execute(
            sa.select(sa.func.count())
            .select_from(SourceSegment.__table__)
            .where(SourceSegment.document_id == document.id)
        ).scalar_one()
    return DocumentOut(
        id=document.id,
        project_id=document.project_id,
        filename=document.filename,
        source_type=document.source_type.value,
        storage_path=document.storage_path,
        adapter=document.metadata_.get("adapter"),
        segment_count=count,
        created_at=document.created_at,
        document_metadata=document.metadata_,
    )


def get_transcriber() -> AudioTranscriber:
    """The audio transcription dependency.

    Constructing it is cheap and needs no API key - the Gemini client is built
    on first use, from the same configuration the flow provider reads. Tests
    override this with a fake, so no audio is ever sent anywhere.
    """
    from app.transcription import GeminiTranscriber

    return GeminiTranscriber()


Transcriber = Annotated[AudioTranscriber, Depends(get_transcriber)]


def _ingest_audio(
    db: Session,
    *,
    project_id: UUID,
    raw: RawInput,
    transcriber: AudioTranscriber,
    language_hint: LanguageHint,
) -> IngestionOut:
    """Transcribe an upload, then ingest the transcript. No flow reconstruction."""
    _get_project(db, project_id)
    try:
        result = _service.ingest_audio(
            db,
            project_id=project_id,
            raw=raw,
            transcriber=transcriber,
            language_hint=language_hint,
        )
    except AppError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, detail=exc.to_dict()) from exc
    db.commit()
    return _ingestion_payload(
        db,
        project_id=project_id,
        result=result,
        stages=[
            f"input: {result.filename} (audio)",
            "transcription: utterances with timestamps, original language preserved",
        ],
    )


def _ingest(db: Session, *, project_id: UUID, raw: RawInput) -> IngestionOut:
    """Run the existing M2 service and shape its result for the demo."""
    _get_project(db, project_id)
    try:
        result = _service.ingest(db, project_id=project_id, raw=raw)
    except AppError as exc:
        # Structured, readable failure — never a stack trace.
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, detail=exc.to_dict()) from exc
    db.commit()

    return _ingestion_payload(
        db,
        project_id=project_id,
        result=result,
        stages=[
            f"input: {result.filename}",
            f"adapter: {result.adapter}",
            "normalization: decode, Unicode NFC, whitespace, paragraphs",
        ],
    )


def _ingestion_payload(
    db: Session,
    *,
    project_id: UUID,
    result: IngestionResult,
    stages: list[str],
) -> IngestionOut:
    """One response shape for every input, with the leading stages per path."""
    rows = _segments_of(db, result.document_id)
    return IngestionOut(
        project_id=project_id,
        document_id=result.document_id,
        filename=result.filename,
        source_type=result.source_type,
        adapter=result.adapter,
        segment_count=result.segment_count,
        segments=[_segment_payload(row) for row in rows],
        pipeline=[
            *stages,
            f"segmentation: {result.segment_count} segments",
            f"canonical ids: {result.segment_ids[0]} .. {result.segment_ids[-1]}",
            "persisted: documents + source_segments (PostgreSQL)",
        ],
    )


def _upload_limit() -> int:
    return get_settings().max_upload_bytes


def _read_capped(file: UploadFile, limit: int) -> bytes:
    """The upload's bytes, refusing anything over `limit` (review item R-06).

    Read in chunks so an oversized upload is refused after `limit` bytes,
    rather than read whole into memory first.
    """
    chunks: list[bytes] = []
    total = 0
    while chunk := file.file.read(1024 * 1024):
        total += len(chunk)
        if total > limit:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"the upload is larger than the {limit // (1024 * 1024)} MB limit "
                "(MAX_UPLOAD_BYTES)",
            )
        chunks.append(chunk)
    return b"".join(chunks)


# --- M1: is everything actually running? --------------------------------------


@router.get(
    "/status",
    response_model=StatusOut,
    summary="M1: app, database, migration and table status",
)
def demo_status(db: DbSession) -> StatusOut:
    """Show that FastAPI is up, PostgreSQL is connected and migrations applied.

    Reports whether the database answers, never where it is: host, port and
    user name are left out (review item R-02), because they map the internal
    network for anyone who can reach this endpoint.
    """
    settings = get_settings()
    url = sa.engine.make_url(settings.database_url)
    database = DatabaseStatus(connected=False, driver=url.drivername)

    try:
        database.alembic_revision = db.execute(
            sa.text("SELECT version_num FROM alembic_version")
        ).scalar()
        database.tables = list(
            db.execute(
                sa.text(
                    "SELECT table_name FROM information_schema.tables "
                    "WHERE table_schema = 'public' AND table_type = 'BASE TABLE' "
                    "ORDER BY table_name"
                )
            ).scalars()
        )
        # COUNTED_TABLES is a literal constant below, never user input.
        database.row_counts = {
            table: db.execute(sa.text(f"SELECT count(*) FROM {table}")).scalar_one()
            for table in COUNTED_TABLES
        }
        database.connected = True
    except SQLAlchemyError as exc:
        database.error = type(exc).__name__

    return StatusOut(
        app="ai-testing-agent",
        version=__version__,
        environment=settings.app_env,
        database=database,
        supported_inputs=[adapter.name for adapter in _service.registry.adapters],
    )


@router.get(
    "/sample-document",
    response_class=Response,
    summary="The sample login.txt used in the walkthrough",
)
def sample_document() -> Response:
    """Plain-text fixture to paste into `/demo/ingest/text` or upload as a file."""
    return Response(
        content=SAMPLE_DOCUMENT,
        media_type="text/plain",
        headers={"Content-Disposition": f'inline; filename="{SAMPLE_FILENAME}"'},
    )


# --- step 1: the application context ------------------------------------------


@router.post(
    "/websites",
    response_model=WebsiteOut,
    status_code=status.HTTP_201_CREATED,
    summary="Step 1: create the application / website context",
)
def create_website(payload: WebsiteCreate, db: DbSession) -> WebsiteOut:
    website = Website(name=payload.name, base_url=payload.base_url)
    db.add(website)
    db.commit()
    return WebsiteOut(
        id=website.id,
        name=website.name,
        base_url=website.base_url,
        created_at=website.created_at,
        project_count=0,
    )


@router.get("/websites", response_model=list[WebsiteOut], summary="List applications")
def list_websites(db: DbSession, page: Page, response: Response) -> list[WebsiteOut]:
    counts = dict(
        db.execute(
            sa.select(Project.website_id, sa.func.count())
            .select_from(Project.__table__)
            .group_by(Project.website_id)
        ).all()
    )
    query = sa.select(Website).order_by(Website.created_at, Website.id)
    set_total(response, count_of(db, query))
    websites = db.execute(page.apply(query)).scalars()
    return [
        WebsiteOut(
            id=w.id,
            name=w.name,
            base_url=w.base_url,
            created_at=w.created_at,
            project_count=counts.get(w.id, 0),
        )
        for w in websites
    ]


# --- step 2: the testing scope -------------------------------------------------


@router.post(
    "/projects",
    response_model=ProjectOut,
    status_code=status.HTTP_201_CREATED,
    summary="Step 2: create a testing scope inside that application",
)
def create_project(payload: ProjectCreate, db: DbSession) -> ProjectOut:
    """A project is a **testing scope**, not a whole application.

    One application can hold several: "Authentication Screens",
    "Checkout and Payment", and so on.
    """
    website = db.get(Website, payload.website_id)
    if website is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"website {payload.website_id} not found")

    project = Project(website_id=website.id, name=payload.name, description=payload.description)
    db.add(project)
    db.commit()
    return _project_payload(db, project)


def _project_payloads(db: Session, projects: list[Project]) -> list[ProjectOut]:
    """`_project_payload` for many projects in a fixed number of queries (R-R1).

    The same counts, grouped by project instead of asked once per row, so a
    page of 200 projects costs five queries rather than a thousand.
    """
    ids = [project.id for project in projects]
    if not ids:
        return []
    documents = dict(
        db.execute(
            sa.select(Document.project_id, sa.func.count())
            .where(Document.project_id.in_(ids))
            .group_by(Document.project_id)
        ).all()
    )
    segments = dict(
        db.execute(
            sa.select(Document.project_id, sa.func.count(SourceSegment.id))
            .join(SourceSegment, SourceSegment.document_id == Document.id)
            .where(Document.project_id.in_(ids))
            .group_by(Document.project_id)
        ).all()
    )
    screens = dict(
        db.execute(
            sa.select(
                FlowVersion.project_id,
                sa.func.jsonb_array_length(FlowVersion.artifact["screens"]),
            ).where(FlowVersion.project_id.in_(ids), FlowVersion.is_current)
        ).all()
    )
    cases = dict(
        db.execute(
            sa.select(
                TestCaseVersion.project_id,
                sa.func.jsonb_array_length(TestCaseVersion.artifact["qa"])
                + sa.func.jsonb_array_length(TestCaseVersion.artifact["developer"]),
            ).where(TestCaseVersion.project_id.in_(ids), TestCaseVersion.is_current)
        ).all()
    )
    websites = dict(
        db.execute(
            sa.select(Website.id, Website.name).where(
                Website.id.in_({project.website_id for project in projects})
            )
        ).all()
    )
    return [
        ProjectOut(
            id=project.id,
            website_id=project.website_id,
            website_name=websites.get(project.website_id, ""),
            name=project.name,
            description=project.description,
            status=project.status.value,
            created_at=project.created_at,
            document_count=documents.get(project.id, 0),
            segment_count=segments.get(project.id, 0),
            screen_count=screens.get(project.id) or 0,
            test_count=cases.get(project.id) or 0,
        )
        for project in projects
    ]


def _project_payload(db: Session, project: Project) -> ProjectOut:
    """One project's row: the batched builder, so list and detail never differ."""
    return _project_payloads(db, [project])[0]


@router.get(
    "/projects",
    response_model=list[ProjectOut],
    summary="List every testing scope, newest first",
)
def list_projects(db: DbSession, page: Page, response: Response) -> list[ProjectOut]:
    """Every project, for a client that has no project ID to start from.

    The counterpart to `list_websites`: the UI's landing page needs the list
    before it can route anywhere, and `get_project` can only answer once an ID
    is already known. Newest first, because that is the one a demo wants.

    Paged (`?limit=&offset=`, total in `X-Total-Count`), and counted with
    grouped queries rather than per row - see `_project_payloads`, which a test
    holds to the same answers as `_project_payload`.
    """
    query = (
        sa.select(Project)
        .join(Website.__table__, Website.id == Project.website_id)
        .order_by(Project.created_at.desc(), Project.id)
    )
    set_total(response, count_of(db, query))
    return _project_payloads(db, list(db.execute(page.apply(query)).scalars()))


@router.get(
    "/projects/{project_id}",
    response_model=ProjectOut,
    summary="Show a testing scope and what has been ingested into it",
)
def get_project(project_id: UUID, db: DbSession) -> ProjectOut:
    return _project_payload(db, _get_project(db, project_id))


# --- step 3: ingest ------------------------------------------------------------


def _content_kind(input_format: InputFormat | None) -> dict[str, str]:
    """The caller's content-kind marker, or nothing at all.

    Returned as a dict to splat so that omitting the field leaves
    `RawInput.metadata` byte-identical to what it was before this existed — the
    difference between an opt-in marker and a behaviour change for every
    existing input. Adapters already merge `raw.metadata` into the document, so
    no adapter needs to know this key exists.
    """
    return {"input_format": input_format.value} if input_format else {}


@router.post(
    "/ingest/text",
    response_model=IngestionOut,
    status_code=status.HTTP_201_CREATED,
    summary="Step 3a: ingest pasted text through the M2 pipeline",
)
def ingest_text(payload: IngestTextRequest, db: DbSession) -> IngestionOut:
    """Runs the existing ingestion service. No LLM is involved."""
    raw = RawInput(
        name=payload.filename,
        content=payload.text,
        declared_type=payload.source_type,
        metadata={"origin": "demo_api", **_content_kind(payload.input_format)},
    )
    return _ingest(db, project_id=payload.project_id, raw=raw)


@router.post(
    "/ingest/file",
    response_model=IngestionOut,
    status_code=status.HTTP_201_CREATED,
    summary="Step 3b: upload a document, a recorded walkthrough, or an audio file",
    description=(
        "**Documents** - PDF, DOCX, TXT, Markdown, a transcript "
        "(.vtt/.srt/.transcript) or JSON.\n\n"
        "**Recorded walkthrough** - a `*.walkthrough.json` capture written by "
        "`python -m app.walkthrough.record`.\n\n"
        "**Audio** - mp3, wav, m4a/mp4, aac, ogg/opus, flac or aiff. Audio is "
        "transcribed first and each utterance becomes one segment, keeping its "
        "timestamps, any speaker label the provider reported, and the spoken "
        "language. The transcript is never translated. Set `language_hint` when "
        "you already know what was spoken; `hinglish` is an application-level "
        "hint for Hindi/English code-switching, not a provider language code.\n\n"
        "No flow reconstruction happens here - this endpoint only produces "
        "SourceSegments."
    ),
)
def ingest_file(
    db: DbSession,
    project_id: Annotated[UUID, Form(description="Testing scope to ingest into")],
    file: Annotated[UploadFile, File(description="Document, walkthrough capture or audio")],
    transcriber: Transcriber,
    language_hint: Annotated[
        LanguageHint, Form(description="Audio only. Ignored for every other input.")
    ] = LanguageHint.AUTO,
    input_format: Annotated[
        InputFormat | None,
        Form(
            description=(
                "What the content is, when the file type does not say it. Set "
                "`transcript` for a recorded conversation circulated as a PDF, "
                "DOCX or text file. Leave unset for anything else. It does not "
                "change which adapter parses the upload."
            )
        ),
    ] = None,
) -> IngestionOut:
    """Audio is transcribed; everything else picks an adapter by name and type."""
    raw = RawInput(
        name=file.filename or "upload",
        content=_read_capped(file, _upload_limit()),
        media_type=file.content_type,
        metadata={
            "origin": "demo_api",
            "upload_filename": file.filename,
            **_content_kind(input_format),
        },
    )
    if is_audio_input(raw):
        # Metered per project: `IngestionService.ingest_audio` opens the budget
        # context itself, so every caller - not only this route - gets it.
        return _ingest_audio(
            db,
            project_id=project_id,
            raw=raw,
            transcriber=transcriber,
            language_hint=language_hint,
        )
    return _ingest(db, project_id=project_id, raw=raw)


# --- step 4: show what was persisted -------------------------------------------


@router.get(
    "/projects/{project_id}/documents",
    response_model=list[DocumentOut],
    summary="Step 4: documents ingested into this testing scope",
)
def list_documents(
    project_id: UUID, db: DbSession, page: Page, response: Response
) -> list[DocumentOut]:
    """Paged (`?limit=&offset=`, total in `X-Total-Count`); counts in one query."""
    _get_project(db, project_id)
    query = (
        sa.select(Document)
        .where(Document.project_id == project_id)
        .order_by(Document.created_at, Document.id)
    )
    set_total(response, count_of(db, query))
    documents = list(db.execute(page.apply(query)).scalars())
    counts = dict(
        db.execute(
            sa.select(SourceSegment.document_id, sa.func.count())
            .where(SourceSegment.document_id.in_([d.id for d in documents]))
            .group_by(SourceSegment.document_id)
        ).all()
    )
    return [
        _document_payload(db, document, count=counts.get(document.id, 0)) for document in documents
    ]


@router.get(
    "/projects/{project_id}/segments",
    response_model=ProjectSegmentsOut,
    summary="Step 5: segments, grouped under the document each came from",
)
def list_segments(
    project_id: UUID,
    db: DbSession,
    document_id: UUID | None = None,
) -> ProjectSegmentsOut:
    """Traceability: every segment keeps the canonical ID linking it to its document."""
    project = _get_project(db, project_id)

    query = sa.select(Document).where(Document.project_id == project_id)
    if document_id is not None:
        query = query.where(Document.id == document_id)
    documents = list(db.execute(query.order_by(Document.created_at)).scalars())
    if document_id is not None and not documents:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND,
            f"document {document_id} not found in project {project_id}",
        )

    # One query for every document's segments, not one per document (R-R1).
    by_document: dict[UUID, list[SourceSegment]] = {d.id: [] for d in documents}
    for row in db.execute(
        sa.select(SourceSegment)
        .where(SourceSegment.document_id.in_(list(by_document)))
        .order_by(SourceSegment.document_id, SourceSegment.ordinal)
    ).scalars():
        by_document[row.document_id].append(row)
    grouped = [
        DocumentSegmentsOut(
            document_id=document.id,
            filename=document.filename,
            source_type=document.source_type.value,
            segment_count=len(rows),
            segments=[_segment_payload(row) for row in rows],
        )
        for document in documents
        for rows in [by_document[document.id]]
    ]
    return ProjectSegmentsOut(
        project_id=project.id,
        project_name=project.name,
        document_count=len(grouped),
        segment_count=sum(group.segment_count for group in grouped),
        documents=grouped,
    )
