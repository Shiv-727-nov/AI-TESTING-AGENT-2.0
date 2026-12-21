"""Flow reconstruction endpoints (M3).

A thin HTTP layer over `app.flow.service.FlowReconstructionService`. The router
owns no business logic: it never builds a prompt, never calls a provider, never
validates traceability, and never constructs a `FlowVersion`. Those belong to
the service, which also owns `ProcessingRun`, the `llm_calls` audit row, and
`is_current` promotion.

**Transactions.** `app.db.get_db` yields a session and closes it without
committing, and the service deliberately only flushes, so the router commits
once after a successful reconstruction — the same convention
`app.demo.router` already uses after calling the ingestion service. Read-only
endpoints never commit.

**Error mapping.** Not-found and invalid-scope conditions are checked
explicitly here rather than by catching `ValueError` from the service, so a
genuine bug surfacing as `ValueError` is never silently turned into a 404.
Domain failures are returned as the structured, already-scrubbed
`AppError.to_dict()` payload: it carries codes, ids, paths and counts, never a
prompt, source text or credential.
"""

from typing import Annotated
from uuid import UUID

import sqlalchemy as sa
from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from app.api.failures import as_http_error, recording_failure
from app.core.auth import acting_as
from app.core.errors import AppError
from app.db import get_db
from app.flow.schemas import (
    FlowVersionDetail,
    FlowVersionSummary,
    ReconstructRequest,
    ReconstructResponse,
    summarize_flow,
)
from app.flow.service import FlowReconstructionService
from app.flow.source_coverage import audit_source_coverage
from app.flow.traceability import Origin
from app.models.artifact import FlowVersion
from app.models.document import Document, SourceSegment
from app.models.project import Project
from app.schemas.flow import Flow

router = APIRouter(tags=["flow"])

DbSession = Annotated[Session, Depends(get_db)]


def get_flow_service() -> FlowReconstructionService:
    """The service dependency.

    Constructing it is cheap and needs no API key — the provider is resolved
    lazily on first use. Tests override this to inject a fake provider.
    """
    return FlowReconstructionService()


FlowService = Annotated[FlowReconstructionService, Depends(get_flow_service)]


def _get_project(db: Session, project_id: UUID) -> Project:
    project = db.get(Project, project_id)
    if project is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"project {project_id} not found")
    return project


def _check_documents(db: Session, project_id: UUID, document_ids: list[UUID] | None) -> None:
    """Reject documents that do not belong to this project, as 404.

    Checked here so the router never has to catch the service's `ValueError`,
    which would risk masking an unrelated bug.
    """
    if not document_ids:
        return
    owned = set(
        db.execute(
            sa.select(Document.id).where(
                Document.project_id == project_id, Document.id.in_(document_ids)
            )
        ).scalars()
    )
    missing = [str(document_id) for document_id in document_ids if document_id not in owned]
    if missing:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND,
            f"documents {sorted(missing)} not found in project {project_id}",
        )


def _summary(row: FlowVersion, flow: Flow) -> FlowVersionSummary:
    """ORM row + parsed artifact -> the version summary contract."""
    return FlowVersionSummary(
        id=row.id,
        version_no=row.version_no,
        parent_version_id=row.parent_version_id,
        origin=Origin(row.origin.value),
        is_current=row.is_current,
        created_by=row.created_by,
        created_at=row.created_at,
        **summarize_flow(flow),
    )


def _detail(row: FlowVersion) -> FlowVersionDetail:
    """Stored artifacts are read back through the `Flow` contract, never raw."""
    flow = Flow.model_validate(row.artifact)
    return FlowVersionDetail(**_summary(row, flow).model_dump(), flow=flow)


@router.post(
    "/projects/{project_id}/process",
    response_model=ReconstructResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Reconstruct the project's flow from its ingested source segments",
)
def process_project(
    request: Request,
    project_id: UUID,
    payload: ReconstructRequest,
    db: DbSession,
    service: FlowService,
) -> ReconstructResponse:
    """Run one flow reconstruction and persist an immutable `FlowVersion`.

    Synchronous: the request lasts as long as the provider call. Nothing is
    persisted unless the generated flow validates *and* every cited segment
    belongs to this project.
    """
    # R-01: recorded under the authenticated actor, never a name the body claims.
    payload = payload.model_copy(update={"created_by": acting_as(request, payload.created_by)})
    _get_project(db, project_id)
    _check_documents(db, project_id, payload.document_ids)

    # R-R10: the failure contract lives in `app.api.failures` - roll back,
    # record the run as failed, map the error - written once for both routes.
    # The commit is inside the block, so a failing commit is a failed run too.
    try:
        with recording_failure(db, service):
            result = service.reconstruct(
                db,
                project_id=project_id,
                document_ids=payload.document_ids,
                created_by=payload.created_by,
            )
            db.commit()
    except AppError as exc:
        raise as_http_error(exc) from exc
    return result


@router.get(
    "/projects/{project_id}/flow",
    response_model=FlowVersionDetail,
    summary="The project's current flow",
)
def get_current_flow(project_id: UUID, db: DbSession) -> FlowVersionDetail:
    _get_project(db, project_id)
    row = db.execute(
        sa.select(FlowVersion).where(FlowVersion.project_id == project_id, FlowVersion.is_current)
    ).scalar_one_or_none()
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"project {project_id} has no current flow")
    return _detail(row)


@router.get(
    "/projects/{project_id}/flow/source-coverage",
    summary="What happened to every source segment, for one flow version",
)
def get_flow_source_coverage(
    project_id: UUID,
    db: DbSession,
    version_no: int | None = None,
) -> dict[str, object]:
    """Account for every source segment against a flow. Read-only and free.

    **Why this exists as its own endpoint.** A real approved flow reported
    38/38 claims cited, 100% claim coverage and 54.84% *segment* coverage, and
    neither number could tell a reviewer whether the uncited 14 were page
    headers or requirements. Claim coverage cannot answer it - it only measures
    claims that exist - and driving segment coverage to 100% would mean citing a
    footer as an application rule, which is fabrication.

    So this classifies every segment by the role its text plays and reports
    uncited ones only where the role means the flow owed something. See
    `app.flow.source_coverage` for the four distinct metrics and why they are
    kept apart.

    Advisory by design: it contacts no provider, writes nothing, and **cannot
    fail a flow**. A missing requirement is a review finding, and the existing
    edit/approve workflow is where it is acted on - which also makes this safe
    to run against an already approved version without touching it.

    `version_no` defaults to the current version. 404 when the project or that
    version does not exist.
    """
    _get_project(db, project_id)
    statement = sa.select(FlowVersion).where(FlowVersion.project_id == project_id)
    statement = (
        statement.where(FlowVersion.version_no == version_no)
        if version_no is not None
        else statement.where(FlowVersion.is_current)
    )
    row = db.execute(statement).scalar_one_or_none()
    if row is None:
        wanted = f"version {version_no}" if version_no is not None else "a current flow"
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"project {project_id} has no {wanted}")

    segments = list(
        db.execute(
            sa.select(SourceSegment)
            .join(Document, Document.id == SourceSegment.document_id)
            .where(Document.project_id == project_id)
            .order_by(Document.created_at, Document.id, SourceSegment.ordinal)
        ).scalars()
    )
    report = audit_source_coverage(segments, row.artifact)
    return {
        "project_id": str(project_id),
        "flow_version_id": str(row.id),
        "flow_version_no": row.version_no,
        **report.to_dict(),
    }


@router.get(
    "/projects/{project_id}/flow/versions",
    response_model=list[FlowVersionSummary],
    summary="Flow version history, oldest first",
)
def list_flow_versions(project_id: UUID, db: DbSession) -> list[FlowVersionSummary]:
    """Ordered by `version_no` ascending, which is unique per project."""
    _get_project(db, project_id)
    rows = db.execute(
        sa.select(FlowVersion)
        .where(FlowVersion.project_id == project_id)
        .order_by(FlowVersion.version_no)
    ).scalars()
    return [_summary(row, Flow.model_validate(row.artifact)) for row in rows]


@router.get(
    "/projects/{project_id}/flow/versions/{version_no}",
    response_model=FlowVersionDetail,
    summary="One flow version, with its artifact",
)
def get_flow_version(project_id: UUID, version_no: int, db: DbSession) -> FlowVersionDetail:
    _get_project(db, project_id)
    row = db.execute(
        sa.select(FlowVersion).where(
            FlowVersion.project_id == project_id, FlowVersion.version_no == version_no
        )
    ).scalar_one_or_none()
    if row is None:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND,
            f"project {project_id} has no flow version {version_no}",
        )
    return _detail(row)
