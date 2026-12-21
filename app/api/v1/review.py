"""Human flow review and approval endpoints (M4).

A thin HTTP layer over `app.flow.review_service.FlowReviewService` and
`app.flow.approval_service.FlowApprovalService`, following `app.api.v1.flow`.
The router owns no business logic: it parses the request, calls a service,
maps that service's domain errors onto status codes, and commits. It never
resolves a version, never applies an edit, never validates traceability,
never writes an audit row and never constructs a flow version — the services
own review validation (`app.flow.review`), approval, and version promotion
(`app.flow.versioning`), and no lookup they perform is repeated here.

**No LLM.** Human review is decided by rules, not by a model, so nothing here
touches a provider, a prompt or a vendor SDK — unlike `POST /process`, these
endpoints need no API key and make no network call.

**Why a separate module.** The edit endpoint sits on the same resource family
as M3's read endpoints (`/projects/{id}/flow/versions`, by `POST` rather than
`GET`), but keeping it here leaves `app/api/v1/flow.py` untouched, so M3's
router and its tests — including the one asserting that file commits exactly
once — stay exactly as they were.

**Transactions.** `app.db.get_db` yields a session and closes it without
committing, and the services deliberately only flush, so each write endpoint
commits once after its service returns — the same convention
`app.api.v1.flow` and `app.demo.router` already use. The read endpoints -
`GET .../flow/approved` and `POST .../flow/validate`, which is a read in spite
of its method because it carries a document in its body - never commit.

**Error mapping.** Each service raises a distinct type per failure mode, so the
boundary maps instead of re-checking: `NotFoundError` -> 404,
`VersionConflictError` -> 409, `TraceabilityError` and any other `AppError` ->
422. Mapping *by type* is what makes this safe — `pydantic.ValidationError` is
itself a `ValueError`, so catching `ValueError` here would report a corrupt
stored artifact as "not found" rather than failing loudly, which is the risk
`app.api.v1.flow` avoids by pre-checking instead.

404 keeps the plain-string detail M3's endpoints return; the other domain
failures return the structured, already scrubbed `AppError.to_dict()` payload,
which carries codes, ids, paths and counts — never source text or a
credential.
"""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Request, status
from sqlalchemy.orm import Session

from app.api.failures import as_http_error
from app.core.auth import acting_as
from app.core.errors import AppError
from app.db import get_db
from app.flow.approval_service import FlowApprovalService
from app.flow.review_service import FlowReviewService
from app.flow.schemas import (
    ApprovalRequest,
    ApprovalResponse,
    ApprovedFlowDetail,
    FlowEditRequest,
    FlowValidationRequest,
    FlowValidationResponse,
    FlowVersionDetail,
)

router = APIRouter(tags=["review"])

DbSession = Annotated[Session, Depends(get_db)]


def get_review_service() -> FlowReviewService:
    """The edit service dependency.

    Constructing it is free: review needs no provider, no settings and no API
    key. Tests override this to observe the call.
    """
    return FlowReviewService()


def get_approval_service() -> FlowApprovalService:
    """The approval service dependency, on the same terms."""
    return FlowApprovalService()


ReviewService = Annotated[FlowReviewService, Depends(get_review_service)]
ApprovalService = Annotated[FlowApprovalService, Depends(get_approval_service)]


@router.post(
    "/projects/{project_id}/flow/validate",
    response_model=FlowValidationResponse,
    summary="Validate a candidate flow edit without saving it",
)
def validate_flow_edit(
    project_id: UUID,
    payload: FlowValidationRequest,
    db: DbSession,
    service: ReviewService,
) -> FlowValidationResponse:
    """Judge a candidate edit and write nothing.

    The verdict a save would reach, reached without saving. Until now the
    problems were only reachable by attempting `POST .../flow/versions` and
    reading the 422, which meant a reviewer could not check work in progress
    without trying to commit it.

    **A failing candidate is a 200, not a 422.** `ok` says whether a save would
    be accepted, and `report` carries the same `TraceabilityReport` the save
    path's 422 already returns - each problem naming its `kind`, its `path`,
    the `segment_id` where there is one, and a readable `detail`. Finding
    problems is this endpoint succeeding, so a review UI can call it freely
    without treating an ordinary editing state as a failure.

    The two preconditions a save has still apply, because a verdict against the
    wrong parent is worthless: an unknown project or version is 404, and a
    `base_version_no` that has been superseded is 409.

    **Nothing is written and nothing is approved.** No version, no approval
    record, no processing run, no provider call - so, unlike the save endpoint,
    this one does not commit.
    """
    try:
        return service.validate_candidate(db, project_id=project_id, request=payload)
    except AppError as exc:
        raise as_http_error(exc, diagnose=False) from exc


@router.post(
    "/projects/{project_id}/flow/versions",
    response_model=FlowVersionDetail,
    status_code=status.HTTP_201_CREATED,
    summary="Submit a reviewer's edited flow as a new version",
)
def create_flow_version(
    request: Request,
    project_id: UUID,
    payload: FlowEditRequest,
    db: DbSession,
    service: ReviewService,
) -> FlowVersionDetail:
    """Record a human edit of the project's current flow.

    The whole document is submitted, not a patch, and it becomes a new
    immutable version with `origin = human_edited`. Nothing is persisted
    unless the edit still honours the traceability contract — in particular it
    may not silently drop source refs the parent version carried.

    `base_version_no` is the version the reviewer was editing: if it is no
    longer current the edit is refused with 409 rather than overwriting
    someone else's work.
    """
    # R-01: recorded under the authenticated actor, never a name the body claims.
    payload = payload.model_copy(update={"created_by": acting_as(request, payload.created_by)})
    try:
        result = service.submit_edit(db, project_id=project_id, request=payload)
    except AppError as exc:
        raise as_http_error(exc, diagnose=False) from exc

    # The session dependency does not commit and the service only flushes, so
    # the successful unit of work is committed here.
    db.commit()
    return result


@router.post(
    "/projects/{project_id}/flow/approvals",
    response_model=ApprovalResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Record a reviewer's verdict on the current flow version",
)
def create_flow_approval(
    request: Request,
    project_id: UUID,
    payload: ApprovalRequest,
    db: DbSession,
    service: ApprovalService,
) -> ApprovalResponse:
    """Approve, reject or request changes on one exact flow version.

    Writes an audit row and nothing else: the artifact is untouched, no new
    version is created, and no version is promoted or demoted. `version_no` is
    what the reviewer had on screen, so acting on a version that is no longer
    current is a 409 rather than a verdict recorded against the wrong
    artifact.

    Approving a flow that no longer satisfies the traceability contract is
    refused with 422; rejecting one is not, because a reviewer must be able to
    reject a flow precisely because it is wrong.
    """
    # R-01: recorded under the authenticated actor, never a name the body claims.
    payload = payload.model_copy(update={"actor": acting_as(request, payload.actor)})
    try:
        result = service.submit_approval(db, project_id=project_id, request=payload)
    except AppError as exc:
        raise as_http_error(exc, diagnose=False) from exc

    db.commit()
    return result


@router.get(
    "/projects/{project_id}/flow/approved",
    response_model=ApprovedFlowDetail,
    summary="The flow a reviewer has approved, with its approval",
)
def get_approved_flow(
    project_id: UUID,
    db: DbSession,
    service: ApprovalService,
) -> ApprovedFlowDetail:
    """The approved artifact, which is not necessarily the newest one.

    A project may have been edited or regenerated since the approval; this
    returns what a human actually signed off, which is what downstream test
    generation consumes. Read-only: it never commits.
    """
    try:
        return service.approved_flow(db, project_id=project_id)
    except AppError as exc:
        raise as_http_error(exc, diagnose=False) from exc
