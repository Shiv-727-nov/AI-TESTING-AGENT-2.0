"""Reading the source evidence behind a reference.

Four routes, all read-only, all scoped to a project the same way every other
v1 route is — `/projects/{project_id}/...` with the project loaded first, so a
missing or foreign project is a 404 before anything else happens:

* `GET  /projects/{id}/evidence/segments/{segment_id}` — one segment's stored
  text and source location, for a client that has a single reference in hand.
* `POST /projects/{id}/evidence/segments` — the same for up to
  `MAX_BULK_SEGMENTS` ids in one request, in the order asked, with each failure
  reported individually. A `POST` for a read because the request carries a list
  of ids: putting dozens of them in a query string runs into URL length limits
  and makes them awkward to log safely.
* `GET  /projects/{id}/evidence/flow/versions/{version_no}` — every claim in one
  stored flow version with its references resolved, plus the reverse index of
  which claims cite each segment.
* `GET  /projects/{id}/evidence/tests/versions/{version_no}` — the same for a
  stored test suite, which closes the chain from source to test case.

Nothing here writes. A read never touches the flow or the segment it read,
which is what makes it safe to call from a panel on every selection.
"""

from typing import Annotated
from uuid import UUID

import sqlalchemy as sa
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import Field
from sqlalchemy.orm import Session

from app.db import get_db
from app.evidence.resolver import SourceEvidenceResolver
from app.models import FlowVersion, Project, TestCaseVersion
from app.schemas.common import ContractModel, Identifier
from app.schemas.evidence import (
    MAX_BULK_SEGMENTS,
    EvidenceResolution,
    FlowEvidenceMap,
    ResolvedSegment,
)
from app.schemas.flow import Flow
from app.schemas.testing import TestSuite

router = APIRouter(tags=["evidence"])

DbSession = Annotated[Session, Depends(get_db)]


def _get_project(db: Session, project_id: UUID) -> Project:
    """The same guard the flow routes use, so scoping cannot drift between them."""
    project = db.get(Project, project_id)
    if project is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"project {project_id} not found")
    return project


class SegmentLookupRequest(ContractModel):
    """A bounded list of segment ids to resolve.

    The bound is enforced by the schema rather than by the handler, so an
    oversized request is a 422 with the limit named — not a slow query that
    eventually returns.
    """

    segment_ids: list[Identifier] = Field(
        min_length=1,
        max_length=MAX_BULK_SEGMENTS,
        description=f"Between 1 and {MAX_BULK_SEGMENTS} segment ids.",
    )


@router.get(
    "/projects/{project_id}/evidence/segments/{segment_id}",
    response_model=ResolvedSegment,
    summary="One source segment's stored text and location",
)
def get_segment(project_id: UUID, segment_id: str, db: DbSession) -> ResolvedSegment:
    """404 when the segment is not this project's, whether or not it exists.

    The single-segment route collapses `not_found` and `forbidden` into one 404
    deliberately: on a REST resource the status *is* the answer, and two
    different statuses would make the route an existence oracle for ids outside
    the caller's project. The bulk route reports the distinction, because there
    the caller already holds the reference and is debugging a specific artifact.
    """
    _get_project(db, project_id)
    resolution = SourceEvidenceResolver().resolve(
        db, project_id=project_id, segment_ids=[segment_id]
    )
    if not resolution.resolved:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND,
            f"segment {segment_id} is not available in project {project_id}",
        )
    return resolution.resolved[0]


@router.post(
    "/projects/{project_id}/evidence/segments",
    response_model=EvidenceResolution,
    summary="Resolve several source segments at once",
)
def resolve_segments(
    project_id: UUID, payload: SegmentLookupRequest, db: DbSession
) -> EvidenceResolution:
    """Order is the caller's; every failure is named with its reason."""
    _get_project(db, project_id)
    return SourceEvidenceResolver().resolve(
        db, project_id=project_id, segment_ids=payload.segment_ids
    )


@router.get(
    "/projects/{project_id}/evidence/flow/versions/{version_no}",
    response_model=FlowEvidenceMap,
    summary="Resolved evidence for every claim in one flow version",
)
def get_flow_evidence(project_id: UUID, version_no: int, db: DbSession) -> FlowEvidenceMap:
    """Every claim's references, resolved, plus the reverse index.

    Reads the stored artifact through the `Flow` contract, as the flow routes
    do, so an artifact that no longer validates fails loudly here too rather
    than being half-rendered.
    """
    _get_project(db, project_id)
    row = db.execute(
        sa.select(FlowVersion).where(
            FlowVersion.project_id == project_id,
            FlowVersion.version_no == version_no,
        )
    ).scalar_one_or_none()
    if row is None:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND,
            f"project {project_id} has no flow version {version_no}",
        )
    return SourceEvidenceResolver().trace_flow(
        db,
        project_id=project_id,
        flow=Flow.model_validate(row.artifact),
        version_no=row.version_no,
    )


@router.get(
    "/projects/{project_id}/evidence/tests/versions/{version_no}",
    response_model=FlowEvidenceMap,
    summary="Resolved evidence for every case in one test-suite version",
)
def get_test_evidence(project_id: UUID, version_no: int, db: DbSession) -> FlowEvidenceMap:
    """The downstream half of the chain: which source supports which test case.

    No schema change was needed for this. `TestCase.source_refs` already exists
    and `app.testgen.traceability` already has its own claim walker, so a test
    case's evidence resolves through exactly the machinery a screen's does —
    the same envelope, the same verified spans, the same provenance, and the
    same reverse index of which cases rest on a given segment.
    """
    _get_project(db, project_id)
    row = db.execute(
        sa.select(TestCaseVersion).where(
            TestCaseVersion.project_id == project_id,
            TestCaseVersion.version_no == version_no,
        )
    ).scalar_one_or_none()
    if row is None:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND,
            f"project {project_id} has no test suite version {version_no}",
        )
    return SourceEvidenceResolver().trace_tests(
        db,
        project_id=project_id,
        suite=TestSuite.model_validate(row.artifact),
        version_no=row.version_no,
    )
