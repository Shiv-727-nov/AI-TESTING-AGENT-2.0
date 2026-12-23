"""Test-suite review, approval and Excel export endpoints (M6).

A thin HTTP layer over `app.testgen.review_service.TestSuiteReviewService`,
`app.testgen.approval_service.TestSuiteApprovalService` and
`app.testgen.export`, following `app.api.v1.review` — which does the same job
for M4's flow review. The router owns no business logic: it parses the request,
calls a service, maps that service's domain errors onto status codes, and
commits. It never resolves a version, never applies an edit, never validates
traceability or quality, never writes an audit row, never decides which suite
is approved and never builds a workbook row.

**No LLM.** Review, approval and export are decided and produced by rules, so
nothing here touches a provider, a prompt or a vendor SDK. Unlike `POST
/tests`, these endpoints need no API key, spend no tokens and make no network
call — the whole of M6 is free to run.

**Why a separate module.** These endpoints sit on the same resource family as
M5's (`/projects/{id}/tests/...`), but keeping them here leaves
`app.api.v1.tests` byte-identical, so M5's router and its tests stay exactly as
they were. It is the same reason `app.api.v1.review` is separate from
`app.api.v1.flow`.

**Transactions.** `app.db.get_db` yields a session and closes it without
committing, and the services deliberately only flush, so each write endpoint
commits once after its service returns. The read and export endpoints never
commit.

**Error mapping.** Each service raises a distinct type per failure mode, so the
boundary maps instead of re-checking: `NotFoundError` -> 404,
`VersionConflictError` -> 409, every other `AppError` -> 422. Mapping *by type*
is what makes this safe — `pydantic.ValidationError` is itself a `ValueError`,
so catching `ValueError` here would report a corrupt stored artifact as "not
found" rather than failing loudly.

404 keeps the plain-string detail M3's and M5's endpoints return; the other
domain failures return the structured, already-scrubbed `AppError.to_dict()`
payload, which carries codes, ids, paths and counts — never source text or a
credential.
"""

import json
from typing import Annotated
from uuid import UUID

import sqlalchemy as sa
from fastapi import APIRouter, Depends, Request, Response, status
from sqlalchemy.orm import Session

from app.api.failures import as_http_error
from app.config import get_settings
from app.core.auth import acting_as
from app.core.errors import AppError, NotFoundError
from app.db import get_db
from app.execution.configuration import resolve_settings
from app.execution.records import latest_execution_statuses
from app.execution.target import resolve_target
from app.models import Document as DocumentRow
from app.models import SourceSegment as SourceSegmentRow
from app.models.artifact import FlowVersion as FlowVersionRow
from app.schemas.flow import Flow
from app.schemas.source import SourceSegment as SourceSegmentSchema
from app.testgen.approval_service import TestSuiteApprovalService
from app.testgen.export import MEDIA_TYPE, build_workbook, export_filename
from app.testgen.phase2 import ExportTier, convert_suite
from app.testgen.phase2.export_contract import export_suite
from app.testgen.quality import review_warnings
from app.testgen.review_service import TestSuiteReviewService
from app.testgen.schemas import (
    ApprovedTestSuiteDetail,
    TestSuiteApprovalRequest,
    TestSuiteApprovalResponse,
    TestSuiteEditRequest,
    TestSuiteVersionDetail,
)
from app.testgen.suite_report import DEFAULT_BATCH_SIZE, build_suite_report

router = APIRouter(tags=["test-review"])

DbSession = Annotated[Session, Depends(get_db)]


def get_test_review_service() -> TestSuiteReviewService:
    """The edit service dependency.

    Constructing it is free: review needs no provider, no settings and no API
    key. Tests override this to observe the call.
    """
    return TestSuiteReviewService()


def get_test_approval_service() -> TestSuiteApprovalService:
    """The approval service dependency, on the same terms."""
    return TestSuiteApprovalService()


ReviewService = Annotated[TestSuiteReviewService, Depends(get_test_review_service)]
ApprovalService = Annotated[TestSuiteApprovalService, Depends(get_test_approval_service)]


@router.post(
    "/projects/{project_id}/tests/versions",
    response_model=TestSuiteVersionDetail,
    status_code=status.HTTP_201_CREATED,
    summary="Submit a reviewer's edited test suite as a new version",
)
def create_test_suite_version(
    request: Request,
    project_id: UUID,
    payload: TestSuiteEditRequest,
    db: DbSession,
    service: ReviewService,
) -> TestSuiteVersionDetail:
    """Record a human edit of the project's current test suite.

    The whole suite is submitted, not a patch, and it becomes a new immutable
    version with `origin = human_edited`. No LLM is called and no tokens are
    spent.

    Nothing is persisted unless every `screen_id` names a screen of the flow
    this suite is **pinned** to — the flow its lineage was generated against,
    not whatever is approved now — and the edit still honours the traceability
    contract, including not silently dropping source refs the parent version
    carried.

    The per-screen minimum and the M5.2 quality gate are deliberately **not**
    applied here: a reviewer must be able to save work in progress. They are
    re-applied when the suite is approved.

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
    "/projects/{project_id}/tests/approvals",
    response_model=TestSuiteApprovalResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Record a reviewer's verdict on the current test-suite version",
)
def create_test_suite_approval(
    request: Request,
    project_id: UUID,
    payload: TestSuiteApprovalRequest,
    db: DbSession,
    service: ApprovalService,
) -> TestSuiteApprovalResponse:
    """Approve, reject or request changes on one exact test-suite version.

    Writes an audit row and nothing else: the artifact is untouched, no new
    version is created, and no version is promoted or demoted. `version_no` is
    what the reviewer had on screen, so acting on a version that is no longer
    current is a 409 rather than a verdict recorded against the wrong
    artifact.

    **Approving** asserts the suite is fit to export, so it is refused with 422
    unless the artifact still reads back through its contract, carries both
    kinds of case, references only screens its pinned flow declares, satisfies
    traceability at its own origin, and passes the M5.2 quality gate.

    **Rejecting** and **requesting changes** apply none of those gates and do
    not even need the artifact to parse: a reviewer must be able to reject a
    suite precisely because it is wrong.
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
    "/projects/{project_id}/tests/approved",
    response_model=ApprovedTestSuiteDetail,
    summary="The test suite a reviewer has approved, with its approval",
)
def get_approved_test_suite(
    project_id: UUID,
    db: DbSession,
    service: ApprovalService,
) -> ApprovedTestSuiteDetail:
    """The approved artifact, which is not necessarily the newest one.

    A project may have been edited or regenerated since the approval; this
    returns what a human actually signed off, which is what the Excel export
    ships. Read-only: it never commits.
    """
    try:
        return service.approved_suite(db, project_id=project_id)
    except AppError as exc:
        raise as_http_error(exc, diagnose=False) from exc


@router.get(
    "/projects/{project_id}/tests/export",
    summary="Download the approved test suite as an Excel workbook",
    response_class=Response,
    responses={
        200: {
            "content": {MEDIA_TYPE: {"schema": {"type": "string", "format": "binary"}}},
            "description": "An .xlsx workbook: QA cases, developer tests and a summary.",
        },
        404: {"description": "No such project, or no approved test suite to export."},
    },
)
def export_approved_test_suite(
    project_id: UUID,
    db: DbSession,
    service: ApprovalService,
) -> Response:
    """The **approved** test suite as a downloadable `.xlsx` workbook.

    Three sheets — QA cases, developer tests, and a summary naming the project,
    the suite version, the approved flow version and who signed it off — with
    every case's `source_refs` carried through, so an exported test can still
    be traced back to the source segments that justified it.

    Exports the approved version, not the newest: if a suite has been edited or
    regenerated since approval, the signed-off artifact is what ships. 404 when
    nothing has been approved yet, naming approval as the missing step. No LLM
    is called.
    """
    try:
        approved = service.approved_suite(db, project_id=project_id, require_live_flow=True)
        project = _require_project_name(db, project_id)
    except AppError as exc:
        raise as_http_error(exc, diagnose=False) from exc

    workbook = build_workbook(
        approved.test_suite,
        project_name=project,
        suite_version_no=approved.version_no,
        flow_version_no=approved.flow_version_no,
        approved_by=approved.approval.actor,
        approved_at=approved.approval.created_at,
        approval_comment=approved.approval.comment,
    )
    filename = export_filename(project_name=project, suite_version_no=approved.version_no)
    return Response(
        content=workbook,
        media_type=MEDIA_TYPE,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


def _require_project_name(db: Session, project_id: UUID) -> str:
    """The project's name, for the workbook and the download filename.

    Read through the same `require_project` the services use, so an unknown
    project is the one `NotFoundError` this module maps rather than a second,
    differently-worded 404.
    """
    from app.flow.scope import require_project

    return require_project(db, project_id).name


@router.get(
    "/projects/{project_id}/tests/phase2",
    summary="Convert the approved test suite to the provisional Phase 2 runner JSON",
    responses={
        200: {"description": "The conversion report, or the runner artifact itself."},
        404: {"description": "No such project, or no approved test suite to convert."},
    },
)
def export_phase2_runner_input(
    project_id: UUID,
    db: DbSession,
    service: ApprovalService,
    download: bool = False,
    include_exploratory: bool = False,
) -> Response:
    """The **approved** suite as provisional Phase 2 runner input, plus diagnostics.

    A second artifact derived from the signed-off suite. Nothing is mutated: the
    stored suite, its approval, its traceability and the Excel export are
    untouched, and `app.testgen.phase2.convert_suite` is a pure function that
    calls no provider and executes nothing.

    Two representations of one conversion, because the runner contract cannot
    carry diagnostics:

    * `?download=true` serves the **artifact**: a bare JSON array of cases with
      only the contract's keys, as a file. Nothing else is in it.
    * the default serves the **report**: every canonical case with its
      conversion status, its readiness and the criteria behind it, the segments
      behind each converted action, the gaps a human still owes, and the
      capabilities of the runner it was converted for.

    **What the artifact holds.** Execution-ready cases: a URL, every step the
    canonical case described, and at least one assertion that verifies its
    objective. `?include_exploratory=true` adds the cases whose steps are
    faithful but whose expected result no assertion can express - they run and
    collect evidence, and they cannot fail for the right reason, so they are
    asked for rather than assumed. Everything else stays out of both and is
    reported: a case missing a step performs a different test.

    404 when nothing has been approved, naming approval as the missing step,
    exactly as the workbook export does.
    """
    try:
        approved = service.approved_suite(db, project_id=project_id, require_live_flow=True)
        flow = _require_pinned_flow(db, approved)
        segments = _project_segments(db, project_id)
    except AppError as exc:
        raise as_http_error(exc, diagnose=False) from exc

    tier = ExportTier.WITH_EXPLORATORY if include_exploratory else ExportTier.EXECUTION_READY
    # The same project target the readiness view and the dispatch resolve, so
    # the artifact a reviewer downloads cannot name a different URL from the
    # one a run would use.
    target = resolve_target(db, project_id=project_id)
    report = convert_suite(
        approved.test_suite,
        flow,
        segments,
        fallback_target=target.fallback,
        policy=resolve_settings(db, project_id=project_id, settings=get_settings()).authentication,
    )

    if download:
        suffix = "-with-exploratory" if include_exploratory else ""
        filename = f"phase2-tests-v{approved.version_no}{suffix}.json"
        return Response(
            content=json.dumps(report.artifact(tier), indent=2),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    return Response(
        content=json.dumps(
            {
                "project_id": str(project_id),
                "suite_version_no": approved.version_no,
                "flow_version_no": approved.flow_version_no,
                **report.to_dict(tier),
            },
            indent=2,
        ),
        media_type="application/json",
    )


@router.get(
    "/projects/{project_id}/tests/execution-export",
    summary="The approved suite in the execution-export shape",
    responses={
        200: {"description": "Every QA case with its locators, assertions and readiness."},
        404: {"description": "No such project, or no approved test suite."},
    },
)
def test_suite_execution_export(
    project_id: UUID,
    db: DbSession,
    service: ApprovalService,
    download: bool = False,
) -> Response:
    """Every case as one object, with every field an executor needs.

    **Why this exists.** Three artifacts were each a different true shape, and
    a reader who wanted "the test case" got whichever they downloaded: the
    canonical suite is the *authoring* contract and carries prose actions and a
    control's name, the runner payload carries only keys the runner reads, and
    the conversion report splits both across four blocks. The JSON this screen
    offered served the first, so every exported case appeared to have no URL,
    no selector and no typed assertion - because by design it does not.

    This is the fourth shape and the one an executor consumes. It is built from
    the same `convert_suite` call the dispatch makes, with the same
    authentication policy and the same resolved target, so an exported case and
    the case a run would dispatch cannot differ.

    **Every case is present, whatever its readiness.** A `NEEDS_LOCATOR` case
    is exported with its steps and an empty selector on the step that has none,
    plus `missing_execution_fields` naming it - a consumer must be able to see
    *what* is missing, which it cannot do if unconverted cases are omitted or
    shaped differently. `executable` is the gate's own verdict, so nothing here
    invites a run the gate refuses.
    """
    try:
        approved = service.approved_suite(db, project_id=project_id, require_live_flow=True)
        flow = _require_pinned_flow(db, approved)
        segments = _project_segments(db, project_id)
    except AppError as exc:
        raise as_http_error(exc, diagnose=False) from exc

    target = resolve_target(db, project_id=project_id)
    report = convert_suite(
        approved.test_suite,
        flow,
        segments,
        fallback_target=target.fallback,
        policy=resolve_settings(db, project_id=project_id, settings=get_settings()).authentication,
    )
    payload = export_suite(
        report,
        developer_cases=approved.test_suite.developer,
        project_id=str(project_id),
        suite_version_no=approved.version_no,
        flow_version_no=approved.flow_version_no,
    )

    if download:
        filename = f"execution-tests-v{approved.version_no}.json"
        return Response(
            content=json.dumps(payload, indent=2),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )
    return Response(content=json.dumps(payload, indent=2), media_type="application/json")


@router.get(
    "/projects/{project_id}/tests/report",
    summary="The approved suite as the specification's nine report sections",
    responses={
        200: {"description": "The report."},
        404: {"description": "No such project, or no approved test suite."},
    },
)
def test_suite_report(
    project_id: UUID,
    db: DbSession,
    service: ApprovalService,
    batch: int = 1,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> Response:
    """Sections 1-9 of the specification's report, for the **approved** suite.

    Scenario understanding, requirements and assumptions, test design, the
    cases, the coverage matrix, duplicate analysis, unresolved questions,
    execution readiness and a final summary - each built from stored artifacts:
    the suite a reviewer signed off, the flow it was generated against, that
    flow's cited segments, the quality gate's advisory findings and the Phase 2
    conversion.

    **Read-only and free.** No provider is called, nothing is written, and the
    same request always answers the same way. Expansion is *planned* in section
    7 and never performed: generating further cases is a separate request
    against the project's own call budget.

    `batch` and `batch_size` page section 4 only - the other sections describe
    the whole suite, because a coverage matrix for a tenth of a suite would
    mislead. Nothing is silently truncated: section 4 always says which batch
    of how many it is, and the whole canonical artifact remains available from
    `/tests/approved`.

    Section 9's `executed` count and execution statuses come from the
    execution records of **this** approved version, so a report of a suite
    nobody has run still says zero. The stored suite is unchanged either way:
    its cases keep `NOT_RUN`, and the overlay happens in the report only.

    404 when nothing has been approved, naming approval as the missing step,
    exactly as the other exports do.
    """
    try:
        approved = service.approved_suite(db, project_id=project_id)
        flow = _require_pinned_flow(db, approved)
        segments = _project_segments(db, project_id)
        project_name = _require_project_name(db, project_id)
    except AppError as exc:
        raise as_http_error(exc, diagnose=False) from exc

    suite = approved.test_suite
    cited = {
        case.test_id: [
            segment.text
            for segment in segments
            if segment.segment_id in {ref.segment_id for ref in case.source_refs}
        ]
        for case in suite.qa
    }
    report = build_suite_report(
        suite,
        flow,
        segments,
        convert_suite(
            suite,
            flow,
            segments,
            fallback_target=resolve_target(db, project_id=project_id).fallback,
            policy=resolve_settings(
                db, project_id=project_id, settings=get_settings()
            ).authentication,
        ),
        project_name=project_name,
        suite_version_no=approved.version_no,
        flow_version_no=approved.flow_version_no,
        approved=True,
        documents=_document_names(db, project_id),
        batch=batch,
        batch_size=batch_size,
        warnings=review_warnings(suite, cited),
        # What execution recorded for this approved version, if anything has
        # run it. Read-only and version-scoped: an earlier version's results
        # are not this version's, and a suite nobody has run reports zero.
        executions=latest_execution_statuses(
            db, project_id=project_id, suite_version_no=approved.version_no
        ),
    )
    return Response(
        content=json.dumps({"project_id": str(project_id), **report}, indent=2),
        media_type="application/json",
    )


def _document_names(db: Session, project_id: UUID) -> list[str]:
    """The project's uploaded filenames, for section 1's scenario summary."""
    rows = db.execute(
        sa.select(DocumentRow.filename)
        .where(DocumentRow.project_id == project_id)
        .order_by(DocumentRow.created_at)
    ).scalars()
    return list(rows)


def _require_pinned_flow(db: Session, approved: ApprovedTestSuiteDetail) -> Flow:
    """The flow version the approved suite was generated against.

    The pinned one, never the project's current flow: a case's `screen_id`
    names a screen of the flow it was written for, and resolving it against a
    newer flow would answer with a different application.
    """
    row = db.get(FlowVersionRow, approved.flow_version_id)
    if row is None:  # pragma: no cover - the pin is a foreign key
        raise NotFoundError(
            "the flow version this suite was generated against is missing",
            details={"flow_version_id": str(approved.flow_version_id)},
        )
    return Flow.model_validate(row.artifact)


def _project_segments(db: Session, project_id: UUID) -> list[SourceSegmentSchema]:
    """Every segment of the project, in the order generation read them.

    The same ordering `app.testgen.service._load_segments` uses, so the
    evidence index is built from the same catalogue in the same sequence and
    the conversion stays deterministic.
    """
    rows = db.execute(
        sa.select(SourceSegmentRow)
        .join(DocumentRow, DocumentRow.id == SourceSegmentRow.document_id)
        .where(DocumentRow.project_id == project_id)
        .order_by(DocumentRow.created_at, DocumentRow.id, SourceSegmentRow.ordinal)
    ).scalars()
    return [
        SourceSegmentSchema.model_validate(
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
        for row in rows
    ]
