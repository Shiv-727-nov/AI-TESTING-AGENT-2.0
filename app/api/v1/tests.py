"""Test generation and test-suite read endpoints (M5).

A thin HTTP layer over `app.testgen.service.TestGenerationService`. The router
owns no business logic: it never builds a prompt, never calls a provider, never
validates traceability or screen references, never constructs a
`TestCaseVersion`, and never decides which flow is approved. Those belong to
the service, which also owns the `ProcessingRun`, the `llm_calls` audit rows,
and `is_current` promotion.

**Why a separate module.** The endpoints sit on the same resource family as
M3's (`/projects/{id}/...`), but keeping them here leaves `app.api.v1.flow` and
`app.api.v1.review` byte-identical, so M3's and M4's routers and their tests —
including the one asserting the flow router commits exactly once — stay exactly
as they were.

**The generation gate is not enforced here.** Whether a project has an approved
flow is the service's question, answered through
`app.flow.approval_service.FlowApprovalService`, and it raises `NotFoundError`
when the answer is no. The router maps that onto 404 rather than re-deriving
it: a second copy of the gate is a second thing that can disagree with the
first. `projects.status` is read by neither.

**Reading.** Every read goes through `app.testgen.versioning`, which is the
`TestCaseVersion` binding of the artifact-generic core in
`app.artifacts.versioning`, and every stored artifact is read back through the
`TestSuite` contract rather than returned raw. Reads are project-scoped, so one
project can never see another's versions.

**Transactions.** `app.db.get_db` yields a session and closes it without
committing, and the service deliberately only flushes, so this router commits
once after a successful generation — the same convention `app.api.v1.flow`,
`app.api.v1.review` and `app.demo.router` already use. The read endpoints never
commit.

**Error mapping.** The project is checked explicitly here, so an unknown
project is a 404 with the plain-string detail M3's endpoints return. Domain
failures are returned as the structured, already-scrubbed `AppError.to_dict()`
payload: it carries codes, ids, paths and counts, never a prompt, source text
or credential. Mapping *by type* is what makes this safe — catching `ValueError`
would also swallow `pydantic.ValidationError` and report a corrupt stored
artifact as "not found".

**Not here yet:** test-suite review, test-suite approval, and Excel export.
"""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from app.api.failures import as_http_error, recording_failure
from app.core.auth import acting_as
from app.core.errors import (
    AppError,
    NotFoundError,
)
from app.db import get_db
from app.models.artifact import TestCaseVersion
from app.models.project import Project
from app.schemas.testing import TestSuite
from app.testgen.schemas import (
    GenerateTestsRequest,
    GenerateTestsResponse,
    TestGenPreflight,
    TestSuiteVersionDetail,
    TestSuiteVersionSummary,
)
from app.testgen.service import TestGenerationService
from app.testgen.versioning import current_version, get_version, list_versions, version_summary

router = APIRouter(tags=["tests"])

DbSession = Annotated[Session, Depends(get_db)]


def get_testgen_service() -> TestGenerationService:
    """The service dependency.

    Constructing it is cheap and needs no API key — the provider is resolved
    lazily on first use. Tests override this to inject a fake provider, which
    is how the endpoint tests run without a network.
    """
    return TestGenerationService()


TestGenService = Annotated[TestGenerationService, Depends(get_testgen_service)]


def _get_project(db: Session, project_id: UUID) -> Project:
    project = db.get(Project, project_id)
    if project is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"project {project_id} not found")
    return project


def _detail(row: TestCaseVersion) -> TestSuiteVersionDetail:
    """Stored artifacts are read back through the `TestSuite` contract, never raw."""
    suite = TestSuite.model_validate(row.artifact)
    return TestSuiteVersionDetail(**version_summary(row, suite).model_dump(), test_suite=suite)


@router.post(
    "/projects/{project_id}/tests",
    response_model=GenerateTestsResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Generate QA and developer test cases from the project's approved flow",
)
def generate_tests(
    request: Request,
    project_id: UUID,
    payload: GenerateTestsRequest,
    db: DbSession,
    service: TestGenService,
) -> GenerateTestsResponse:
    """Run one test generation and persist an immutable `TestCaseVersion`.

    Synchronous: the request lasts as long as the provider call. The flow used
    is the one a human **approved**, which is not necessarily the current one.

    Nothing is persisted unless the generated suite is fully traceable to this
    project's segments, references only screens the approved flow declares, and
    carries both QA and developer cases.

    404 when the project does not exist, or when no flow has been approved for
    it — there is nothing to write tests against.
    """
    # R-01: recorded under the authenticated actor, never a name the body claims.
    payload = payload.model_copy(update={"created_by": acting_as(request, payload.created_by)})
    _get_project(db, project_id)

    # R-R10: the failure contract lives in `app.api.failures` - roll back,
    # record the run as failed, map the error - written once for both routes.
    # The commit is inside the block, so a failing commit is a failed run too.
    try:
        with recording_failure(db, service):
            result = service.generate(
                db,
                project_id=project_id,
                created_by=payload.created_by,
                # Stated by the caller or absent; never inferred here. A subset
                # narrows the approved flow for this one generation and is
                # recorded on the stored version, so a partial suite cannot be
                # read as covering everything. See `app.testgen.selection`.
                screen_ids=payload.screen_ids,
            )
            db.commit()
    except AppError as exc:
        raise as_http_error(exc) from exc
    return result


@router.get(
    "/projects/{project_id}/tests/preflight",
    response_model=TestGenPreflight,
    summary="What generating tests for this project would ask for, and cost",
)
def preflight_tests(
    project_id: UUID,
    db: DbSession,
    service: TestGenService,
) -> TestGenPreflight:
    """Answer "can this be generated, and what would it cost?" with no paid call.

    Read-only: it loads the approved flow, applies the same arithmetic the
    generation gate applies, and reports the verdict. Nothing is reserved,
    nothing is written and no provider is contacted - so it is the safe way to
    find out that a 150-screen flow needs eleven requests of fourteen screens,
    rather than discovering it from a refusal.

    404 when the project does not exist or has no approved flow, which is the
    same gate `POST .../tests` applies, answered by the same service.
    """
    _get_project(db, project_id)
    try:
        return service.preflight(db, project_id=project_id)
    except NotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, exc.message) from exc
    except AppError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, detail=exc.to_dict()) from exc


@router.get(
    "/projects/{project_id}/tests",
    response_model=TestSuiteVersionDetail,
    summary="The project's current test suite",
)
def get_current_test_suite(project_id: UUID, db: DbSession) -> TestSuiteVersionDetail:
    """The newest generated or edited suite, with its artifact.

    Current is not the same as approved: test-suite approval does not exist
    yet, and when it does it will be a separate, explicit act.
    """
    _get_project(db, project_id)
    row = current_version(db, project_id)
    if row is None:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND, f"project {project_id} has no current test suite"
        )
    return _detail(row)


@router.get(
    "/projects/{project_id}/tests/versions",
    response_model=list[TestSuiteVersionSummary],
    summary="Test suite version history, oldest first",
)
def list_test_suite_versions(project_id: UUID, db: DbSession) -> list[TestSuiteVersionSummary]:
    """Ordered by `version_no` ascending, which is unique per project.

    Summaries only: the artifacts are omitted, so a long history stays a cheap
    response. A project with no generated suite gets an empty list, not a 404 —
    "this project has no versions" is a complete answer to a history question.
    """
    _get_project(db, project_id)
    return [
        version_summary(row, TestSuite.model_validate(row.artifact))
        for row in list_versions(db, project_id)
    ]


@router.get(
    "/projects/{project_id}/tests/versions/{version_no}",
    response_model=TestSuiteVersionDetail,
    summary="One test suite version, with its artifact",
)
def get_test_suite_version(
    project_id: UUID, version_no: int, db: DbSession
) -> TestSuiteVersionDetail:
    """One version by number, scoped to this project.

    `get_version` is project-scoped, so another project's version is reported
    as missing here rather than returned across the boundary.
    """
    _get_project(db, project_id)
    row = get_version(db, project_id, version_no)
    if row is None:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND,
            f"project {project_id} has no test suite version {version_no}",
        )
    return _detail(row)
