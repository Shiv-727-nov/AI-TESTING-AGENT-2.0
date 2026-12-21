"""Execution endpoints: run the approved suite's eligible cases, read results.

A thin HTTP layer over `app.execution.service.ExecutionService`, following
`app.api.v1.tests_review` exactly: the router parses the request, calls the
service, maps the service's domain errors onto status codes, and commits once.
It decides nothing about eligibility, nothing about what a result means and
nothing about what is stored.

**No LLM here, and no browser in the default arrangement.** In `http` mode -
the default - the browser belongs to a separate execution service and this
process converts, dispatches and records. In `local` mode the vendored copy of
the same runner is driven in this process; `EXECUTION_MODE` is the only thing
that changes, and nothing about a verdict depends on which transport carried it.

**Seven endpoints**, and only one of them has an effect:

* `POST .../tests/execute` - the one dispatch.
* `GET  .../tests/executions` - every recorded run, newest first.
* `GET  .../tests/executions/{run_id}` - one run, so a result survives a refresh.
* `GET  .../execution/config` - the saved settings, the resolved values, and
  the runner's fixed capabilities.
* `PUT  .../execution/config` - save the settings.
* `GET  .../execution/readiness` - what a run would do, before it does it.
* `GET  .../execution/developer-report` - a run read for a developer.

**Error mapping.** Every endpoint runs inside `_handled`, which maps an
`AppError` onto the status code its class declares, passes an already-mapped
`HTTPException` through, and logs anything else before answering 500 with a
body that quotes nothing from the exception. The codes in play:

* `NotFoundError` -> 404 (no such project, nothing approved, no such run)
* `ExecutionInProgress` -> 409 (this project is already being executed)
* `NoEligibleTests` -> 422 (nothing in this tier may run)
* `InvalidExecutionConfig` -> 422 (the settings offered cannot be saved)
* `ExecutionUnavailable` -> 503 (the service is down, which is not a result)
* `RunnerUnavailable` -> 503 (local mode, and playwright is not installed)
* `ExecutionSchemaMissing` -> 503 (the database has not been migrated)
* any other `AppError` -> 422

503 is the one that matters: a run that could not reach the runner has learned
nothing about the application, so it writes no record and says so. 409 is the
second: a second submission is refused rather than dispatching every case
twice. And a 500 now always leaves a logged traceback behind it - which is the
one thing the unmigrated-database failure did not do.
"""

import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from sqlalchemy.orm import Session

from app.api.paging import TOTAL_HEADER, Page
from app.config import Settings, get_settings
from app.core.auth import acting_as
from app.core.errors import AppError, NotFoundError
from app.db import count_of, get_db
from app.execution.client import ExecutionClient, ExecutionTransport, HttpTransport
from app.execution.configuration import (
    ExecutionSettings,
    ResolvedExecutionSettings,
    load_settings,
    resolve_settings,
    runner_capabilities,
    save_settings,
)
from app.execution.developer_report import read_developer_report
from app.execution.local import LocalTransport
from app.execution.readiness import read_readiness
from app.execution.service import ExecutionService
from app.testgen.phase2 import ExportTier

logger = logging.getLogger(__name__)

router = APIRouter(tags=["execution"])

DbSession = Annotated[Session, Depends(get_db)]
AppSettings = Annotated[Settings, Depends(get_settings)]


class ExecutionNotConfigured(AppError):
    """No execution service is configured, so nothing can be dispatched."""

    code = "execution_not_configured"
    http_status = 503


def _service(
    settings: Settings, resolved: ResolvedExecutionSettings | None = None
) -> ExecutionService:
    """The service, built from configuration.

    `EXECUTION_MODE` picks the transport. In `http` mode - the default, and the
    deployed arrangement - absent configuration is a 503 rather than a default
    host: guessing `localhost` would send someone's approved suite at whatever
    happens to be listening on this machine. In `local` mode the vendored
    runner is called in this process and no host is involved, so there is
    nothing to guess and nothing to refuse.

    `resolved` is the project's own settings, which may lower the timeout and
    the concurrency. Absent, the API-side defaults apply - which is what every
    project got before per-project configuration existed.
    """
    timeout = resolved.timeout_seconds if resolved else settings.execution_timeout_seconds
    concurrency = resolved.max_concurrency if resolved else settings.execution_max_concurrency

    if settings.execution_mode == "local":
        transport: ExecutionTransport = LocalTransport(
            evidence_dir=settings.execution_evidence_dir,
            timeout_seconds=timeout,
        )
    else:
        if not settings.execution_base_url:
            raise ExecutionNotConfigured(
                "no execution service is configured",
                details={"setting": "EXECUTION_BASE_URL"},
            )
        transport = HttpTransport(
            base_url=settings.execution_base_url,
            timeout_seconds=timeout,
            token=(
                settings.execution_service_token.get_secret_value()
                if settings.execution_service_token
                else None
            ),
        )

    return ExecutionService(
        ExecutionClient(transport=transport, max_concurrency=concurrency),
        # R-16: the read phase's transaction is committed (it wrote nothing)
        # before any browser starts, so no transaction is open for the run.
        before_dispatch=lambda session: session.commit(),
        run_deadline_seconds=settings.execution_run_deadline_seconds,
    )


def _as_http_error(exc: AppError) -> HTTPException:
    if isinstance(exc, NotFoundError):
        return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    code = getattr(exc, "http_status", status.HTTP_422_UNPROCESSABLE_CONTENT)
    return HTTPException(status_code=code, detail=exc.to_dict())


@contextmanager
def _handled(operation: str, project_id: UUID) -> Iterator[None]:
    """Map this router's failures onto status codes, and log the rest.

    Three outcomes, and the third is why this exists:

    * an `AppError` is a *described* failure - nothing approved, nothing
      eligible, a run in flight, an unmigrated database - and keeps the status
      code its class declares;
    * an `HTTPException` has already been mapped and passes through;
    * anything else is a defect. It is logged with a traceback, the operation
      and the project, and answered 500 with a stable code and **nothing from
      the exception itself**.

    That last rule is the lesson of the bug this was written for. An
    `UndefinedTable` from an unmigrated database escaped as a bare 500: the
    screen said "500 Internal Server Error" and the server said nothing at all,
    so the cause had to be found by reading code rather than logs. Now the
    cause is in the log either way, and a caller gets a body it can act on
    without the server having to quote a SQL statement, a connection string or
    a parameter value back at it.
    """
    try:
        yield
    except AppError as exc:
        raise _as_http_error(exc) from exc
    except HTTPException:
        raise
    except Exception as exc:
        # `exception()` includes the traceback. It goes to the server log,
        # which is where an internal error belongs - never to the response.
        logger.exception(
            "execution %s failed for project %s (%s)",
            operation,
            project_id,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "code": "execution_internal_error",
                "type": "InternalError",
                "message": (
                    f"the execution {operation} request failed unexpectedly. The cause "
                    "is in the backend log. Nothing from this request was saved"
                    + (
                        ", but cases may already have been sent to the application - "
                        "check it before running again."
                        if operation == "dispatch"
                        else "."
                    )
                ),
                "details": {"operation": operation, "project_id": str(project_id)},
            },
        ) from exc


@router.post(
    "/projects/{project_id}/tests/execute",
    summary="Execute the approved suite's execution-ready cases",
    responses={
        200: {"description": "The execution run, with one record per case."},
        404: {"description": "No such project, or no approved test suite."},
        409: {"description": "A run of this project is already in progress."},
        422: {"description": "Nothing in this tier may be executed."},
        503: {"description": "The execution service is not configured or not reachable."},
    },
)
def execute_approved_tests(
    project_id: UUID,
    db: DbSession,
    settings: AppSettings,
    request: Request,
    include_exploratory: bool | None = None,
) -> Response:
    """Run the cases the Phase 2 conversion made execution-ready.

    The same conversion the export endpoint serves decides what runs: a case is
    dispatched exactly when `?download=true` would contain it. A case with a
    blocking problem - a semantic mismatch, an unresolved or ambiguous locator,
    an unsupported operation, no executable assertion - has no export tier and
    is never dispatched; it is reported as `BLOCKED` with the conversion's own
    reason.

    **The project's saved execution configuration is applied.** The tier, the
    base-URL override, the timeout and the concurrency come from
    `PUT .../execution/config`, which is what makes Execution Setup a
    configuration screen rather than a form that writes to one browser. The
    run records every one of them, so a result says which settings produced it.

    `?include_exploratory=` overrides the saved tier for this one run. Those
    cases perform their steps faithfully and assert nothing, so a run of one can
    never be recorded as `PASSED`: with no assertion in the result the mapping
    records `INCONCLUSIVE`, which is what "it ran and verified nothing" means.

    Nothing is retried. One case is one dispatch, and a case that may have
    changed application state is not sent again on a timeout.

    **One run at a time per project**, enforced by an advisory lock rather than
    by the button being disabled: a second request - a double click, a retried
    fetch, another worker - gets 409 instead of dispatching every case twice.

    The approved suite is not modified. Each case's canonical `status` stays
    `NOT_RUN` in the stored artifact; the results are a separate record.
    """
    with _handled("dispatch", project_id):
        resolved = resolve_settings(db, project_id=project_id, settings=settings)
        service = _service(settings, resolved)
        exploratory = (
            resolved.include_exploratory if include_exploratory is None else include_exploratory
        )
        tier = ExportTier.WITH_EXPLORATORY if exploratory else ExportTier.EXECUTION_READY
        run = service.execute_approved(
            db,
            project_id=project_id,
            tier=tier,
            base_url_override=resolved.base_url_override,
            environment_label=resolved.environment_label,
            runner_mode=settings.execution_mode,
            requested_by=acting_as(request, None),
        )
        db.commit()
    return Response(
        content=json.dumps(run.to_dict(), indent=2),
        media_type="application/json",
    )


@router.get(
    "/projects/{project_id}/tests/executions",
    summary="The project's execution runs and their per-case results",
    responses={
        200: {"description": "Every execution run of this project, newest first."},
        404: {"description": "No such project."},
    },
)
def list_execution_runs(
    project_id: UUID,
    db: DbSession,
    page: Page,
    suite_version_no: int | None = None,
) -> Response:
    """Read-only. Never commits, never dispatches, never needs the runner.

    `?suite_version_no=` narrows to one approved version, which is what keeps
    an earlier version's results from being read as this one's. Runs of other
    stages on the same table are excluded by the stage marker, so a generation
    run is never reported as an execution.
    """
    from app.flow.scope import require_project

    with _handled("run history", project_id):
        require_project(db, project_id)
        runs = ExecutionService.runs_for(
            db,
            project_id=project_id,
            suite_version_no=suite_version_no,
            limit=page.limit,
            offset=page.offset,
        )
        total = count_of(db, ExecutionService.runs_query(project_id, suite_version_no))
    return Response(
        content=json.dumps(
            {
                "project_id": str(project_id),
                "suite_version_no": suite_version_no,
                "run_count": len(runs),
                "total_run_count": total,
                "offset": page.offset,
                "runs": runs,
            },
            indent=2,
        ),
        media_type="application/json",
        headers={TOTAL_HEADER: str(total)},
    )


@router.get(
    "/projects/{project_id}/tests/executions/{run_id}",
    summary="One recorded execution run, by ID",
    responses={
        200: {"description": "The run, with one record per case."},
        404: {"description": "No such project, or no such execution run in it."},
    },
)
def get_execution_run(project_id: UUID, run_id: UUID, db: DbSession) -> Response:
    """Read-only, and project-scoped.

    This is what lets a result survive a page refresh: the screens re-read the
    run they were showing rather than holding it in the browser. A run ID that
    belongs to another project, or to a generation run on the same table, is
    reported as missing rather than returned - the same rule the suite version
    endpoints apply.
    """
    with _handled("run detail", project_id):
        run = ExecutionService.run_detail(db, project_id=project_id, run_id=run_id)

    return Response(content=json.dumps(run, indent=2), media_type="application/json")


@router.get(
    "/projects/{project_id}/execution/config",
    summary="The project's execution configuration and the runner's fixed capabilities",
    responses={
        200: {"description": "The configuration, the resolved values, and the capabilities."},
        404: {"description": "No such project."},
    },
)
def get_execution_config(project_id: UUID, db: DbSession, settings: AppSettings) -> Response:
    """What this project has configured, what a run would actually use, and what
    about the runner cannot be configured at all.

    Three distinct things in one payload, because the setup screen needs all
    three and must not conflate them:

    * `settings` is what an operator chose, or `null` when nothing has been
      saved. `null` is not the defaults - "never configured" is its own state.
    * `resolved` is the numbers a run would use, with the API-side defaults
      filled in.
    * `capabilities` is the runner as it is: headless Chromium at 1440x900,
      always capturing screenshots and network logs, and the action and
      assertion vocabularies it dispatches. `not_configurable` says which
      settings an operator might expect and why there is no control for them,
      so the absence of a browser dropdown is explained rather than puzzling.

    Read-only. Never dispatches, and never needs the runner to be reachable -
    the screen must load whether or not an execution service is up.
    """
    from app.flow.scope import require_project

    with _handled("configuration read", project_id):
        require_project(db, project_id)
        resolved = resolve_settings(db, project_id=project_id, settings=settings)
        saved = load_settings(db, project_id=project_id)

    return Response(
        content=json.dumps(
            {
                "project_id": str(project_id),
                "settings": saved.to_dict() if saved else None,
                "resolved": resolved.to_dict(),
                "capabilities": runner_capabilities().to_dict(),
                "runner_mode": settings.execution_mode,
                # Whether a run could be dispatched at all, which is API-side
                # configuration rather than anything this project chose.
                "dispatch_configured": (
                    settings.execution_mode == "local" or bool(settings.execution_base_url)
                ),
            },
            indent=2,
        ),
        media_type="application/json",
    )


@router.put(
    "/projects/{project_id}/execution/config",
    summary="Save the project's execution configuration",
    responses={
        200: {"description": "The saved configuration, read back."},
        404: {"description": "No such project."},
        422: {"description": "The configuration is not valid."},
    },
)
def put_execution_config(
    project_id: UUID,
    payload: ExecutionSettings,
    db: DbSession,
    settings: AppSettings,
    request: Request,
) -> Response:
    """Upsert the configuration. Commits once, like every write in v1.

    Validation happens in the contract, before anything is stored: a base URL
    that is not an http(s) origin is refused here rather than becoming a run of
    fourteen navigation failures that look like the application being down.

    Only settings that change something are accepted. `ExecutionSettings`
    forbids unknown keys, so a screen that tried to save a browser choice or a
    load-test profile is told so instead of having it silently dropped.
    """
    # Recorded under the authenticated actor, not whatever the body claims.
    payload = payload.model_copy(update={"updated_by": acting_as(request, payload.updated_by)})
    with _handled("configuration save", project_id):
        saved = save_settings(db, project_id=project_id, settings=payload)
        resolved = resolve_settings(db, project_id=project_id, settings=settings)
        db.commit()
    return Response(
        content=json.dumps(
            {
                "project_id": str(project_id),
                "settings": saved.to_dict(),
                "resolved": resolved.to_dict(),
                "capabilities": runner_capabilities().to_dict(),
            },
            indent=2,
        ),
        media_type="application/json",
    )


@router.get(
    "/projects/{project_id}/execution/readiness",
    summary="What a run would execute, what it would withhold, and why",
    responses={
        200: {"description": "The readiness view for the approved suite."},
        404: {"description": "No such project, or no approved test suite."},
    },
)
def get_execution_readiness(project_id: UUID, db: DbSession, settings: AppSettings) -> Response:
    """Answer "can this be executed, and what exactly would run?" without
    running anything.

    The same conversion the export endpoint serves and the same eligibility
    rule the execute endpoint applies, reported per case before dispatch - so
    the Execution Setup and Execution screens show one answer rather than each
    re-deriving it. Every case carries the runner payload that *would* be sent,
    already re-origined if a base URL is configured.

    Developer cases are listed separately and explicitly as unsupported: a
    browser runner has no way to call a function, so they are not converted and
    will not appear in any run. They are never counted as ready.

    Read-only, and calls no provider: `convert_suite` is a pure function.
    """
    with _handled("readiness", project_id):
        readiness = read_readiness(db, project_id=project_id, settings=settings)

    return Response(
        content=json.dumps(readiness.to_dict(), indent=2),
        media_type="application/json",
    )


@router.get(
    "/projects/{project_id}/execution/developer-report",
    summary="The developer view of a run, including unsupported developer cases",
    responses={
        200: {"description": "The developer report."},
        404: {"description": "No such project, no approved suite, or no such run."},
    },
)
def get_developer_report(
    project_id: UUID,
    db: DbSession,
    settings: AppSettings,
    run_id: UUID | None = None,
) -> Response:
    """The approved suite's developer cases, and the QA findings a developer owns.

    `?run_id=` pins one run, which is how the three Execution tabs stay on the
    same one. Without it the newest run **of the approved suite version** is
    used - never the newest run of the project, because a result from an earlier
    version says nothing about this one.

    Two lists, kept apart on purpose. Developer cases are reported
    `UNSUPPORTED` with the reason, because this runner drives a browser and a
    developer case names a function; their verdict is never inferred from the QA
    suite's. The QA records are split into the ones that are statements about
    the application (`FAILED`) and the ones that are not (`AUTOMATION_ERROR`,
    `ENVIRONMENT_ERROR`, `INCONCLUSIVE`), so a locator problem is not handed to
    a developer as a defect.

    `empty_reason` distinguishes "this suite version has never been executed"
    from "it was executed and dispatched nothing" from "there is data" - an
    unavailable report is not a passing one.

    Read-only.
    """
    with _handled("developer report", project_id):
        report = read_developer_report(db, project_id=project_id, settings=settings, run_id=run_id)

    return Response(content=json.dumps(report, indent=2), media_type="application/json")
