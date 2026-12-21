"""The developer-facing view of an execution run.

The Developer Report screen asks a question the QA view does not: *what does a
developer have to act on?* That is two different lists, and keeping them apart
is the whole content of this module.

**1. The developer cases of the approved suite.** `convert_suite` converts only
QA cases, because a developer case names a function and this runner drives a
browser. So every developer case is reported `UNSUPPORTED`, with the reason,
and never as passed, skipped or absent. A reader must not be able to mistake
"no browser could run this" for "this is fine".

**2. The QA failures a developer owns.** Not every failed case is a defect
report. `app.execution.mapping` already separates them - `FAILED` is the
application disagreeing with the test, `AUTOMATION_ERROR` is the test not
finding what it named, `ENVIRONMENT_ERROR` is neither - and this module groups
by that distinction rather than by pass/fail. A page that showed a locator
problem next to a product defect under one "failures" heading would be asking
a developer to debug the test suite.

**Nothing is inferred.** There is no report where there is no run: the empty
state is "this suite version has not been executed", which is a different
answer from "it was executed and everything passed". A suite version with a
run that dispatched nothing is a third answer, and it says that too.

Read-only, offline: no provider, no browser, no HTTP, and no write.
"""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy.orm import Session

from app.config import Settings
from app.execution.readiness import DEVELOPER_UNSUPPORTED_REASON, read_readiness
from app.execution.service import ExecutionService
from app.schemas.enums import ExecutionStatus
from app.testgen.approval_service import TestSuiteApprovalService

__all__ = ["UNSUPPORTED_STATUS", "read_developer_report"]

#: The status a developer case carries. Deliberately not one of
#: `ExecutionStatus`: those describe a case that was *run*, and this one was
#: not and cannot be. Giving it `NOT_RUN` would suggest it is awaiting a run
#: that will never come, and `BLOCKED` would suggest a fixable obstacle.
UNSUPPORTED_STATUS = "UNSUPPORTED"

#: QA statuses a developer is being asked to look at, and why each one is here.
#: `AUTOMATION_ERROR` and `ENVIRONMENT_ERROR` are listed separately from
#: `FAILED` because they are not defect reports.
_DEFECT_STATUSES = frozenset({ExecutionStatus.FAILED.value})
_NOT_A_DEFECT_STATUSES = frozenset(
    {
        ExecutionStatus.AUTOMATION_ERROR.value,
        ExecutionStatus.ENVIRONMENT_ERROR.value,
        ExecutionStatus.INCONCLUSIVE.value,
    }
)


def read_developer_report(
    session: Session,
    *,
    project_id: uuid.UUID,
    settings: Settings,
    run_id: uuid.UUID | None = None,
    approvals: TestSuiteApprovalService | None = None,
) -> dict[str, Any]:
    """The developer report for one run, or for the latest of this suite version.

    `run_id` pins a specific run - which is how the three tabs stay on the same
    one. Without it the newest run **of the approved suite version** is used,
    never the newest run of the project: a result from version 1 says nothing
    about version 2, whose cases may be entirely different tests under the same
    IDs.

    Raises `NotFoundError` when nothing is approved, or when `run_id` names a
    run that is not this project's execution run.
    """
    readiness = read_readiness(
        session, project_id=project_id, settings=settings, approvals=approvals
    )

    if run_id is not None:
        run: dict[str, Any] | None = ExecutionService.run_detail(
            session, project_id=project_id, run_id=run_id
        )
    else:
        runs = ExecutionService.runs_for(
            session,
            project_id=project_id,
            suite_version_no=readiness.suite_version_no,
            limit=1,
        )
        run = runs[0] if runs else None

    developer_cases = [
        _developer_entry(case, run, readiness.suite_version_no)
        for case in readiness.developer_cases
    ]
    qa = _qa_findings(run)

    return {
        "project_id": str(project_id),
        "suite_version_no": readiness.suite_version_no,
        "suite_version_id": str(readiness.suite_version_id),
        "flow_version_no": readiness.flow_version_no,
        #: The run this report describes, or `None`. The screens read this
        #: rather than deciding for themselves which run they are looking at.
        "run": run,
        "run_id": run["run_id"] if run else None,
        #: Why there is nothing to show, when there is nothing. One of
        #: `no_run`, `dispatched_nothing`, or `None`.
        "empty_reason": _empty_reason(run),
        "developer_support": {
            "supported": False,
            "status": UNSUPPORTED_STATUS,
            "reason": DEVELOPER_UNSUPPORTED_REASON,
            "runner": "playwright",
        },
        "developer_cases": developer_cases,
        "counts": {
            "developer_total": len(developer_cases),
            "developer_unsupported": len(developer_cases),
            "developer_executed": 0,
            "qa_defects": len(qa["defects"]),
            "qa_not_defects": len(qa["not_defects"]),
            "qa_passed": qa["passed"],
            "qa_blocked": qa["blocked"],
        },
        #: QA cases a developer is being asked to act on, already split by
        #: whether they are a statement about the application.
        "qa_defects": qa["defects"],
        "qa_not_defects": qa["not_defects"],
    }


def _developer_entry(
    case: dict[str, Any], run: dict[str, Any] | None, suite_version_no: int
) -> dict[str, Any]:
    """One developer case, tied to its Phase 1 identity and to the run.

    The link the specification asks for is three things, and all three are
    here: the original Phase 1 `test_id`, the approved suite version it belongs
    to, and the run this report is about. The case was not *in* that run - it
    could not be - and `in_run: False` says exactly that rather than leaving a
    reader to guess from a missing row.
    """
    return {
        **case,
        "status": UNSUPPORTED_STATUS,
        "phase1_test_id": case["test_id"],
        "suite_version_no": suite_version_no,
        "run_id": run["run_id"] if run else None,
        "in_run": False,
        "executed": False,
        #: Present and empty, rather than absent: there is no evidence because
        #: nothing ran, and an absent key reads like a payload that forgot.
        "steps": [],
        "screenshots": [],
        "logs": [],
    }


def _qa_findings(run: dict[str, Any] | None) -> dict[str, Any]:
    """The run's QA records, grouped by what a developer can do about them."""
    if run is None:
        return {"defects": [], "not_defects": [], "passed": 0, "blocked": 0}

    records = [r for r in (run.get("results") or []) if isinstance(r, dict)]
    return {
        "defects": [r for r in records if r.get("status") in _DEFECT_STATUSES],
        "not_defects": [r for r in records if r.get("status") in _NOT_A_DEFECT_STATUSES],
        "passed": sum(1 for r in records if r.get("status") == ExecutionStatus.PASSED.value),
        "blocked": sum(1 for r in records if r.get("status") == ExecutionStatus.BLOCKED.value),
    }


def _empty_reason(run: dict[str, Any] | None) -> str | None:
    """Why this report has no execution data, when it has none.

    Three distinct answers, and the screen shows a different thing for each:
    there is no run at all, there is a run that dispatched nothing, or there is
    data. "Unavailable" and "available but all failing" are never conflated.
    """
    if run is None:
        return "no_run"
    if not run.get("dispatched"):
        return "dispatched_nothing"
    return None
