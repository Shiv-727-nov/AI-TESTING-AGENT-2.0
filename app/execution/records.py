"""Reading execution records back, for a report that must not overstate.

One function, deliberately narrow: the latest status each case has from the
execution runs of **one** approved suite version. Narrow because overstating
here would undo the point of the whole execution vocabulary - a report that
counted an earlier version's pass as this version's, or a generation run as an
execution, would be making a claim nobody checked.

Three rules, each of which is a test:

* **the stage marker.** Only runs whose `input_summary["stage"]` is
  `"execution"` are read. `processing_runs` also holds reconstruction and
  generation runs, and neither ran a test.
* **the suite version.** A record belongs to the version it was produced
  against. A result from version 1 says nothing about version 2, whose cases
  may be entirely different tests under the same IDs.
* **the latest run wins**, per case. Re-running one case does not resurrect
  the previous answer for it, and a case absent from the newest run keeps the
  answer of the most recent run that did include it.

A case nobody has executed is simply absent, so a caller defaults it to
`NOT_RUN` rather than being handed one.
"""

from __future__ import annotations

import uuid

import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.models.processing import ProcessingRun
from app.schemas.enums import ExecutionStatus

__all__ = ["latest_execution_statuses"]

#: The marker `app.execution.service` writes. Imported lazily in the function
#: to keep this module free of the service's own imports.
_EXECUTION_STAGE = "execution"


def latest_execution_statuses(
    session: Session, *, project_id: uuid.UUID, suite_version_no: int
) -> dict[str, str]:
    """`test_id -> ExecutionStatus` for this project and this suite version.

    Oldest run first, so a later run's answer overwrites an earlier one and
    the result is the most recent thing known about each case. Read-only: no
    row is written, nothing is flushed, and the approved artifact is not
    touched.
    """
    # Ordered by when each run actually started, not by when its row was
    # written: `created_at` defaults to `now()`, which Postgres fixes per
    # transaction, so two runs recorded in one transaction tie and "the latest
    # run wins" stops being true of them.
    ordering = sa.func.coalesce(ProcessingRun.started_at, ProcessingRun.created_at)
    rows = session.execute(
        sa.select(ProcessingRun)
        .where(
            ProcessingRun.project_id == project_id,
            ProcessingRun.input_summary["stage"].astext == _EXECUTION_STAGE,
        )
        .order_by(ordering.asc(), ProcessingRun.created_at.asc())
    ).scalars()

    statuses: dict[str, str] = {}
    known = {member.value for member in ExecutionStatus}
    for row in rows:
        summary = row.input_summary or {}
        if summary.get("suite_version_no") != suite_version_no:
            continue
        for record in summary.get("results") or []:
            if not isinstance(record, dict):
                continue
            test_id = record.get("test_id")
            status = record.get("status")
            if isinstance(test_id, str) and status in known:
                statuses[test_id] = status
    return statuses
