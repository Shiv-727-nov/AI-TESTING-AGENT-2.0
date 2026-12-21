"""How a generation route records a failed run and answers for it (R-R10).

This used to be an unwritten contract repeated in each router: roll the
request's session back, then mark the run failed on a separate connection,
then map the error onto a status code - in that order, with the same branches,
in two places that had already begun to drift (one recorded a failing commit
as a failed run, the other did not). It is written once here.

The service side of the contract is one method, `record_failed_run()`: a
no-op for a run that was never committed, and safe to call twice. Both
`FlowReconstructionService` and `TestGenerationService` provide it.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Protocol

from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from app.core.errors import AppError, LLMError, NotFoundError, VersionConflictError
from app.diagnostics import client_error_payload


class RecordsFailedRuns(Protocol):
    def record_failed_run(self) -> None: ...


@contextmanager
def recording_failure(db: Session, service: RecordsFailedRuns) -> Iterator[None]:
    """Run a generation's unit of work; on any failure, leave a terminal run.

    Put the commit *inside* the block, so a commit that fails is recorded as a
    failed run too. On failure: roll back first - this session may hold the
    run row's lock, and recording on a second connection before releasing it
    would make the request wait on itself - then record, then re-raise.
    """
    try:
        yield
    except BaseException:
        db.rollback()
        service.record_failed_run()
        raise


def as_http_error(exc: AppError, *, diagnose: bool = True) -> HTTPException:
    """The one mapping from a domain failure to a response.

    * `NotFoundError` -> 404: a missing precondition (no project, no approved
      flow), not a rejected request.
    * `VersionConflictError` -> 409.
    * `LLMError` -> 502: the provider failed, or returned something refused.
    * every other `AppError` -> 422: traceability, suite validation, budget
      ceilings, empty scope - the request was well-formed but not allowed.

    With `diagnose` (the generation routes) the body is `client_error_payload`:
    the message and problem lists, the diagnostic classification and run id,
    and never provider request metadata. The review routes make no provider
    call, so a diagnostic would describe a cost that never happened; they pass
    `diagnose=False` and get the plain `to_dict()`.
    """
    body = client_error_payload(exc) if diagnose else exc.to_dict()
    if isinstance(exc, NotFoundError):
        return HTTPException(status.HTTP_404_NOT_FOUND, exc.message)
    if isinstance(exc, VersionConflictError):
        return HTTPException(status.HTTP_409_CONFLICT, detail=body)
    if isinstance(exc, LLMError):
        return HTTPException(status.HTTP_502_BAD_GATEWAY, detail=body)
    return HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, detail=body)
