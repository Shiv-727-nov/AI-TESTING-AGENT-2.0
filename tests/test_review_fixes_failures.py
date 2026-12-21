"""R-R10: one failure-recording contract for the generation routes."""

from __future__ import annotations

import pytest

from app.api.failures import as_http_error, recording_failure
from app.core.errors import (
    AppError,
    BudgetExceededError,
    LLMError,
    NotFoundError,
    TraceabilityError,
    VersionConflictError,
)


class _Db:
    def __init__(self, log: list[str]) -> None:
        self.log = log

    def rollback(self) -> None:
        self.log.append("rollback")


class _Service:
    def __init__(self, log: list[str]) -> None:
        self.log = log

    def record_failed_run(self) -> None:
        self.log.append("record")


def test_a_failure_rolls_back_then_records_then_re_raises() -> None:
    log: list[str] = []
    with pytest.raises(RuntimeError), recording_failure(_Db(log), _Service(log)):  # type: ignore[arg-type]
        raise RuntimeError("commit failed")
    assert log == ["rollback", "record"], "rollback first: the session may hold the row lock"


def test_success_records_nothing() -> None:
    log: list[str] = []
    with recording_failure(_Db(log), _Service(log)):  # type: ignore[arg-type]
        pass
    assert log == []


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (NotFoundError("no approved flow"), 404),
        (VersionConflictError("stale"), 409),
        (LLMError("provider down"), 502),
        (TraceabilityError("bad ref"), 422),
        (BudgetExceededError("over"), 422),
        (AppError("anything else"), 422),
    ],
)
def test_one_mapping_for_every_domain_error(error: AppError, status: int) -> None:
    assert as_http_error(error).status_code == status
