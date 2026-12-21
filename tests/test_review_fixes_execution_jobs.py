"""Execution as a job: R-15 (partial results kept) and R-16 (no transaction held
during dispatch, a lock not tied to a transaction, a run deadline)."""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.execution.client import ExecutionClient, ExecutionUnavailable
from app.execution.service import ExecutionInProgress, ExecutionService
from app.schemas.enums import ExecutionStatus
from tests.execution_fixtures import ExecutionSeed, seed_executable_project
from tests.test_execution_service import FakeTransport

# --- the client keeps what it learned -------------------------------------------


class _DropsAfter:
    """Answers `good` cases, then the service goes away."""

    def __init__(self, good: int) -> None:
        self.good = good
        self.calls = 0
        self._lock = threading.Lock()

    def post_case(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self.calls += 1
            n = self.calls
        if n > self.good:
            raise ExecutionUnavailable("connection refused")
        return {"result": {"test_id": payload["id"], "status": "passed", "steps": []}}


def test_a_batch_keeps_the_results_it_got_before_the_service_went_away() -> None:
    client = ExecutionClient(transport=_DropsAfter(good=3), max_concurrency=1)
    batch = client.run_batch([{"id": f"QA-{n}"} for n in range(10)])

    assert [r.test_id for r in batch.results] == ["QA-0", "QA-1", "QA-2"]
    assert isinstance(batch.error, ExecutionUnavailable)
    assert batch.stopped_reason == "execution_unavailable"


def test_the_deadline_stops_new_cases_from_starting() -> None:
    class Slow:
        def post_case(self, payload: dict[str, Any]) -> dict[str, Any]:
            time.sleep(0.2)
            return {"result": {"test_id": payload["id"], "status": "passed", "steps": []}}

    client = ExecutionClient(transport=Slow(), max_concurrency=1)
    batch = client.run_batch([{"id": f"QA-{n}"} for n in range(20)], deadline_seconds=0.5)

    assert 1 <= len(batch.results) < 20
    assert batch.stopped_reason == "deadline"
    assert batch.error is None


# --- the service records a partial run ------------------------------------------


@pytest.fixture
def approved(db_session: Session) -> ExecutionSeed:
    return seed_executable_project(db_session)


class _FakeThenGone(FakeTransport):
    def __init__(self, good: int) -> None:
        super().__init__()
        self.good = good

    def post_case(self, payload: dict[str, Any]) -> dict[str, Any]:
        if len(self.sent) >= self.good:
            raise ExecutionUnavailable("connection refused")
        return super().post_case(payload)


def test_an_interrupted_run_is_recorded_with_what_it_learned(
    db_session: Session, approved: ExecutionSeed
) -> None:
    transport = _FakeThenGone(good=1)
    service = ExecutionService(ExecutionClient(transport=transport, max_concurrency=1))
    run = service.execute_approved(db_session, project_id=approved.project_id)

    if len(run.cases) < 2:
        pytest.skip("the seeded suite has a single dispatchable case")
    answered = [record for record in run.cases if record.dispatched_result]
    unsent = [record for record in run.cases if not record.dispatched]
    assert len(answered) == 1, "the case that ran is kept"
    assert unsent, "the cases that never ran are accounted for"
    for record in unsent:
        assert record.status == ExecutionStatus.BLOCKED.value
        assert "execution service unavailable" in record.detail
    assert run.lifecycle == "partial"
    assert run.interrupted == "execution_unavailable"


def test_a_run_that_learned_nothing_still_raises(
    db_session: Session, approved: ExecutionSeed
) -> None:
    service = ExecutionService(ExecutionClient(transport=_FakeThenGone(good=0), max_concurrency=1))
    with pytest.raises(ExecutionUnavailable):
        service.execute_approved(db_session, project_id=approved.project_id)


def test_the_read_transaction_is_ended_before_dispatch(
    db_session: Session, approved: ExecutionSeed
) -> None:
    seen: list[str] = []

    class Watching(FakeTransport):
        def post_case(self, payload: dict[str, Any]) -> dict[str, Any]:
            seen.append("dispatch")
            return super().post_case(payload)

    service = ExecutionService(
        ExecutionClient(transport=Watching(), max_concurrency=1),
        before_dispatch=lambda session: seen.append("released"),
    )
    service.execute_approved(db_session, project_id=approved.project_id)
    assert seen[0] == "released", "the hook runs before the first case is sent"


# --- the lock is a connection's, not a transaction's ----------------------------


def test_a_second_run_is_refused_while_the_lock_is_held(
    db_engine: sa.Engine, approved: ExecutionSeed
) -> None:
    with ExecutionService.project_lock(db_engine, approved.project_id):
        with (
            pytest.raises(ExecutionInProgress),
            ExecutionService.project_lock(db_engine, approved.project_id),
        ):
            pass
        with Session(db_engine) as reader:
            assert ExecutionService.active_run(reader, project_id=approved.project_id)

    # Released on the way out, with no transaction ever committed.
    with ExecutionService.project_lock(db_engine, approved.project_id):
        pass
    with Session(db_engine) as reader:
        assert ExecutionService.active_run(reader, project_id=approved.project_id) is None


def test_a_dead_connection_releases_the_lock(db_engine: sa.Engine, approved: ExecutionSeed) -> None:
    holder = ExecutionService.project_lock(db_engine, approved.project_id)
    holder.__enter__()
    # The process "dies": its connection goes away without an unlock.
    holder.connection.invalidate()  # type: ignore[attr-defined]
    with ExecutionService.project_lock(db_engine, approved.project_id):
        pass


def test_two_projects_do_not_share_a_lock(db_engine: sa.Engine, db_session: Session) -> None:
    first = seed_executable_project(db_session)
    second = seed_executable_project(db_session, name="second")
    with (
        ExecutionService.project_lock(db_engine, first.project_id),
        ExecutionService.project_lock(db_engine, second.project_id),
    ):
        pass


# --- R-R3: the local transport leaves the process environment alone ---------------


def test_the_evidence_dir_is_an_argument_not_an_environment_variable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    import os

    from app.execution.local import LocalTransport

    seen: dict[str, Any] = {}

    class Runner:
        EVIDENCE_DIR_ENV = "EXECUTION_EVIDENCE_DIR"
        RUNNER_CONTRACT_VERSION = 2

        def execute_playwright_test(
            self, test_case: dict[str, Any], evidence_dir: str | None = None
        ) -> dict[str, Any]:
            seen["dir"] = evidence_dir
            seen["env"] = os.environ.get("EXECUTION_EVIDENCE_DIR")
            return {"test_id": test_case["id"], "status": "passed", "steps": []}

    monkeypatch.delenv("EXECUTION_EVIDENCE_DIR", raising=False)
    monkeypatch.setattr("app.execution.local.load_runner", lambda: Runner())
    LocalTransport(evidence_dir=str(tmp_path), timeout_seconds=5).post_case({"id": "QA-1"})

    assert seen["dir"] == str(tmp_path.resolve())
    assert seen["env"] is None, "never set, not even during the call"


def test_the_runner_names_evidence_folders_from_a_safe_id(tmp_path: Any) -> None:
    from app.execution.runner.playwright_runner import evidence_root

    assert evidence_root(str(tmp_path)) == str(tmp_path)


# --- R-R4: match counts and evidence links reach the record ---------------------


def test_the_failed_step_s_match_count_and_the_evidence_links_are_read() -> None:
    from app.execution.contract import CaseResult

    result = CaseResult.read(
        {
            "test_id": "QA-1",
            "status": "failed",
            "evidence_dir": "/srv/runner/evidence/QA-1_1",
            "trace_url": "https://evidence.example/run/QA-1/trace.zip",
            "network_logs_url": "/evidence/run/QA-1/network.json",
            "console_errors_url": "file:///srv/runner/console.json",
            "artifacts": [
                {"kind": "screenshot", "public_url": "https://e.example/1.png"},
                {"kind": "har", "public_url": "https://e.example/a.har"},
                {"kind": "har", "public_url": "https://e.example/b.har"},
            ],
            "steps": [{"step": 1, "action": "click", "status": "failed", "candidates": 3}],
        }
    )
    assert result.failure_candidates == 3
    links = dict(result.evidence_links)
    assert links["trace"].endswith("trace.zip")
    assert links["network_logs"] == "/evidence/run/QA-1/network.json"
    assert "console_errors" not in links, "a file path is not a link"
    assert links["har"].endswith("a.har") and links["har_2"].endswith("b.har")
    assert not any("1.png" in url for url in links.values())


def test_evidence_links_that_leave_the_service_are_refused() -> None:
    from app.execution.contract import CaseResult

    result = CaseResult.read(
        {
            "test_id": "QA-1",
            "status": "failed",
            "trace_url": "//evil.example/trace.zip",
            "video_url": "/\\evil.example/v.webm",
            "network_logs_url": "https://" + "a" * 3000,
            "console_errors_url": "/evidence/x y.json",
            "artifacts": [
                {"kind": "<script>" + "k" * 200, "public_url": "/evidence/ok.har"},
                {"kind": "har", "public_url": "https:///no-host"},
            ],
        }
    )
    links = dict(result.evidence_links)
    assert list(links.values()) == ["/evidence/ok.har"]
    (name,) = links
    assert len(name) <= 64 and "<" not in name


def test_a_boolean_is_not_a_match_count() -> None:
    from app.execution.contract import CaseResult

    result = CaseResult.read(
        {
            "test_id": "QA-1",
            "status": "failed",
            "failure": {"kind": "automation_error", "code": "x", "candidates": True},
            "steps": [{"step": 1, "status": "failed", "candidates": True}],
            "runner_contract_version": True,
        }
    )
    assert result.failure_candidates is None
    assert result.contract_version is None


def test_a_failed_unlock_discards_the_connection_instead_of_pooling_it(
    db_engine: sa.Engine, approved: ExecutionSeed, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pooled connection would keep the session-level lock for its next user."""
    holder = ExecutionService.project_lock(db_engine, approved.project_id)
    holder.__enter__()
    connection = holder.connection
    real_execute = connection.execute

    def failing_unlock(statement, *args, **kwargs):
        if "pg_advisory_unlock" in str(statement):
            raise sa.exc.OperationalError("unlock", {}, Exception("statement timeout"))
        return real_execute(statement, *args, **kwargs)

    invalidated: list[bool] = []
    real_invalidate = connection.invalidate

    def spy_invalidate(*args, **kwargs):
        invalidated.append(True)
        return real_invalidate(*args, **kwargs)

    monkeypatch.setattr(connection, "execute", failing_unlock)
    monkeypatch.setattr(connection, "invalidate", spy_invalidate)
    holder.__exit__(None, None, None)  # does not raise: the run already finished

    assert invalidated, "discarded, not returned to the pool holding the lock"
    with Session(db_engine) as reader:
        assert ExecutionService.active_run(reader, project_id=approved.project_id) is None
    with ExecutionService.project_lock(db_engine, approved.project_id):
        pass
