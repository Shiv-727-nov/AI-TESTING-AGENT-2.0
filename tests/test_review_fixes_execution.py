"""Execution correctness: R-15 (dispatch stops), hung browsers stopped, R-24 (pass needs every check)."""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from app.execution.client import ExecutionClient, ExecutionUnavailable
from app.execution.contract import CaseResult
from app.execution.local import LocalTransport, _descendants, _parent_map
from app.execution.mapping import map_result
from app.schemas.enums import ExecutionStatus

# --- R-15: after the service goes away, nothing more is dispatched -------------


class _DyingTransport:
    """The first case finds the service gone; every case after it is counted."""

    def __init__(self) -> None:
        self.calls = 0
        self._lock = threading.Lock()

    def post_case(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self.calls += 1
            first = self.calls == 1
        if first:
            raise ExecutionUnavailable("connection refused")
        time.sleep(0.2)
        return {"result": {"test_id": payload["id"], "status": "passed", "steps": []}}


def test_queued_cases_are_not_dispatched_once_the_service_is_gone() -> None:
    transport = _DyingTransport()
    client = ExecutionClient(transport=transport, max_concurrency=2)
    payloads = [{"id": f"QA-{n}"} for n in range(20)]

    batch = client.run_batch(payloads)
    assert batch.stopped_reason == "execution_unavailable"

    # Only cases already picked up by a worker before the cancel landed - at
    # most one per worker beyond the failing one. Before the fix all 20 were sent.
    assert transport.calls <= client.max_concurrency + 1


# --- R-24: a pass is a pass only when every expected result was reported ---------


def _result(*labels: str) -> CaseResult:
    steps: list[dict[str, Any]] = [{"step": 1, "action": "goto", "status": "passed"}]
    steps += [{"step": label, "action": "url_contains", "status": "passed"} for label in labels]
    return CaseResult.read(
        {"test_id": "QA-1", "status": "passed", "runner_contract_version": 2, "steps": steps}
    )


def test_a_pass_missing_an_expected_result_is_inconclusive() -> None:
    dispatched = {"id": "QA-1", "expected": [{"a": 1}, {"b": 2}, {"c": 3}]}
    verdict = map_result(_result("Expected 1", "Expected 2"), dispatched=dispatched)

    assert verdict.status is ExecutionStatus.INCONCLUSIVE
    assert "Expected 3" in verdict.detail
    assert verdict.verified == ("Expected 1", "Expected 2")


def test_a_pass_with_every_expected_result_is_passed() -> None:
    dispatched = {"id": "QA-1", "expected": [{"a": 1}, {"b": 2}]}
    verdict = map_result(_result("Expected 1", "Expected 2"), dispatched=dispatched)
    assert verdict.status is ExecutionStatus.PASSED


def test_without_the_dispatched_case_the_verdict_is_unchanged() -> None:
    assert map_result(_result("Expected 1")).status is ExecutionStatus.PASSED


# --- a timed-out case's browser does not outlive it -------------------------


class _SpawningRunner:
    """Starts a long-lived child process - a stand-in for Chromium - and hangs."""

    EVIDENCE_DIR_ENV = "EXECUTION_EVIDENCE_DIR"
    RUNNER_CONTRACT_VERSION = 2

    def __init__(self) -> None:
        self.child: subprocess.Popen[bytes] | None = None

    def execute_playwright_test(self, test_case: dict[str, Any]) -> dict[str, Any]:
        self.child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        self.child.wait()
        return {"test_id": test_case.get("id"), "status": "passed"}


@pytest.mark.skipif(
    _parent_map() is None,
    reason="this platform offers no process listing, so nothing can be stopped",
)
def test_a_timed_out_case_s_browser_is_stopped(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    runner = _SpawningRunner()
    monkeypatch.setattr("app.execution.local.load_runner", lambda: runner)
    transport = LocalTransport(evidence_dir=str(tmp_path), timeout_seconds=1.0)

    result = transport.post_case({"id": "QA-1", "name": "n"})["result"]

    assert result["failure"]["code"] == "wait_timeout"
    assert runner.child is not None
    runner.child.wait(timeout=5)  # killed, so it ends at once instead of in 60 s
    assert runner.child.returncode is not None
    import os

    assert runner.child.pid not in _descendants(os.getpid())
