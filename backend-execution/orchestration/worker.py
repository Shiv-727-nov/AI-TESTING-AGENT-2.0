"""Persistent Background Worker Pool with Lease Recovery and Graceful Shutdown."""

from __future__ import annotations

import os
import signal
import socket
import threading
import time
import uuid
from typing import Optional

from core.logging_config import configure_logging, get_logger, metrics
from core.settings import get_settings
from db import repository
from db.session import init_db
from orchestration.pipeline import execute_run_pipeline

logger = get_logger("worker")


class WorkerPool:
    """Thread-backed DB queue worker supporting graceful stop, retries, and lease recovery."""

    def __init__(self, concurrency: Optional[int] = None, poll_interval: float = 0.25) -> None:
        settings = get_settings()
        self.concurrency = max(1, concurrency or settings.worker_concurrency)
        self.poll_interval = poll_interval
        self.worker_prefix = f"{socket.gethostname()}-{os.getpid()}"
        self._stop_event = threading.Event()
        self._threads: list[threading.Thread] = []
        self._started = False
        self._lock = threading.Lock()

    def start(self) -> None:
        with self._lock:
            if self._started:
                return
            init_db()
            recovered = repository.recover_stale_runs()
            if recovered["requeued"] or recovered["interrupted"]:
                logger.info("Recovered interrupted runs on worker startup", extra={"extra_data": recovered})
            self._stop_event.clear()
            for idx in range(self.concurrency):
                t = threading.Thread(
                    target=self._worker_loop,
                    args=(f"{self.worker_prefix}-w{idx}",),
                    name=f"perigee-worker-{idx}",
                    daemon=True,
                )
                t.start()
                self._threads.append(t)
            recovery = threading.Thread(
                target=self._recovery_loop, name="perigee-recovery", daemon=True
            )
            recovery.start()
            self._threads.append(recovery)
            self._started = True
            logger.info("Worker pool started", extra={"extra_data": {"concurrency": self.concurrency}})

    def stop(self, timeout: float = 10.0) -> None:
        with self._lock:
            if not self._started:
                return
            self._stop_event.set()
            threads = list(self._threads)
            self._threads.clear()
            self._started = False
        for t in threads:
            t.join(timeout=timeout)
        logger.info("Worker pool stopped cleanly")

    def is_running(self) -> bool:
        return self._started and any(t.is_alive() for t in self._threads)

    def _worker_loop(self, worker_id: str) -> None:
        settings = get_settings()
        while not self._stop_event.is_set():
            try:
                run = repository.claim_next_queued_run(worker_id, lease_seconds=settings.job_lease_seconds)
            except Exception as exc:
                logger.error("Error claiming queued run", extra={"extra_data": {"error": str(exc)}})
                self._stop_event.wait(self.poll_interval)
                continue

            if run is None:
                self._stop_event.wait(self.poll_interval)
                continue

            beat_stop = threading.Event()
            beat = threading.Thread(
                target=self._heartbeat,
                args=(run.run_id, worker_id, settings.job_lease_seconds, beat_stop),
                name=f"{worker_id}-heartbeat",
                daemon=True,
            )
            beat.start()
            repository.set_current_owner(worker_id)
            try:
                payload = dict(run.requested_payload_json or {})
                execute_run_pipeline(payload, run_id=run.run_id, persist_db=True)
            except Exception:
                metrics.inc("runs_failed")
                # The run record is served to clients: keep the exception text
                # in the logs, give the record an id to find it by (R-R6).
                error_id = f"err_{uuid.uuid4().hex[:12]}"
                logger.exception(
                    "Unhandled error executing run",
                    extra={"run_id": run.run_id, "extra_data": {"error_id": error_id}},
                )
                repository.update_run_stage(
                    run.run_id,
                    status="failed",
                    stage="failed",
                    error_summary=f"Internal error while executing the run (error id {error_id}).",
                    finished=True,
                )
            finally:
                repository.set_current_owner(None)
                beat_stop.set()
                beat.join(timeout=5)

    def _heartbeat(
        self, run_id: str, worker_id: str, lease_seconds: int, stop: threading.Event
    ) -> None:
        """Keep this worker's lease alive while the run executes."""
        interval = max(lease_seconds / 3.0, 1.0)
        while not stop.wait(interval):
            try:
                if not repository.heartbeat(run_id, worker_id, lease_seconds):
                    logger.warning("lost the lease on a run", extra={"run_id": run_id})
                    return
            except Exception as exc:  # noqa: BLE001 - a failed beat is retried next interval
                logger.error("heartbeat failed", extra={"run_id": run_id, "extra_data": {"error": str(exc)}})

    def _recovery_loop(self) -> None:
        """Recover runs whose worker died, while the pool runs - not only at start-up."""
        interval = max(get_settings().job_lease_seconds / 2.0, 5.0)
        while not self._stop_event.wait(interval):
            try:
                recovered = repository.recover_stale_runs()
                if recovered["requeued"] or recovered["interrupted"]:
                    logger.info("Recovered stale runs", extra={"extra_data": recovered})
            except Exception as exc:  # noqa: BLE001 - try again next interval
                logger.error("stale-run recovery failed", extra={"extra_data": {"error": str(exc)}})


_pool_lock = threading.Lock()
_global_pool: Optional[WorkerPool] = None


def get_worker_pool() -> WorkerPool:
    global _global_pool
    with _pool_lock:
        if _global_pool is None:
            _global_pool = WorkerPool()
        return _global_pool


def run_standalone_worker() -> None:
    """Entrypoint for dedicated Docker worker container (`python -m orchestration.worker`)."""
    configure_logging(get_settings().log_level)
    pool = WorkerPool()
    stop_sig = threading.Event()

    def _handle_sig(signum: int, frame: object) -> None:
        stop_sig.set()

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)
    pool.start()
    try:
        while not stop_sig.is_set():
            time.sleep(0.5)
    finally:
        pool.stop(timeout=15.0)


if __name__ == "__main__":
    run_standalone_worker()
