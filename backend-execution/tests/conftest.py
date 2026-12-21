import os
import sys

import pytest

# Ensure backend-execution directory is first in sys.path
backend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)


@pytest.fixture(scope="session", autouse=True)
def _isolated_test_database(tmp_path_factory: pytest.TempPathFactory):
    """Isolate pytest runs from local developer data/perigee.db."""
    db_file = tmp_path_factory.mktemp("perigee_test_db") / "test_suite.db"
    os.environ["DATABASE_URL"] = f"sqlite:///{str(db_file).replace(os.sep, '/')}"
    from core.settings import reset_settings_cache
    from db.session import reset_db_engine

    reset_settings_cache()
    reset_db_engine()
    yield
    reset_db_engine()
    reset_settings_cache()


@pytest.fixture
def run_to_report(monkeypatch: pytest.MonkeyPatch):
    """Enqueue-and-wait helper: `/execute/full` and `/execute-tests` only queue a run now (R-R14).

    Returns a function taking (client, enqueue_response) that waits for the
    embedded worker to finish the run and returns its report JSON.
    """
    import time

    from core.settings import reset_settings_cache

    monkeypatch.setenv("START_EMBEDDED_WORKER", "true")
    reset_settings_cache()

    def _wait(client, resp, timeout_s: float = 240.0):
        assert resp.status_code == 202, resp.text
        body = resp.json()
        assert body["deprecated"] is True
        run_id = body["run_id"]
        from orchestration.worker import get_worker_pool

        get_worker_pool().start()
        deadline = time.time() + timeout_s
        status = None
        while time.time() < deadline:
            status = client.get(f"/runs/{run_id}").json()["status"]
            if status in ("completed", "partial", "failed", "cancelled"):
                break
            time.sleep(0.5)
        assert status in ("completed", "partial"), f"run {run_id} ended as {status}"
        report = client.get(f"/runs/{run_id}/report")
        assert report.status_code == 200, report.text
        return report.json()

    yield _wait
    reset_settings_cache()
