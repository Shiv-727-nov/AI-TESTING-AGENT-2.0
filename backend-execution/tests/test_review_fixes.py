"""Review fixes in the execution service: R-03 (SSRF scope), R-04 (ZAP URL), R-23 (load caps), R-21 (leases)."""

from __future__ import annotations

from typing import Any

import pytest

from core.settings import reset_settings_cache


@pytest.fixture
def production_like(monkeypatch: pytest.MonkeyPatch):
    """Loopback and private targets off, as in production."""
    monkeypatch.setenv("ALLOW_LOCALHOST_TARGETS", "false")
    monkeypatch.setenv("ALLOW_PRIVATE_NETWORK_TARGETS", "false")
    monkeypatch.delenv("ALLOWED_TARGET_HOSTS", raising=False)
    reset_settings_cache()
    yield monkeypatch
    reset_settings_cache()


@pytest.mark.parametrize(
    "url", ["http://127.0.0.1:5432/", "http://localhost/", "http://10.0.0.5/", "http://192.168.1.1/"]
)
def test_a_request_cannot_unlock_internal_addresses_by_naming_them(production_like, url) -> None:
    from urllib.parse import urlparse

    from core.security import validate_target_url

    host = urlparse(url).hostname
    ok, reason = validate_target_url(url, allowed_hosts=[host], require_explicit_scope=False)
    assert ok is False, reason


def test_the_server_list_can_allow_a_private_staging_host(production_like) -> None:
    production_like.setenv("ALLOWED_TARGET_HOSTS", "10.0.0.5")
    reset_settings_cache()
    from core.security import validate_target_url

    ok, reason = validate_target_url("http://10.0.0.5/", require_explicit_scope=False)
    assert ok is True, reason


def test_a_request_still_scopes_public_hosts(production_like) -> None:
    from core.security import validate_target_url

    ok, _ = validate_target_url("https://93.184.216.34/", allowed_hosts=["93.184.216.34"])
    assert ok is True


def test_the_request_cannot_raise_the_server_vu_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOAD_TEST_MAX_VUS", "20")
    reset_settings_cache()
    try:
        from contracts.schemas import PerformanceTestSpec
        from contracts.validator import validate_performance_test

        spec = PerformanceTestSpec(
            target_url="http://127.0.0.1:9/",
            vus=500,
            duration="5s",
            safety={"max_vus": 100000, "allowed_hosts": ["127.0.0.1"], "authorized": True},
        )
        result = validate_performance_test(spec)
        assert any(issue.code == "INVALID_VUS" for issue in result.errors)
    finally:
        reset_settings_cache()


def test_a_request_supplied_zap_url_never_receives_the_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ZAP_API_URL", "http://zap.internal:8080")
    monkeypatch.setenv("ZAP_API_KEY", "server-secret")
    reset_settings_cache()
    seen: list[str] = []

    class Recorder:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> "Recorder":
            return self

        def __exit__(self, *exc: Any) -> None:
            return None

        def get(self, url: str, *args: Any, **kwargs: Any) -> Any:
            seen.append(url)
            raise RuntimeError("stop here")

        post = get

    import utils.zap_runner as zap

    monkeypatch.setattr(zap.httpx, "Client", Recorder)
    from contracts.schemas import SecurityTestSpec

    spec = SecurityTestSpec(
        target_url="https://93.184.216.34/",
        scan_mode="zap_baseline",
        zap_api_url="https://attacker.example",
    )
    try:
        zap._run_zap_daemon_baseline(spec)
    except Exception:  # noqa: BLE001 - only where it called matters
        pass
    finally:
        reset_settings_cache()
    assert seen, "the ZAP client was used"
    assert all(url.startswith("http://zap.internal:8080") for url in seen), seen


# --- leases: a worker that lost its run stops writing to it ------------------------


def _queued_run() -> str:
    import uuid as _uuid

    from db import repository
    from db.session import init_db

    init_db()
    run_id = f"lease-{_uuid.uuid4().hex[:8]}"
    repository.create_run(run_id=run_id, app_url="https://93.184.216.34/", payload={})
    return run_id


def _held_by(run_id: str, worker_id: str) -> None:
    from db.models import ExecutionRunRecord
    from db.session import get_db_session

    with get_db_session() as db:
        run = db.get(ExecutionRunRecord, run_id)
        run.status = "running"
        run.worker_id = worker_id


def test_heartbeat_extends_only_the_owner_s_lease() -> None:
    from db import repository

    run_id = _queued_run()
    _held_by(run_id, "worker-a")
    assert repository.heartbeat(run_id, "worker-a", 60) is True
    assert repository.heartbeat(run_id, "worker-b", 60) is False


def test_a_worker_that_lost_the_run_cannot_write_to_it() -> None:
    from db import repository
    from db.models import ExecutionRunRecord
    from db.session import get_db_session

    run_id = _queued_run()
    _held_by(run_id, "worker-b")

    repository.set_current_owner("worker-a")
    try:
        assert repository.update_run_stage(run_id, status="running", stage="playwright") is False
    finally:
        repository.set_current_owner(None)
    with get_db_session() as db:
        assert db.get(ExecutionRunRecord, run_id).stage != "playwright", "nothing was written"
