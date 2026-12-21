"""Review fixes in the execution service, second batch.

R-01 (bearer auth), R-22 (no HITL wait without a HITL channel), R-R2 (path and
run_id validation), R-R7 (HITL tokens: no query strings, expiry, no client
file paths), R-R6 (no internal detail in errors), R-R12 (migrations match the
models), R-R13 (build hygiene), R-R14 (/execute/full only enqueues).
"""

from __future__ import annotations

import hashlib
import http.server
import os
import re
import socketserver
import threading
import time
import uuid
from datetime import timedelta
from typing import Iterator

import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from starlette.routing import Mount, WebSocketRoute

from core.settings import reset_settings_cache

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TOKEN = "unit-test-execution-token"
DIGEST = hashlib.sha256(TOKEN.encode()).hexdigest()
BEARER_DETAIL = "Missing or invalid bearer token."


@pytest.fixture
def auth_on(monkeypatch: pytest.MonkeyPatch) -> Iterator[pytest.MonkeyPatch]:
    monkeypatch.setenv("AUTH_REQUIRED", "true")
    monkeypatch.setenv("API_TOKENS", DIGEST)
    reset_settings_cache()
    yield monkeypatch
    reset_settings_cache()


def _app():
    from main import app

    return app


# --------------------------------------------------------------------- R-01


def _is_exempt(path: str) -> bool:
    """The allow-list, spelled out here independently of core.auth."""
    if path in ("/health", "/health/live", "/health/ready"):
        return True
    if path == "/hitl" or path.startswith("/hitl/"):
        return True  # HITL capability token instead
    return bool(re.fullmatch(r"/runs/[^/]+/hitl", path))


def _all_routes(routes):
    """Flatten app.routes, including routers FastAPI keeps as included-router wrappers."""
    for route in routes:
        inner = getattr(route, "original_router", None)
        if inner is None:
            yield route
            continue
        # Routers here carry their prefix themselves (APIRouter(prefix=...)).
        assert not getattr(getattr(route, "include_context", None), "prefix", ""), "include prefix not handled"
        yield from _all_routes(inner.routes)


def test_every_route_but_health_and_hitl_requires_the_bearer_token(auth_on) -> None:
    app = _app()
    client = TestClient(app, raise_server_exceptions=False)
    checked = 0
    seen_paths = set()
    for route in _all_routes(app.routes):
        seen_paths.add(route.path)
        if isinstance(route, WebSocketRoute):
            assert route.path.startswith("/hitl/"), route.path
            continue
        if isinstance(route, Mount):
            path, methods = f"{route.path}/report.json", {"GET"}
        elif isinstance(route, APIRoute) or hasattr(route, "methods"):
            path = re.sub(r"\{[^}]+\}", "x", route.path)
            methods = set(route.methods or {"GET"}) - {"HEAD", "OPTIONS"}
        else:  # pragma: no cover - nothing else is registered today
            pytest.fail(f"unexpected route type {type(route)!r}")
        for method in methods:
            resp = client.request(method, path)
            checked += 1
            if _is_exempt(path):
                assert not (resp.status_code == 401 and resp.json().get("detail") == BEARER_DETAIL), (method, path)
            else:
                assert resp.status_code == 401, (method, path, resp.status_code)
                assert resp.json() == {"detail": BEARER_DETAIL}
    assert checked > 25
    # The walk did reach the included routers.
    assert {"/runs/{run_id}", "/execute/functional", "/hitl/{session_id}/viewer", "/report/latest"} <= seen_paths
    # The main things named in the review, explicitly.
    for method, path in [
        ("GET", "/metrics"),
        ("GET", "/evidence/runs/x/report.json"),
        ("POST", "/execute/functional"),
        ("POST", "/execute/full"),
        ("GET", "/runs"),
        ("GET", "/report/latest"),
        ("GET", "/openapi.json"),
    ]:
        assert client.request(method, path).status_code == 401, path
    assert client.get("/health").status_code == 200


def test_a_valid_token_passes_and_wrong_ones_do_not(auth_on) -> None:
    client = TestClient(_app())
    assert client.get("/runs", headers={"Authorization": f"Bearer {TOKEN}"}).status_code == 200
    assert client.get("/runs", headers={"Authorization": f"bearer {TOKEN}"}).status_code == 200
    for bad in (f"Bearer {TOKEN}x", f"Bearer {DIGEST}", TOKEN, "Bearer ", f"Basic {TOKEN}"):
        assert client.get("/runs", headers={"Authorization": bad}).status_code == 401, bad
    assert client.get("/runs", headers={"X-HITL-Token": TOKEN}).status_code == 401


def test_auth_defaults_follow_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    from core.settings import get_settings

    monkeypatch.delenv("AUTH_REQUIRED", raising=False)
    monkeypatch.delenv("ENV", raising=False)
    try:
        monkeypatch.setenv("APP_ENV", "production")
        reset_settings_cache()
        assert get_settings().auth_required is True
        monkeypatch.setenv("AUTH_REQUIRED", "false")
        reset_settings_cache()
        assert get_settings().auth_required is False
        monkeypatch.delenv("AUTH_REQUIRED")
        monkeypatch.setenv("APP_ENV", "development")
        reset_settings_cache()
        assert get_settings().auth_required is False
    finally:
        reset_settings_cache()


def test_production_refuses_to_start_without_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    from core.auth import AuthConfigurationError, validate_auth_settings
    from core.settings import get_settings

    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.delenv("AUTH_REQUIRED", raising=False)
    monkeypatch.delenv("API_TOKENS", raising=False)
    reset_settings_cache()
    try:
        with pytest.raises(AuthConfigurationError, match="API_TOKENS"):
            validate_auth_settings(get_settings())
        with pytest.raises(AuthConfigurationError):
            with TestClient(_app()):
                pass
        # A plaintext token where a digest belongs is refused too.
        monkeypatch.setenv("API_TOKENS", TOKEN)
        reset_settings_cache()
        with pytest.raises(AuthConfigurationError, match="digest"):
            validate_auth_settings(get_settings())
        monkeypatch.setenv("API_TOKENS", DIGEST.upper())
        reset_settings_cache()
        validate_auth_settings(get_settings())
    finally:
        reset_settings_cache()


# --------------------------------------------------------------------- R-22


class _LoginHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args) -> None:  # noqa: D401 - silence
        pass

    def do_GET(self) -> None:  # noqa: N802
        if self.path.startswith("/portal"):
            self.send_response(302)
            self.send_header("Location", "/login")
            self.end_headers()
            return
        body = (
            b"<html><head><title>Sign in</title></head><body><h1>Sign in</h1>"
            b"<form><input id='username' name='username'><input id='password' type='password' name='password'>"
            b"<button type='submit'>Login</button></form></body></html>"
        )
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture(scope="module")
def login_site() -> Iterator[str]:
    server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), _LoginHandler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def _login_case(base: str, test_id: str) -> dict:
    return {
        "test_id": test_id,
        "title": "Protected page",
        "url": f"{base}/portal",
        "steps": [{"action": "wait_for", "selector": "h1"}],
        "expected": [{"type": "text_contains", "value": "Dashboard"}],
    }


def test_the_synchronous_functional_endpoint_does_not_wait_for_a_human(login_site, monkeypatch) -> None:
    from contracts.schemas import FailureClassification
    from hitl.manager import get_hitl_manager

    monkeypatch.setenv("ALLOW_LOCALHOST_TARGETS", "true")
    monkeypatch.setenv("HITL_ENABLED", "true")
    monkeypatch.setenv("HITL_TIMEOUT_SECONDS", "120")
    reset_settings_cache()
    try:
        client = TestClient(_app())
        started = time.time()
        resp = client.post("/execute/functional", json=_login_case(login_site, "SYNC-LOGIN"))
        elapsed = time.time() - started
        assert resp.status_code == 200, resp.text
        result = resp.json()["result"]
        assert elapsed < 60, elapsed  # the HITL wait would be 120 s
        assert result["status"] == "failed"
        assert result["failure_classification"] == FailureClassification.AUTH_FAILURE.value
        assert result["blocked_reason"] == "auth_required"
        assert "human-in-the-loop" in result["error"]
        assert result["hitl_events"] == []
        assert not [s for s in get_hitl_manager().list_sessions() if s.test_id == "SYNC-LOGIN"]
    finally:
        reset_settings_cache()


def test_fail_fast_never_opens_a_hitl_session() -> None:
    from contracts.schemas import FailureClassification
    from utils.playwright_runner import ClassifiedExecutionError, _pause_for_human_verification

    with pytest.raises(ClassifiedExecutionError) as exc_info:
        _pause_for_human_verification(
            None,  # never touched: fail-fast happens before the page is used
            run_id="run_ff",
            test_id="T",
            browser_type="chromium",
            intended_url="",
            recent_auth_events=[],
            hitl_timeout_seconds=300,
            persist_db=False,
            fail_fast=True,
        )
    assert exc_info.value.classification == FailureClassification.AUTH_FAILURE


# --------------------------------------------------------------------- R-R2


@pytest.mark.parametrize("raw", ["../x", "..", ".", "a/b", "..\\..\\x", "", "/etc/passwd", ".hidden"])
def test_safe_path_segment_cannot_name_a_parent_or_a_path(raw: str) -> None:
    from core.security import safe_path_segment

    seg = safe_path_segment(raw)
    assert seg and seg not in (".", "..")
    assert "/" not in seg and "\\" not in seg and not seg.startswith(".")


def test_evidence_store_refuses_parent_segments(tmp_path) -> None:
    from storage.evidence_store import LocalVolumeEvidenceStore

    store = LocalVolumeEvidenceStore(root_dir=str(tmp_path))
    with pytest.raises(ValueError):
        store.save_bytes("run_a", "k6/../../run_b/x.json", b"{}")
    with pytest.raises(ValueError):
        store.save_bytes("run_a", "runs/run_a/../run_b/x.json", b"{}")
    art = store.save_bytes("..", "x.json", b"{}")
    assert art.relative_key.startswith("runs/__/")


def test_a_traversal_test_id_stays_in_its_run_folder(login_site, monkeypatch, tmp_path) -> None:
    from storage.evidence_store import LocalVolumeEvidenceStore
    from utils.playwright_runner import execute_playwright_test

    monkeypatch.setenv("ALLOW_LOCALHOST_TARGETS", "true")
    reset_settings_cache()
    try:
        store = LocalVolumeEvidenceStore(root_dir=str(tmp_path))
        res = execute_playwright_test(
            {"test_id": "../../../escape", "title": "t", "url": f"{login_site}/login",
             "steps": [{"action": "wait_for", "selector": "h1"}],
             "expected": [{"type": "text_contains", "value": "Sign in"}]},
            run_id="run_traversal",
            evidence_store=store,
            hitl_enabled=False,
        )
        run_dir = os.path.join(str(tmp_path), "runs", "run_traversal")
        assert os.path.commonpath([res["evidence_dir"], run_dir]) == run_dir
        for root, _dirs, files in os.walk(str(tmp_path)):
            for name in files:
                assert os.path.commonpath([os.path.join(root, name), run_dir]) == run_dir
    finally:
        reset_settings_cache()


@pytest.mark.parametrize("run_id", ["r" * 65, "../x", "a/b", "", "-x"])
def test_bad_run_ids_are_a_422_not_a_500(run_id: str, monkeypatch) -> None:
    monkeypatch.setenv("START_EMBEDDED_WORKER", "false")
    reset_settings_cache()
    try:
        client = TestClient(_app(), raise_server_exceptions=False)
        for path in ("/runs", "/execute/full"):
            resp = client.post(path, json={"app_url": "http://127.0.0.1:9", "run_id": run_id})
            assert resp.status_code == 422, (path, resp.status_code, resp.text)
        ok = client.post("/runs", json={"app_url": "http://127.0.0.1:9", "run_id": "r" * 52 + uuid.uuid4().hex[:12]})
        assert ok.status_code == 202, ok.text
    finally:
        reset_settings_cache()


# --------------------------------------------------------------------- R-R7


def _queued_run(client: TestClient) -> tuple[str, str]:
    resp = client.post("/runs", json={"app_url": "http://127.0.0.1:9", "discovery_enabled": False})
    assert resp.status_code == 202, resp.text
    return resp.json()["run_id"], resp.json()["hitl_access_token"]


@pytest.fixture
def no_worker(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("START_EMBEDDED_WORKER", "false")
    reset_settings_cache()
    yield
    reset_settings_cache()


def test_hitl_tokens_are_not_accepted_in_the_query_string(no_worker) -> None:
    client = TestClient(_app())
    run_id, token = _queued_run(client)
    assert client.get(f"/runs/{run_id}/hitl?token={token}").status_code == 401
    assert client.get(f"/hitl/sessions?run_id={run_id}&token={token}").status_code == 401
    assert client.get(f"/runs/{run_id}/hitl", headers={"X-HITL-Token": token}).status_code == 200


def test_run_level_hitl_tokens_expire_after_the_run_ends(no_worker) -> None:
    from db import repository
    from db.models import ExecutionRunRecord
    from db.session import get_db_session

    client = TestClient(_app())
    run_id, token = _queued_run(client)
    headers = {"X-HITL-Token": token}
    with get_db_session() as db:
        rec = db.get(ExecutionRunRecord, run_id)
        assert rec.hitl_capability_expires_at is None, "no clock while the run is live"

    # Finishing starts the clock: still readable for the TTL afterwards.
    repository.request_cancel(run_id)
    with get_db_session() as db:
        expires = repository._as_aware(db.get(ExecutionRunRecord, run_id).hitl_capability_expires_at)
    remaining = (expires - repository._utcnow()).total_seconds()
    assert 800 < remaining <= 900  # HITL_TOKEN_TTL_SECONDS default
    assert client.get(f"/runs/{run_id}/hitl", headers=headers).status_code == 200

    with get_db_session() as db:
        db.get(ExecutionRunRecord, run_id).hitl_capability_expires_at = repository._utcnow() - timedelta(seconds=1)
    assert client.get(f"/runs/{run_id}/hitl", headers=headers).status_code == 403
    assert client.get(f"/hitl/sessions?run_id={run_id}", headers=headers).status_code == 403
    assert repository.get_run_hitl_capability_hash(run_id) is None
    assert not hasattr(repository, "extend_hitl_capability"), "an expired token is never revived"

    # A retry is a live run again, with no clock.
    repository.retry_run(run_id)
    with get_db_session() as db:
        assert db.get(ExecutionRunRecord, run_id).hitl_capability_expires_at is None


def test_viewer_tickets_are_one_time_and_bound_to_session_and_purpose() -> None:
    from hitl.transport import issue_hitl_ticket, redeem_hitl_ticket

    t = issue_hitl_ticket("hitl_s1", "viewer")
    assert redeem_hitl_ticket(t, "hitl_s2", "viewer") is False  # wrong session consumes it
    assert redeem_hitl_ticket(t, "hitl_s1", "viewer") is False
    t2 = issue_hitl_ticket("hitl_s1", "viewer")
    assert redeem_hitl_ticket(t2, "hitl_s1", "stream") is False
    t3 = issue_hitl_ticket("hitl_s1", "stream")
    assert redeem_hitl_ticket(t3, "hitl_s1", "stream") is True
    assert redeem_hitl_ticket(t3, "hitl_s1", "stream") is False
    assert redeem_hitl_ticket(None, "hitl_s1", "stream") is False
    expired = issue_hitl_ticket("hitl_s1", "viewer", ttl_seconds=1)
    time.sleep(1.1)
    assert redeem_hitl_ticket(expired, "hitl_s1", "viewer") is False


def test_storage_state_paths_cannot_probe_server_files(monkeypatch, tmp_path) -> None:
    from contracts.schemas import AuthConfig
    from utils.playwright_runner import resolve_storage_state

    monkeypatch.delenv("STORAGE_STATE_DIR", raising=False)
    reset_settings_cache()
    try:
        existing = AuthConfig(mode="storage_state", storage_state_path=os.path.abspath(__file__))
        missing = AuthConfig(mode="storage_state", storage_state_path="/no/such/file.json")
        (_, err_existing), (_, err_missing) = resolve_storage_state(existing), resolve_storage_state(missing)
        assert err_existing and err_existing == err_missing  # same answer whether or not it exists
        assert "test_review_fixes_2" not in err_existing and "/no/such" not in err_missing

        content = {"cookies": [], "origins": []}
        state, err = resolve_storage_state(AuthConfig(mode="storage_state", storage_state=content))
        assert err == "" and state == content

        (tmp_path / "staging.json").write_text('{"cookies": [], "origins": []}')
        monkeypatch.setenv("STORAGE_STATE_DIR", str(tmp_path))
        reset_settings_cache()
        state, err = resolve_storage_state(AuthConfig(mode="storage_state", storage_state_path="staging.json"))
        assert err == "" and state == str(tmp_path / "staging.json")
        for bad in ("../etc/passwd", "/etc/passwd", os.path.abspath(__file__)):
            _, err = resolve_storage_state(AuthConfig(mode="storage_state", storage_state_path=bad))
            assert err, bad
    finally:
        reset_settings_cache()


# --------------------------------------------------------------------- R-R6


def test_unhandled_errors_return_a_generic_message_with_an_error_id() -> None:
    from fastapi import FastAPI

    from main import unhandled_exception_handler

    probe = FastAPI()
    probe.add_exception_handler(Exception, unhandled_exception_handler)

    @probe.get("/boom")
    def boom() -> None:
        raise RuntimeError("connect to http://execution-internal:8000 failed: secret detail")

    resp = TestClient(probe, raise_server_exceptions=False).get("/boom")
    assert resp.status_code == 500
    body = resp.json()
    assert body["detail"] == "Internal server error."
    assert re.fullmatch(r"err_[0-9a-f]{12}", body["error_id"])
    assert "execution-internal" not in resp.text and "secret" not in resp.text


def test_an_unreachable_zap_daemon_does_not_leak_its_address(monkeypatch, login_site) -> None:
    from contracts.schemas import SecurityTestSpec
    from utils.zap_runner import run_security_scan_spec

    monkeypatch.setenv("ZAP_API_URL", "http://127.0.0.1:59993")
    monkeypatch.setenv("ALLOW_LOCALHOST_TARGETS", "true")
    reset_settings_cache()
    try:
        res = run_security_scan_spec(SecurityTestSpec(test_id="Z", target_url=login_site, scan_mode="zap_baseline"))
        assert res["status"] == "error"
        assert "59993" not in res["error"] and "127.0.0.1" not in res["error"]
        assert "error id err_" in res["error"]
    finally:
        reset_settings_cache()


# --------------------------------------------------------------------- R-R12


def test_migrations_produce_the_schema_the_models_declare(tmp_path, monkeypatch) -> None:
    from alembic import command
    from alembic.autogenerate import compare_metadata
    from alembic.config import Config
    from alembic.migration import MigrationContext
    from sqlalchemy import create_engine, inspect

    from db.models import Base

    url = f"sqlite:///{(tmp_path / 'migrated.db').as_posix()}"
    monkeypatch.setenv("DATABASE_URL", url)
    reset_settings_cache()
    try:
        cfg = Config()  # no ini file: keeps alembic from reconfiguring logging
        cfg.set_main_option("script_location", os.path.join(BACKEND_DIR, "migrations"))
        command.upgrade(cfg, "head")

        engine = create_engine(url)
        try:
            with engine.connect() as conn:
                diff = compare_metadata(MigrationContext.configure(conn), Base.metadata)
                assert diff == [], diff
                insp = inspect(conn)
                # Uniqueness lives in the model's unique index only, not twice.
                for table, column in (("target_sites", "normalized_origin"), ("execution_runs", "idempotency_key")):
                    assert not [u for u in insp.get_unique_constraints(table) if u["column_names"] == [column]]
                    uniq = [i for i in insp.get_indexes(table) if i["column_names"] == [column] and i["unique"]]
                    assert len(uniq) == 1, (table, uniq)
            command.downgrade(cfg, "0003_hitl_security_and_redis")
            command.upgrade(cfg, "head")
        finally:
            engine.dispose()
    finally:
        reset_settings_cache()


# --------------------------------------------------------------------- R-R13 / R-R11


def _read(name: str) -> str:
    with open(os.path.join(BACKEND_DIR, name), encoding="utf-8") as fh:
        return fh.read()


def test_the_production_image_ships_runtime_dependencies_only() -> None:
    runtime = _read("requirements.txt").lower()
    dev = _read("requirements-dev.txt").lower()
    assert "pytest" not in runtime and "flake8" not in runtime
    assert "pytest" in dev and "flake8" in dev and "-r requirements.txt" in dev
    assert "requirements-dev" not in _read("Dockerfile")


def test_compose_has_no_default_secrets() -> None:
    compose = _read("docker-compose.yml")
    assert "change-me" not in compose
    assert "${POSTGRES_PASSWORD:?" in compose and "${ZAP_API_KEY:?" in compose and "${API_TOKENS:?" in compose


def test_ci_runs_every_test_file_on_every_browser() -> None:
    ci = _read(os.path.join(".github", "workflows", "ci.yml"))
    assert re.search(r"^\s*pytest tests(\s|$)", ci, re.M)
    assert "requirements-dev.txt" in ci
    assert "chromium firefox webkit" in ci


def test_readme_has_no_local_file_links() -> None:
    readme = _read("README.md")
    assert "file:///" not in readme
    assert "API_TOKENS" in readme and "AUTH_REQUIRED" in readme
    assert "API_TOKENS" in _read(".env.example")


# --------------------------------------------------------------------- R-R14


def test_execute_full_only_enqueues_a_run(no_worker) -> None:
    client = TestClient(_app())
    for path in ("/execute/full", "/execute-tests", "/execute/execute-tests"):
        resp = client.post(path, json={"app_url": "http://127.0.0.1:9", "load_enabled": False})
        assert resp.status_code == 202, (path, resp.text)
        body = resp.json()
        assert body["deprecated"] is True and "POST /runs" in body["message"]
        assert body["hitl_access_token"]
        assert resp.headers["Deprecation"] == "true"
        run = client.get(body["status_url"]).json()
        assert run["status"] == "queued"  # nothing ran inside the request


def test_a_legacy_body_the_run_request_refuses_is_a_422(no_worker) -> None:
    client = TestClient(_app())
    for path in ("/execute/full", "/execute/execute-tests"):
        response = client.post(path, json={"app_url": "https://example.com", "max_crawl_pages": 999})
        assert response.status_code == 422, (path, response.text)


def test_the_run_hitl_endpoint_does_not_reveal_which_runs_exist(no_worker) -> None:
    client = TestClient(_app())
    run_id, _ = _queued_run(client)
    wrong = {"X-HITL-Token": "not-the-token"}
    known = client.get(f"/runs/{run_id}/hitl", headers=wrong)
    unknown = client.get("/runs/run_does_not_exist/hitl", headers=wrong)
    assert known.status_code == unknown.status_code == 403
    assert known.json() == unknown.json()


# --- an API assertion this runner cannot evaluate is reported, not skipped -------


class _JsonHandler(http.server.BaseHTTPRequestHandler):
    """Answers `/status` with a small, known JSON document."""

    def do_GET(self) -> None:  # noqa: N802 - stdlib signature
        body = b'{"status": "ok", "items": 3}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: object) -> None:  # noqa: A003 - stdlib signature
        pass


@pytest.fixture(scope="module")
def json_site() -> Iterator[str]:
    server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), _JsonHandler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def _api_case(base: str, assertions: list[dict]) -> dict:
    return {
        "test_id": "API-ASSERT",
        "name": "A JSON endpoint",
        "method": "GET",
        "url": f"{base}/status",
        "expected_status": 200,
        "assertions": assertions,
    }


def test_an_unsupported_api_assertion_is_reported_rather_than_skipped(json_site) -> None:
    """A case must never pass having checked less than it asked for.

    `execute_api_test` evaluated four assertion types and fell off the end of
    the chain for anything else, so an assertion it did not implement simply
    vanished: a case asking for `json_path` came back `passed` carrying only
    its status-code check, with nothing to say the rest had been dropped. This
    is the rule the Playwright runner already states - an unsupported
    assertion is reported as unsupported - applied to the API runner.
    """
    from contracts.schemas import FailureClassification
    from utils.api_runner import execute_api_test

    result = execute_api_test(
        _api_case(json_site, [{"type": "json_path", "path": "$.status", "equals": "ok"}]),
        allowed_hosts=["127.0.0.1"],
    )

    assert result["status"] == "failed", "an unchecked assertion is not a pass"
    assert result["failure_classification"] == FailureClassification.UNSUPPORTED_TEST.value
    unsupported = [a for a in result["assertions"] if not a["passed"]]
    assert len(unsupported) == 1
    assert "json_path" in unsupported[0]["detail"]
    assert "Nothing was checked" in unsupported[0]["detail"]


def test_a_real_assertion_failure_outranks_an_unsupported_one(json_site) -> None:
    """The finding about the application survives the finding about the case."""
    from contracts.schemas import FailureClassification
    from utils.api_runner import execute_api_test

    result = execute_api_test(
        _api_case(
            json_site,
            [
                {"type": "json_value_equals", "key": "status", "value": "broken"},
                {"type": "json_path", "path": "$.status"},
            ],
        ),
        allowed_hosts=["127.0.0.1"],
    )

    assert result["status"] == "failed"
    assert result["failure_classification"] == FailureClassification.ASSERTION_FAILURE.value


def test_a_status_code_assertion_is_checked_on_its_own_terms(json_site) -> None:
    """`status_code` is evaluated, not assumed to agree with `expected_status`.

    `orchestration.pipeline` puts `{"type": "status_code", "value": N}` on every
    API test it synthesises, and this runner never implemented the type, so it
    fell through unevaluated. The unconditional base check covered it only while
    the two numbers agreed: a case declaring `expected_status: 200` alongside an
    assertion of 404 was reported as passed, because nothing compared them.
    """
    from contracts.schemas import FailureClassification
    from utils.api_runner import execute_api_test

    agreeing = execute_api_test(
        _api_case(json_site, [{"type": "status_code", "value": 200}]),
        allowed_hosts=["127.0.0.1"],
    )
    assert agreeing["status"] == "passed", agreeing["assertions"]
    assert any(a["check"] == "Status code == 200" and a["passed"] for a in agreeing["assertions"])

    contradicting = execute_api_test(
        _api_case(json_site, [{"type": "status_code", "value": 404}]),
        allowed_hosts=["127.0.0.1"],
    )
    assert contradicting["status"] == "failed", "200 does not satisfy an assertion of 404"
    assert contradicting["failure_classification"] == FailureClassification.ASSERTION_FAILURE.value


def test_the_supported_assertion_types_still_pass(json_site) -> None:
    """The guard added above must not have turned a working case into a failure."""
    from utils.api_runner import execute_api_test

    result = execute_api_test(
        _api_case(
            json_site,
            [
                {"type": "status_code", "value": 200},
                {"type": "json_key_exists", "key": "status"},
                {"type": "json_value_equals", "key": "items", "value": 3},
                {"type": "body_contains", "value": "ok"},
                {"type": "header_exists", "key": "Content-Type"},
            ],
        ),
        allowed_hosts=["127.0.0.1"],
    )

    assert result["status"] == "passed", result["assertions"]
    assert all(a["passed"] for a in result["assertions"])
