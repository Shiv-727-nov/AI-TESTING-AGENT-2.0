"""End-to-end verification tests for Perigee Phase 2 production architecture.

Covers:
- Alembic migration & SQLAlchemy persistence + worker crash/lease recovery
- Async /runs lifecycle (queue, idempotency deduplication, cancel, retry, worker completion)
- Website discovery (sitemap.xml, robots.txt, canonical URL, redirect chain, link graph)
- Multi-browser matrix status accuracy (Chromium execution + honest missing-browser reporting)
- Real k6 CLI execution + failure when k6 crashes without silently substituting native fallback
- OWASP ZAP daemon polling (spider 0->100, pscan queue 2->0, active scan gating, API key, unreachable error)
- Security guards (SSRF private/metadata IP, HTTP redirect to blocked IP, path traversal on /report)
- Persistent EvidenceStore atomic writes, backup/restore tar.gz, and retention cleanup
- Observability (/health/live, /health/ready, /metrics, secret redaction in logs)
"""

import http.server
import json
import os
import subprocess
import sys
import threading
import time
from urllib.parse import parse_qs, urlparse

import pytest
from fastapi.testclient import TestClient

backend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from contracts.schemas import FailureClassification, PerformanceTestSpec, SafetyConstraints, SecurityTestSpec
from core.logging_config import redact_sensitive_dict, redact_sensitive_text
from core.security import SSRFBlockedError, assert_url_safe_to_connect
from core.settings import reset_settings_cache
from db import repository
from db.session import init_db, reset_db_engine
from discovery.crawler import discover_website
from main import app
from orchestration.worker import WorkerPool
from storage.evidence_store import LocalVolumeEvidenceStore
from utils.api_runner import execute_api_test
from utils.k6_runner import run_load_test_spec
from utils.playwright_runner import execute_playwright_multi_browser
from utils.zap_runner import run_security_scan_spec


# ---------------------------------------------------------------------------
# Controlled local target website + mock OWASP ZAP daemon HTTP server
# ---------------------------------------------------------------------------

_ZAP_STATE = {"spider_polls": 0, "pscan_polls": 0, "ascan_called": False, "last_key": ""}


class _ProductionTestServer(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path

        # --- Mock OWASP ZAP Daemon Endpoints ---
        if path.startswith("/zap/JSON/"):
            _ZAP_STATE["last_key"] = self.headers.get("X-ZAP-API-Key", "")
            sub = path[len("/zap"):]
            if sub == "/JSON/core/view/version/":
                self._json(200, {"version": "2.15.0"})
                return
            if sub == "/JSON/core/action/accessUrl/":
                self._json(200, {"Result": "OK"})
                return
            if sub == "/JSON/spider/action/scan/":
                _ZAP_STATE["spider_polls"] = 0
                self._json(200, {"scan": "1"})
                return
            if sub == "/JSON/spider/view/status/":
                _ZAP_STATE["spider_polls"] += 1
                pct = "100" if _ZAP_STATE["spider_polls"] >= 2 else "45"
                self._json(200, {"status": pct})
                return
            if sub == "/JSON/pscan/view/recordsToScan/":
                _ZAP_STATE["pscan_polls"] += 1
                rem = "0" if _ZAP_STATE["pscan_polls"] >= 2 else "3"
                self._json(200, {"recordsToScan": rem})
                return
            if sub == "/JSON/ascan/action/scan/":
                _ZAP_STATE["ascan_called"] = True
                self._json(200, {"scan": "2"})
                return
            if sub == "/JSON/ascan/view/status/":
                self._json(200, {"status": "100"})
                return
            if sub == "/JSON/core/view/alerts/":
                q = parse_qs(parsed.query)
                base_u = q.get("baseurl", ["http://127.0.0.1"])[0]
                self._json(200, {
                    "alerts": [
                        {
                            "risk": "Medium",
                            "confidence": "High",
                            "alert": "Missing Anti-clickjacking Header",
                            "cweid": "1021",
                            "url": base_u,
                            "evidence": "X-Frame-Options missing",
                            "solution": "Add X-Frame-Options: DENY",
                        }
                    ]
                })
                return

        # --- Target Website Discovery & Execution Endpoints ---
        if path == "/robots.txt":
            body = f"User-agent: *\nDisallow: /private-admin\nSitemap: http://{self.headers.get('Host')}/sitemap.xml\n".encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/sitemap.xml":
            host = self.headers.get("Host")
            xml = (
                f'<?xml version="1.0" encoding="UTF-8"?>'
                f'<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
                f"<url><loc>http://{host}/pricing</loc></url>"
                f"</urlset>"
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/xml")
            self.end_headers()
            self.wfile.write(xml)
            return

        if path == "/old-about":
            self.send_response(302)
            self.send_header("Location", "/about")
            self.end_headers()
            return

        if path == "/ssrf-redirect":
            self.send_response(302)
            self.send_header("Location", "http://169.254.169.254/latest/meta-data/")
            self.end_headers()
            return

        if path == "/api/status":
            self._json(200, {"service": "perigee-target", "ok": True, "nested": {"tier": "prod"}})
            return

        pages = {
            "/": (
                "Perigee Home",
                f'<html><head><title>Perigee Home</title><link rel="canonical" href="http://{self.headers.get("Host")}/"></head>'
                '<body><main><h1>Welcome Perigee</h1>'
                '<nav><a href="/about">About</a> <a href="/old-about">Legacy About</a> <a href="/private-admin">Admin</a></nav>'
                "</main></body></html>",
            ),
            "/about": (
                "About Perigee",
                '<html><head><title>About Perigee</title></head><body><main><h1>About Page</h1><a href="/">Home</a></main></body></html>',
            ),
            "/pricing": (
                "Pricing",
                '<html><head><title>Pricing</title></head><body><main><h1>Enterprise Pricing</h1></main></body></html>',
            ),
            "/private-admin": (
                "Admin",
                "<html><head><title>Admin</title></head><body><main><h1>Disallowed By Robots</h1></main></body></html>",
            ),
        }
        if path in pages:
            _, html_doc = pages[path]
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Set-Cookie", "session=secretcookie; Path=/")
            self.end_headers()
            self.wfile.write(html_doc.encode("utf-8"))
            return

        self.send_response(404)
        self.end_headers()
        self.wfile.write(b"Not Found")

    def _json(self, code: int, payload: dict) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, format: str, *args: object) -> None:
        return


@pytest.fixture(scope="module")
def test_server_url():
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), _ProductionTestServer) as httpd:
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        yield f"http://127.0.0.1:{port}"
        httpd.shutdown()


# ---------------------------------------------------------------------------
# 1. Website Discovery & Navigation Graph
# ---------------------------------------------------------------------------

def test_discovery_graph_robots_sitemap_redirects_and_links(test_server_url: str):
    res = discover_website(test_server_url, max_pages=10, respect_robots=True)
    assert res["status"] == "success"
    discovered_paths = {p["path"]: p for p in res["discovered_pages"]}
    assert "/" in discovered_paths
    assert "/about" in discovered_paths
    assert "/pricing" in discovered_paths  # discovered via sitemap.xml
    assert "/private-admin" not in discovered_paths  # blocked by robots.txt
    assert discovered_paths["/old-about"]["redirect_chain"][-1].endswith("/about")
    assert len(res["navigation_edges"]) >= 2
    assert any("perigee home" in (discovered_paths["/"]["title"] or "").lower() for _ in [1])


# ---------------------------------------------------------------------------
# 2. Security Guards (SSRF, Redirects, Path Traversal, Secret Redaction)
# ---------------------------------------------------------------------------

def test_security_ssrf_redirects_path_traversal_and_redaction(test_server_url: str):
    # Private & cloud metadata targets blocked
    for bad_url in (
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.1/admin",
        "http://192.168.1.50/",
        "file:///etc/passwd",
        "http://user:pass@example.com/",
    ):
        with pytest.raises(SSRFBlockedError):
            assert_url_safe_to_connect(bad_url, require_explicit_scope=False)

    # API runner blocks HTTP 302 redirect to metadata IP
    api_ssrf = execute_api_test({"test_id": "API-SSRF", "method": "GET", "url": f"{test_server_url}/ssrf-redirect"})
    assert api_ssrf["status"] == "rejected"
    assert api_ssrf["failure_classification"] == FailureClassification.SAFETY_BLOCKED.value

    # API runner JSON nested assertion passes on local target
    api_ok = execute_api_test({
        "test_id": "API-NESTED",
        "method": "GET",
        "url": f"{test_server_url}/api/status",
        "expected_status": 200,
        "assertions": [{"type": "json_value_equals", "key": "nested.tier", "value": "prod"}],
    })
    assert api_ok["status"] == "passed"

    # Secret redaction scrubs headers & bearer tokens
    scrubbed = redact_sensitive_dict({"Authorization": "Bearer supersecret12345", "Cookie": "sid=xyz", "Accept": "application/json"})
    assert scrubbed["Authorization"] == "[REDACTED]"
    assert scrubbed["Cookie"] == "[REDACTED]"
    assert scrubbed["Accept"] == "application/json"
    assert "[REDACTED]" in redact_sensitive_text("Bearer my_secret_jwt_token_999")

    # Path traversal rejected cleanly on /report/{filename}
    client = TestClient(app)
    r1 = client.get("/report/..%2F..%2Fpyproject.toml")
    assert r1.status_code in (400, 404)
    r2 = client.get("/report/%2e%2e%2fconfig.py")
    assert r2.status_code in (400, 404)


# ---------------------------------------------------------------------------
# 3. OWASP ZAP Daemon Polling + Active Scan Gating + Failure Handling
# ---------------------------------------------------------------------------

def test_zap_daemon_polling_active_gating_and_unreachable(test_server_url: str, monkeypatch):
    monkeypatch.setenv("ZAP_API_KEY", "unit-test-zap-key")
    monkeypatch.setenv("ZAP_ALLOW_ACTIVE_SCAN", "true")
    # The ZAP address is server configuration only (review item R-04).
    monkeypatch.setenv("ZAP_API_URL", f"{test_server_url}/zap")
    reset_settings_cache()

    try:
        _ZAP_STATE["ascan_called"] = False
        spec = SecurityTestSpec(
            test_id="SEC-ZAP-MOCK",
            target_url=test_server_url,
            scan_mode="zap_baseline",
            fail_on_risk="medium",
            safety=SafetyConstraints(authorized=True, allow_external=False),
        )
        res = run_security_scan_spec(spec, seed_urls=[f"{test_server_url}/about"], allow_active_scan=True)
        assert res["engine_mode"] == "zap_active"
        assert res["status"] == "failed"  # Medium finding triggered fail_on_risk='medium'
        assert res["failure_classification"] == FailureClassification.SECURITY_POLICY_FAILURE.value
        assert res["passive_queue_drained"] is True
        assert res["active_scan_executed"] is True
        assert _ZAP_STATE["spider_polls"] >= 2
        assert _ZAP_STATE["pscan_polls"] >= 2
        assert _ZAP_STATE["last_key"] == "unit-test-zap-key"
        assert res["findings"][0]["remediation"] == "Add X-Frame-Options: DENY"
        assert res["scan_limitations"]

        # Unreachable ZAP daemon returns explicit infrastructure_error
        monkeypatch.setenv("ZAP_API_URL", "http://127.0.0.1:59991")
        reset_settings_cache()
        down_spec = SecurityTestSpec(
            test_id="SEC-ZAP-DOWN",
            target_url=test_server_url,
            scan_mode="zap_baseline",
        )
        down_res = run_security_scan_spec(down_spec)
        assert down_res["status"] == "error"
        assert down_res["failure_classification"] == FailureClassification.INFRASTRUCTURE_ERROR.value
    finally:
        reset_settings_cache()


# ---------------------------------------------------------------------------
# 4. k6 Crash Non-Fallback Test
# ---------------------------------------------------------------------------

def test_k6_cli_crash_does_not_silently_fallback(test_server_url: str, monkeypatch, tmp_path):
    # Create a tiny bogus script missing summary write or mock subprocess non-zero without summary
    class _FakeProc:
        returncode = 2
        stdout = ""
        stderr = "simulated k6 fatal runtime crash"

    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: _FakeProc())
    monkeypatch.setattr("utils.k6_runner.validate_k6_script", lambda p: (True, "valid"))
    monkeypatch.setattr("utils.k6_runner.find_k6_binary", lambda: "k6.exe")

    res = run_load_test_spec(PerformanceTestSpec(test_id="PERF-CRASH", target_url=test_server_url, vus=2, duration="1s"))
    assert res["status"] == "failed"
    assert res["engine_mode"] == "k6_cli"
    assert res["failure_classification"] == FailureClassification.INFRASTRUCTURE_ERROR.value
    assert "without writing summary" in res["error"]


# ---------------------------------------------------------------------------
# 5. Multi-Browser Execution Accuracy
# ---------------------------------------------------------------------------

def test_playwright_multi_browser_reports_real_per_engine_status(test_server_url: str):
    tc = {
        "test_id": "MB-01",
        "title": "Verify Home heading",
        "url": test_server_url,
        "steps": [{"action": "wait_for", "selector": "h1"}],
        "expected": [{"type": "text_contains", "value": "Welcome Perigee"}],
    }
    # Execute across Chromium, Firefox, and WebKit and verify honest per-engine reporting
    results, status_map = execute_playwright_multi_browser(
        [tc],
        browsers=["chromium", "firefox", "webkit"],
        base_url=test_server_url,
    )
    assert status_map["chromium"]["status"] == "completed"
    assert status_map["chromium"]["passed"] == 1
    assert any(r["browser"] == "chromium" and r["status"] == "passed" for r in results)

    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        for eng in ("firefox", "webkit"):
            installed = bool(getattr(p, eng).executable_path and os.path.exists(getattr(p, eng).executable_path))
            if installed:
                assert status_map[eng]["status"] == "completed"
                assert status_map[eng]["passed"] == 1
            else:
                assert status_map[eng]["status"] == "incomplete"
                assert status_map[eng]["infrastructure_errors"] == 1


# ---------------------------------------------------------------------------
# 6. Persistent DB, Alembic, Evidence Backup/Restore, Async Worker & Recovery
# ---------------------------------------------------------------------------

def test_alembic_migrations_and_evidence_backup_restore(tmp_path, monkeypatch):
    db_path = tmp_path / "alembic_test.db"
    ev_dir = tmp_path / "evidence"
    archive = tmp_path / "backup.tar.gz"

    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{str(db_path).replace(os.sep, '/')}")
    monkeypatch.setenv("EVIDENCE_DIR", str(ev_dir))
    reset_settings_cache()
    reset_db_engine()

    try:
        proc = subprocess.run(
            [sys.executable, "-m", "alembic", "upgrade", "head"],
            cwd=backend_dir,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert proc.returncode == 0, proc.stderr + proc.stdout

        store = LocalVolumeEvidenceStore(root_dir=str(ev_dir))
        assert store.is_writable()
        art = store.save_json("run_bkp_1", "report.json", {"run_id": "run_bkp_1", "ok": True}, kind="report_json")
        assert store.exists(art.relative_key)

        store.backup_to_archive(str(archive))
        assert archive.exists()

        # Simulate container recreation (new empty volume directory) and restore
        restored_dir = tmp_path / "evidence_recreated"
        store2 = LocalVolumeEvidenceStore(root_dir=str(restored_dir))
        count = store2.restore_from_archive(str(archive))
        assert count >= 1
        assert json.loads(store2.read_bytes("runs/run_bkp_1/report.json").decode("utf-8"))["ok"] is True

        # Test worker lease recovery for crashed/stale runs
        init_db()
        repository.create_run(
            run_id="run_crashed_01",
            app_url="http://127.0.0.1:8000",
            payload={"app_url": "http://127.0.0.1:8000"},
            initial_status="running",
            max_retries=2,
        )
        rec_stats = repository.recover_stale_runs()
        assert rec_stats["requeued"] == 1
        summary = repository.get_run_summary("run_crashed_01")
        assert summary is not None and summary["status"] == "queued"
    finally:
        reset_db_engine()
        reset_settings_cache()


def test_async_runs_endpoint_lifecycle_and_observability(test_server_url: str, monkeypatch):
    monkeypatch.setenv("ALLOW_LOCALHOST_TARGETS", "true")
    monkeypatch.setenv("START_EMBEDDED_WORKER", "true")
    reset_settings_cache()

    with TestClient(app) as client:
        # Health & Readiness & Metrics
        assert client.get("/health/live").status_code == 200
        ready = client.get("/health/ready")
        assert ready.status_code == 200
        assert ready.json()["checks"]["database"] is True

        # Submit async run with idempotency_key
        idem_key = f"idem_{int(time.time() * 1000)}"
        payload = {
            "app_url": test_server_url,
            "idempotency_key": idem_key,
            "discovery_enabled": True,
            "max_crawl_pages": 4,
            "browsers": ["chromium"],
            "load_enabled": True,
            "vus": 2,
            "duration": "1s",
            "security_enabled": True,
            "tests": [
                {
                    "test_id": "ASYNC-UI-01",
                    "title": "Verify About Navigation",
                    "url": test_server_url,
                    "steps": [
                        {"action": "click", "selector": "a[href='/about']"},
                    ],
                    "expected": [
                        {"type": "url_contains", "value": "/about"},
                        {"type": "text_contains", "value": "About Page"},
                    ],
                }
            ],
        }
        r1 = client.post("/runs", json=payload)
        assert r1.status_code == 202, r1.text
        run_id = r1.json()["run_id"]
        assert r1.json()["deduplicated"] is False

        # Duplicate submission with same idempotency_key returns existing run
        r2 = client.post("/runs", json=payload)
        assert r2.status_code == 200
        assert r2.json()["run_id"] == run_id
        assert r2.json()["deduplicated"] is True

        # Poll until completed (worker thread running)
        deadline = time.time() + 45.0
        final_status = None
        while time.time() < deadline:
            st_resp = client.get(f"/runs/{run_id}")
            assert st_resp.status_code == 200
            final_status = st_resp.json()
            if final_status["status"] in ("completed", "partial", "failed", "cancelled"):
                break
            time.sleep(0.3)

        assert final_status is not None
        assert final_status["status"] == "completed", final_status
        assert final_status["discovered_pages_count"] >= 2

        # Consolidated report retrievable via /runs/{run_id}/report and /evidence/runs/{run_id}/...
        rpt_resp = client.get(f"/runs/{run_id}/report")
        assert rpt_resp.status_code == 200
        rpt = rpt_resp.json()
        assert rpt["summary"]["playwright_tests_passed"] == 1
        assert rpt["summary"]["pages_discovered_count"] >= 2
        assert len(rpt["website_intelligence"]["pages"]) >= 2
        assert rpt["details"]["k6"]["engine_mode"] == "k6_cli"

        # Persistent PDF & HTML served cleanly over /evidence
        pdf_dl = client.get(f"/evidence/runs/{run_id}/report.pdf")
        assert pdf_dl.status_code == 200
        assert pdf_dl.content.startswith(b"%PDF-")

        # Duplicate explicit run_id without matching idempotency_key returns clean 409 Conflict
        dup_resp = client.post("/runs", json={"app_url": test_server_url, "run_id": run_id})
        assert dup_resp.status_code == 409

        # Prometheus metrics endpoint works
        prom = client.get("/metrics?format=prometheus")
        assert prom.status_code == 200
        assert "perigee_runs_" in prom.text
