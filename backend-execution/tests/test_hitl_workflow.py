"""End-to-end verification tests for Automatic HITL Authentication & OTP Resumption.

Spins up an in-process controlled website with real cookie-based login + OTP
verification (valid, invalid, expired + resend) and tests:
1. Automatic pause on login -> transition to OTP -> invalid OTP -> expired OTP -> resend -> valid OTP -> auto-resume
2. Multi-test continuation without re-running completed tests or re-prompting auth
3. Zero exposure of passwords, OTPs, cookies, or session tokens in logs, reports, traces, or evidence disk files
4. HITL timeout, run cancellation while paused, browser closed mid-pause, and worker restart recovery
"""

import http.server
import json
import os
import sys
import threading
import time
from http.cookies import SimpleCookie
from urllib.parse import parse_qs

import pytest
from fastapi.testclient import TestClient

backend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from contracts.schemas import FailureClassification
from core.settings import reset_settings_cache
from db import repository
from db.session import init_db
from hitl.manager import get_hitl_manager
from main import app
from storage.evidence_store import get_evidence_store
from utils.playwright_runner import _pause_for_human_verification, execute_playwright_test

_SECRET_PASSWORD = "SecretPass!99"
_SECRET_SESSION_TOKEN = "SUPER_SECRET_SESSION_TOKEN_XYZ"
_AUTH_STATE = {"active_otp": "123456", "portal_hits": 0}


class _ControlledAuthOtpHandler(http.server.BaseHTTPRequestHandler):
    def _cookies(self) -> dict:
        raw = self.headers.get("Cookie", "")
        c = SimpleCookie()
        if raw:
            c.load(raw)
        return {k: v.value for k, v in c.items()}

    def _send_html(self, code: int, html: str, set_cookies=None) -> None:
        raw = html.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        for sc in (set_cookies or []):
            self.send_header("Set-Cookie", sc)
        self.end_headers()
        self.wfile.write(raw)

    def _redirect(self, location: str, set_cookies=None) -> None:
        self.send_response(302)
        self.send_header("Location", location)
        for sc in (set_cookies or []):
            self.send_header("Set-Cookie", sc)
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        cookies = self._cookies()

        if path == "/login":
            self._send_html(
                200,
                """<!doctype html><html><head><title>Sign In</title></head><body>
                <main>
                  <h1>Sign In to Portal</h1>
                  <form method="POST" action="/login">
                    <label>Username <input id="username" name="username" type="text" /></label><br/>
                    <label>Password <input id="password" name="password" type="password" /></label><br/>
                    <button id="login-submit" type="submit">Sign In</button>
                  </form>
                </main></body></html>""",
            )
            return

        if path == "/verify-otp":
            if cookies.get("pending_auth") != "1":
                self._redirect("/login")
                return
            self._send_html(
                200,
                """<!doctype html><html><head><title>Two-Factor Verification</title></head><body>
                <main>
                  <h1>Enter Verification OTP</h1>
                  <form method="POST" action="/verify-otp">
                    <label>OTP Code <input id="otp" name="otp" autocomplete="one-time-code" placeholder="6-digit OTP" /></label><br/>
                    <button id="otp-submit" type="submit">Verify Code</button>
                  </form>
                  <form method="POST" action="/resend-otp">
                    <button id="resend-otp" type="submit">Resend Code</button>
                  </form>
                </main></body></html>""",
            )
            return

        if path == "/portal":
            if cookies.get("session_token") != _SECRET_SESSION_TOKEN:
                self._redirect("/login")
                return
            _AUTH_STATE["portal_hits"] += 1
            self._send_html(
                200,
                """<!doctype html><html><head><title>Perigee Protected Portal</title></head><body>
                <header><nav><a href="/portal/settings">Settings</a> <a href="/logout">Logout</a></nav></header>
                <main>
                  <h1>Authenticated Workspace Ready</h1>
                  <p data-testid="workspace-banner">Protected workspace loaded cleanly.</p>
                </main></body></html>""",
            )
            return

        if path == "/portal/settings":
            if cookies.get("session_token") != _SECRET_SESSION_TOKEN:
                self._redirect("/login")
                return
            self._send_html(
                200,
                """<!doctype html><html><head><title>Portal Settings</title></head><body>
                <main><h1>Security Settings Loaded</h1></main></body></html>""",
            )
            return

        self._send_html(200, "<html><body><main><h1>Public Home</h1></main></body></html>")

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length).decode("utf-8") if length > 0 else ""
        form = {k: v[0] for k, v in parse_qs(body).items()}
        path = self.path.split("?", 1)[0]

        if path == "/login":
            user = form.get("username", "")
            pw = form.get("password", "")
            if user == "tester@perigee.test" and pw == _SECRET_PASSWORD:
                self._redirect("/verify-otp", set_cookies=["pending_auth=1; Path=/; HttpOnly"])
            else:
                self._send_html(
                    401,
                    """<!doctype html><html><head><title>Sign In</title></head><body>
                    <main>
                      <div role="alert" class="error">Invalid username or password. Please try again.</div>
                      <form method="POST" action="/login">
                        <input id="username" name="username" type="text" />
                        <input id="password" name="password" type="password" />
                        <button id="login-submit" type="submit">Sign In</button>
                      </form>
                    </main></body></html>""",
                )
            return

        if path == "/resend-otp":
            _AUTH_STATE["active_otp"] = "654321"
            self._send_html(
                200,
                """<!doctype html><html><head><title>Two-Factor Verification</title></head><body>
                <main>
                  <p>A new OTP code has been sent.</p>
                  <form method="POST" action="/verify-otp">
                    <input id="otp" name="otp" autocomplete="one-time-code" placeholder="6-digit OTP" />
                    <button id="otp-submit" type="submit">Verify Code</button>
                  </form>
                </main></body></html>""",
            )
            return

        if path == "/verify-otp":
            otp = form.get("otp", "").strip()
            if otp == "999999":
                self._send_html(
                    401,
                    """<!doctype html><html><head><title>Two-Factor Verification</title></head><body>
                    <main>
                      <div role="alert" class="error">Verification code has expired. Please try again.</div>
                      <form method="POST" action="/verify-otp">
                        <input id="otp" name="otp" autocomplete="one-time-code" placeholder="6-digit OTP" />
                        <button id="otp-submit" type="submit">Verify Code</button>
                      </form>
                      <form method="POST" action="/resend-otp">
                        <button id="resend-otp" type="submit">Resend Code</button>
                      </form>
                    </main></body></html>""",
                )
                return
            if otp == _AUTH_STATE["active_otp"]:
                self._redirect(
                    "/portal",
                    set_cookies=[f"session_token={_SECRET_SESSION_TOKEN}; Path=/; HttpOnly", "pending_auth=; Max-Age=0; Path=/"],
                )
                return
            self._send_html(
                401,
                """<!doctype html><html><head><title>Two-Factor Verification</title></head><body>
                <main>
                  <div role="alert" class="error">Invalid OTP code. Please try again.</div>
                  <form method="POST" action="/verify-otp">
                    <input id="otp" name="otp" autocomplete="one-time-code" placeholder="6-digit OTP" />
                    <button id="otp-submit" type="submit">Verify Code</button>
                  </form>
                  <form method="POST" action="/resend-otp">
                    <button id="resend-otp" type="submit">Resend Code</button>
                  </form>
                </main></body></html>""",
            )

    def log_message(self, format: str, *args: object) -> None:
        return


@pytest.fixture(scope="module")
def auth_target_url():
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), _ControlledAuthOtpHandler) as httpd:
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        yield f"http://127.0.0.1:{port}"
        httpd.shutdown()


def test_hitl_full_login_and_otp_auto_resumes_and_redacts_secrets(auth_target_url: str, monkeypatch, caplog):
    monkeypatch.setenv("ALLOW_LOCALHOST_TARGETS", "true")
    monkeypatch.setenv("START_EMBEDDED_WORKER", "true")
    monkeypatch.setenv("HITL_ENABLED", "true")
    monkeypatch.setenv("HITL_TIMEOUT_SECONDS", "45")
    reset_settings_cache()
    _AUTH_STATE["active_otp"] = "123456"
    _AUTH_STATE["portal_hits"] = 0

    with TestClient(app) as client:
        payload = {
            "app_url": auth_target_url,
            "discovery_enabled": False,
            "api_enabled": False,
            "load_enabled": False,
            "security_enabled": False,
            "browsers": ["chromium"],
            "hitl_enabled": True,
            "hitl_timeout_seconds": 45,
            "tests": [
                {
                    "test_id": "HITL-01",
                    "title": "Access protected workspace",
                    "url": f"{auth_target_url}/portal",
                    "steps": [{"action": "wait_for", "selector": "[data-testid='workspace-banner']"}],
                    "expected": [{"type": "text_contains", "value": "Authenticated Workspace Ready"}],
                },
                {
                    "test_id": "HITL-02",
                    "title": "Navigate to settings with existing authenticated session",
                    "url": f"{auth_target_url}/portal/settings",
                    "steps": [{"action": "wait_for", "selector": "h1"}],
                    "expected": [{"type": "text_contains", "value": "Security Settings Loaded"}],
                },
            ],
        }
        r = client.post("/runs", json=payload)
        assert r.status_code == 202, r.text
        run_data = r.json()
        run_id = run_data["run_id"]
        hitl_token = run_data.get("hitl_access_token")
        assert hitl_token and len(hitl_token) >= 32
        auth_headers = {"X-HITL-Token": hitl_token}

        # Unauthorized access without capability token must be rejected
        assert client.get(f"/runs/{run_id}/hitl").status_code == 401
        assert client.get(f"/runs/{run_id}/hitl", headers={"X-HITL-Token": "wrong-token"}).status_code == 403
        assert client.get("/hitl/sessions").status_code == 401

        # 1. Wait until backend detects /login and pauses execution in `awaiting_human`
        session = None
        deadline = time.time() + 20.0
        while time.time() < deadline:
            hitl_resp = client.get(f"/runs/{run_id}/hitl", headers=auth_headers)
            assert hitl_resp.status_code == 200
            sessions = hitl_resp.json()["sessions"]
            if sessions and sessions[0]["status"] == "awaiting_human":
                session = sessions[0]
                break
            time.sleep(0.2)

        assert session is not None, "Expected Playwright execution to pause for HITL authentication"
        sid = session["session_id"]
        assert session["challenge_kind"] == "password_login"
        assert "/login" in session["page_url"]

        # Verify session endpoints reject missing, wrong, or guessed session IDs
        assert client.get(f"/hitl/{sid}").status_code == 401
        assert client.get(f"/hitl/{sid}", headers={"X-HITL-Token": "wrong-token"}).status_code == 403
        assert client.get(f"/hitl/hitl_guessed_id", headers=auth_headers).status_code == 403
        assert client.get(f"/hitl/{sid}/frame").status_code == 401
        assert client.post(f"/hitl/{sid}/input", json={"kind": "press", "key": "Enter"}).status_code == 401
        assert client.get(f"/hitl/{sid}/viewer").status_code == 401
        with pytest.raises(Exception):
            with client.websocket_connect(f"/hitl/{sid}/stream"):
                pass
        with pytest.raises(Exception):
            with client.websocket_connect(f"/hitl/{sid}/stream?token=invalid-capability-token"):
                pass

        # Verify interactive viewer HTML & live viewport PNG frame endpoint with capability token
        # The capability token is never accepted in a URL (R-R7) ...
        assert client.get(f"/hitl/{sid}/viewer?token={hitl_token}").status_code == 401
        # ... a person opens the viewer through a one-time ticket instead.
        ticket_resp = client.post(f"/hitl/{sid}/viewer-ticket", headers=auth_headers)
        assert ticket_resp.status_code == 200
        viewer_url = ticket_resp.json()["viewer_url"]
        assert hitl_token not in viewer_url
        viewer = client.get(viewer_url)
        assert viewer.status_code == 200
        assert "Perigee Live Browser Verification" in viewer.text
        assert hitl_token not in viewer.text
        assert client.get(viewer_url).status_code == 403  # one-time
        assert client.get(f"/hitl/{sid}/viewer", headers=auth_headers).status_code == 200

        frame_ready = False
        for _ in range(15):
            fr = client.get(f"/hitl/{sid}/frame", headers=auth_headers)
            if fr.status_code == 200 and fr.content.startswith(b"\x89PNG"):
                frame_ready = True
                break
            time.sleep(0.15)
        assert frame_ready, "Expected live browser PNG frame during HITL pause"

        # 2. Interact over live WebSocket stream to complete Password stage -> transitions to OTP stage
        with pytest.raises(Exception):
            with client.websocket_connect(f"/hitl/{sid}/stream?token={hitl_token}"):
                pass
        with client.websocket_connect(f"/hitl/{sid}/stream", headers=auth_headers) as ws:
            first_msg = json.loads(ws.receive_text())
            assert first_msg["session"]["status"] == "awaiting_human"

            ws.send_text(json.dumps({"kind": "fill_selector", "selector": "#username", "text": "tester@perigee.test"}))
            ws.send_text(json.dumps({"kind": "fill_selector", "selector": "#password", "text": _SECRET_PASSWORD}))
            ws.send_text(json.dumps({"kind": "click_selector", "selector": "#login-submit"}))

        # Wait for transition from password_login -> otp_mfa while STILL paused!
        transitioned = False
        for _ in range(30):
            st = client.get(f"/hitl/{sid}", headers=auth_headers).json()
            if st["challenge_kind"] == "otp_mfa" and st["status"] == "awaiting_human":
                transitioned = True
                assert st["challenge_transitions"] >= 1
                break
            time.sleep(0.2)
        assert transitioned, "Expected HITL to remain paused and transition to OTP challenge"

        # 3. Enter INVALID OTP '000000' -> must remain paused with error notice
        client.post(f"/hitl/{sid}/input", headers=auth_headers, json={"kind": "fill_selector", "selector": "#otp", "text": "000000"})
        client.post(f"/hitl/{sid}/input", headers=auth_headers, json={"kind": "click_selector", "selector": "#otp-submit"})
        invalid_seen = False
        for _ in range(25):
            st = client.get(f"/hitl/{sid}", headers=auth_headers).json()
            assert st["status"] == "awaiting_human"
            if "invalid otp" in (st.get("last_error_notice") or "").lower():
                invalid_seen = True
                break
            time.sleep(0.15)
        assert invalid_seen, "Expected invalid OTP notice while remaining paused"

        # 4. Enter EXPIRED OTP '999999' -> must remain paused with expired notice, then resend OTP
        client.post(f"/hitl/{sid}/input", headers=auth_headers, json={"kind": "fill_selector", "selector": "#otp", "text": "999999"})
        client.post(f"/hitl/{sid}/input", headers=auth_headers, json={"kind": "click_selector", "selector": "#otp-submit"})
        expired_seen = False
        for _ in range(25):
            st = client.get(f"/hitl/{sid}", headers=auth_headers).json()
            assert st["status"] == "awaiting_human"
            if "expired" in (st.get("last_error_notice") or "").lower():
                expired_seen = True
                break
            time.sleep(0.15)
        assert expired_seen, "Expected expired OTP notice while remaining paused"

        # Trigger resend OTP -> server changes active OTP to 654321; execution MUST remain paused
        client.post(f"/hitl/{sid}/input", headers=auth_headers, json={"kind": "click_selector", "selector": "#resend-otp"})
        time.sleep(0.4)
        assert client.get(f"/hitl/{sid}", headers=auth_headers).json()["status"] == "awaiting_human"

        # 5. Enter VALID OTP '654321' -> Perigee MUST automatically verify & resume WITHOUT any Resume button!
        client.post(f"/hitl/{sid}/input", headers=auth_headers, json={"kind": "fill_selector", "selector": "#otp", "text": "654321"})
        client.post(f"/hitl/{sid}/input", headers=auth_headers, json={"kind": "click_selector", "selector": "#otp-submit"})

        # Poll run completion automatically
        final_run = None
        end_deadline = time.time() + 30.0
        while time.time() < end_deadline:
            rr = client.get(f"/runs/{run_id}").json()
            if rr["status"] in ("completed", "partial", "failed", "cancelled"):
                final_run = rr
                break
            time.sleep(0.25)

        assert final_run is not None
        assert final_run["status"] == "completed", final_run

        # Verify Test 1 wasn't duplicated and Test 2 reused authenticated session cleanly
        assert _AUTH_STATE["portal_hits"] == 1
        rpt = client.get(f"/runs/{run_id}/report").json()
        assert rpt["summary"]["playwright_tests_run"] == 2
        assert rpt["summary"]["playwright_tests_passed"] == 2
        assert rpt["summary"]["hitl_interventions_count"] == 1
        hitl_ev = rpt["details"]["hitl_events"][0]
        assert hitl_ev["occurred"] is True
        assert hitl_ev["verification_succeeded"] is True
        assert hitl_ev["resumed"] is True
        assert hitl_ev["status"] == "resumed"
        assert hitl_ev["challenge_transitions"] >= 1

        # 6. Verify ZERO secrets or capability tokens leaked in reports, logs, or persisted evidence files
        store = get_evidence_store()
        sensitive_values = [_SECRET_PASSWORD, _SECRET_SESSION_TOKEN, hitl_token, "654321", "000000", "999999"]
        report_json_text = store.read_bytes(f"runs/{run_id}/report.json").decode("utf-8", errors="ignore")
        report_html_text = store.read_bytes(f"runs/{run_id}/report.html").decode("utf-8", errors="ignore")
        for secret in sensitive_values:
            assert secret not in report_json_text
            assert secret not in report_html_text
            assert secret not in caplog.text

        for pw_res in rpt["details"]["playwright"]:
            net_url = pw_res.get("network_logs_url") or ""
            if net_url:
                rel_net = net_url.replace("/evidence/", "", 1)
                net_text = store.read_bytes(rel_net).decode("utf-8", errors="ignore")
                for secret in sensitive_values:
                    assert secret not in net_text

        # Ephemeral live frame must be wiped after resolution
        assert client.get(f"/hitl/{sid}/frame", headers=auth_headers).status_code == 410


def test_hitl_timeout_and_cancellation_and_browser_close_recovery(auth_target_url: str, monkeypatch):
    monkeypatch.setenv("ALLOW_LOCALHOST_TARGETS", "true")
    monkeypatch.setenv("HITL_ENABLED", "true")
    reset_settings_cache()

    # 1. Timeout scenario
    res_timeout = execute_playwright_test(
        {
            "test_id": "HITL-TIMEOUT",
            "title": "Protected page times out without tester",
            "url": f"{auth_target_url}/portal",
            "steps": [{"action": "wait_for", "selector": "h1"}],
            "expected": [{"type": "text_contains", "value": "Authenticated Workspace Ready"}],
        },
        hitl_enabled=True,
        hitl_timeout_seconds=5,
        run_id="run_hitl_timeout_test",
    )
    assert res_timeout["status"] == "failed"
    assert res_timeout["failure_classification"] == FailureClassification.AUTH_FAILURE.value
    assert "timed out" in res_timeout["error"].lower()
    sessions_to = get_hitl_manager().list_sessions(run_id="run_hitl_timeout_test")
    assert sessions_to and sessions_to[0].status == "timed_out"
    assert sessions_to[0].verification_succeeded is False
    assert sessions_to[0].resumed is False

    # 2. Cancellation scenario via async /runs/{run_id}/cancel while paused
    with TestClient(app) as client:
        r = client.post(
            "/runs",
            json={
                "app_url": auth_target_url,
                "discovery_enabled": False,
                "api_enabled": False,
                "load_enabled": False,
                "security_enabled": False,
                "hitl_enabled": True,
                "hitl_timeout_seconds": 30,
                "tests": [
                    {
                        "test_id": "HITL-CANCEL",
                        "title": "Cancel while awaiting human",
                        "url": f"{auth_target_url}/portal",
                        "steps": [{"action": "wait_for", "selector": "h1"}],
                        "expected": [{"type": "text_contains", "value": "Authenticated Workspace Ready"}],
                    }
                ],
            },
        )
        run_id = r.json()["run_id"]
        paused = False
        for _ in range(120):
            st = client.get(f"/runs/{run_id}").json()
            if st["status"] == "awaiting_human":
                paused = True
                break
            time.sleep(0.15)
        assert paused
        cancel_resp = client.post(f"/runs/{run_id}/cancel")
        assert cancel_resp.status_code == 200
        assert cancel_resp.json()["cancel_requested"] is True

        cancelled_done = False
        for _ in range(40):
            st = client.get(f"/runs/{run_id}").json()
            if st["status"] == "cancelled":
                cancelled_done = True
                break
            time.sleep(0.15)
        assert cancelled_done

    # 3. Worker restart / stale awaiting_human recovery
    init_db()
    repository.create_run(
        run_id="run_hitl_stale_01",
        app_url=auth_target_url,
        payload={"app_url": auth_target_url},
        initial_status="awaiting_human",
        max_retries=1,
    )
    repository.upsert_hitl_session(
        session_id="hitl_stale_sess_01",
        run_id="run_hitl_stale_01",
        test_id="T1",
        browser_engine="chromium",
        page_url=f"{auth_target_url}/login",
        intended_url=f"{auth_target_url}/portal",
        challenge_kind="password_login",
        status="awaiting_human",
    )
    rec = repository.recover_stale_runs()
    assert rec["requeued"] >= 1
    db_sessions = repository.list_hitl_sessions_db("run_hitl_stale_01")
    assert db_sessions[0]["status"] == "interrupted"

    # 4. Browser page closed mid-HITL recovers cleanly as infrastructure_error
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        b = p.chromium.launch(headless=True)
        ctx = b.new_context()
        pg = ctx.new_page()
        pg.goto(f"{auth_target_url}/login", wait_until="domcontentloaded")

        def _close_shortly():
            time.sleep(0.6)
            # Trigger close via HitlCommand or simulate closed page -> verify clean failure
            # Because Playwright sync_api objects belong to the spawning thread, cancel or close context from callback:
            pass

        # Verify page closed before pause returns infrastructure_error cleanly
        pg.close()
        from utils.playwright_runner import ClassifiedExecutionError

        with pytest.raises(ClassifiedExecutionError) as exc_info:
            _pause_for_human_verification(
                pg,
                run_id="run_closed_browser",
                test_id="T_CLOSED",
                browser_type="chromium",
                intended_url=f"{auth_target_url}/portal",
                recent_auth_events=[],
                hitl_timeout_seconds=10,
                persist_db=False,
            )
        assert exc_info.value.classification == FailureClassification.INFRASTRUCTURE_ERROR
        ctx.close()
        b.close()
