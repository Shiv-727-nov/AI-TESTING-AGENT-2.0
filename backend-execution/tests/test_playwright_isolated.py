"""Isolated Playwright tests against an in-process local mock HTTP server."""

import http.server
import os
import socketserver
import sys
import threading

import pytest

backend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from fastapi.testclient import TestClient

from contracts.schemas import AuthConfig
from main import app
from utils.playwright_runner import execute_playwright_suite, execute_playwright_test

_MOCK_PAGES = {
    "/": """<!doctype html><html><head><title>ResQ Mock Repo</title></head><body>
        <header><button>Enterprise</button></header>
        <main>
          <h1>Shiv-727-nov / ResQ</h1>
          <nav><a href="/issues" data-testid="issues-link">Issues</a></nav>
          <button data-testid="code-btn" onclick="document.getElementById('clone-box').style.display='block'">Code</button>
          <div id="clone-box" style="display:none"><input type="text" aria-label="Clone with HTTPS url" value="https://mock/resq.git" /></div>
        </main>
    </body></html>""",
    "/issues": """<!doctype html><html><head><title>Issues - ResQ</title></head><body>
        <main>
          <h1>Issues</h1>
          <input type="search" data-testid="search-issues" placeholder="Search all issues" />
          <div id="list">No results matched your search</div>
        </main>
    </body></html>""",
    "/Shiv-727-nov/ResQ": """<!doctype html><html><head><title>ResQ Repo</title></head><body>
        <header><button>Enterprise</button></header>
        <main>
          <nav><a href="/Shiv-727-nov/ResQ/issues">Issues</a></nav>
          <a href="/Shiv-727-nov/ResQ/tree/main/app">app</a>
        </main>
    </body></html>""",
    "/Shiv-727-nov/ResQ/issues": """<!doctype html><html><head><title>Issues</title></head><body>
        <main>
          <a href="/Shiv-727-nov/ResQ">Code</a>
          <input type="search" placeholder="Search issues" />
          <div>No results matched your search</div>
        </main>
    </body></html>""",
    "/Shiv-727-nov/ResQ/tree/main/app": """<!doctype html><html><head><title>app tree</title></head><body>
        <main><a href="/Shiv-727-nov/ResQ/tree/main/app/analytics">analytics</a></main>
    </body></html>""",
    "/Shiv-727-nov/ResQ/tree/main/app/analytics": """<!doctype html><html><head><title>analytics</title></head><body>
        <main><a href="/Shiv-727-nov/ResQ/pulls">Pull requests</a></main>
    </body></html>""",
    "/Shiv-727-nov/ResQ/pulls": """<!doctype html><html><head><title>Pull requests</title></head><body>
        <main><div>No pull requests matched your search</div></main>
    </body></html>""",
    "/login": """<!doctype html><html><head><title>Login</title></head><body>
        <form onsubmit="event.preventDefault(); window.location.href='/dashboard';">
          <input type="email" placeholder="Email" name="email" />
          <input type="password" placeholder="Password" name="password" />
          <button type="submit">Login</button>
        </form>
    </body></html>""",
    "/dashboard": """<!doctype html><html><head><title>Dashboard</title></head><body>
        <main><h1>Welcome Dashboard</h1></main>
    </body></html>""",
    "/spa-delayed": """<!doctype html><html><head><title>SPA App</title></head><body>
        <div id="root"></div>
        <script>
          setTimeout(() => {
            document.getElementById('root').innerHTML =
              '<header><div class="nav-item" onclick="document.getElementById(\\'panel\\').innerText=\\'Catalog Opened\\'" tabindex="0">CATALOG</div></header>' +
              '<main><button type="button">Deluxe Pack $ 42.00</button>' +
              '<label><input type="checkbox" /> + $ 7.50</label>' +
              '<div id="panel">Hydrated Rewards Content</div></main>';
          }, 420);
        </script>
    </body></html>""",
    "/waf-blocked": """<!doctype html><html><head><title>Attention Required! | Cloudflare</title></head><body>
        <div id="cf-wrapper"><h1>Access Denied</h1><p>Verify you are human</p></div>
    </body></html>""",
}


class _MockHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        path = self.path.split("?")[0]
        if path == "/protected-cart":
            self.send_response(302)
            self.send_header("Location", "/login")
            self.end_headers()
            return
        body = _MOCK_PAGES.get(path)
        if body is None:
            self.send_response(404)
            self.end_headers()
            self.wfile.write(b"Not Found")
            return
        self.send_response(403 if path == "/waf-blocked" else 200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(body.encode("utf-8"))

    def log_message(self, format: str, *args: object) -> None:
        return


@pytest.fixture(scope="module")
def mock_server_url():
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler) as httpd:
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        yield f"http://127.0.0.1:{port}"
        httpd.shutdown()


def test_playwright_executes_brain_style_semantic_test_against_mock(mock_server_url: str):
    tc = {
        "test_id": "QA-001",
        "title": "Navigate to repository issues",
        "url": mock_server_url,
        "steps": [
            {"step_number": 1, "action": "Click the Issues link", "target": "issues-link", "test_data": None}
        ],
        "assertions": [
            {"assertion": "URL contains /issues", "verification_method": "URL"}
        ],
    }
    res = execute_playwright_test(tc, base_url=mock_server_url)
    assert res["status"] == "passed", res
    assert res["failure_classification"] == "none"
    assert len(res["screenshots"]) >= 2
    assert os.path.exists(os.path.join(res["evidence_dir"], "network_logs.json"))


def test_playwright_fill_and_text_assertion_against_mock(mock_server_url: str):
    tc = {
        "test_id": "QA-007",
        "title": "Search issues filter",
        "url": f"{mock_server_url}/issues",
        "steps": [
            {"step_number": 1, "action": "Focus the search issues input", "target": "search-issues", "test_data": "is:issue is:open"}
        ],
        "assertions": [
            {"assertion": "Text 'No results matched your search' is visible", "verification_method": "UI text"}
        ],
    }
    res = execute_playwright_test(tc)
    assert res["status"] == "passed", res


def test_playwright_rejects_empty_and_unsupported_tests_without_false_positive():
    empty_res = execute_playwright_test({"test_id": "EMPTY-01", "name": "Empty", "steps": []})
    assert empty_res["status"] == "failed"
    assert empty_res["failure_classification"] == "test_case_error"

    nl_res = execute_playwright_test({
        "test_id": "NL-01",
        "url": "http://127.0.0.1:9999",
        "steps": [{"action": "Do some magic trick"}],
        "expected": [{"type": "url_contains", "value": "/"}],
    })
    assert nl_res["status"] == "failed"
    assert nl_res["failure_classification"] == "unsupported_test"

    bad_assert = execute_playwright_test({
        "test_id": "BAD-AST",
        "url": "http://127.0.0.1:9999",
        "steps": [{"action": "navigate", "value": "http://127.0.0.1:9999"}],
        "expected": [{"type": "assertion", "value": ""}],
    })
    assert bad_assert["status"] == "failed"
    assert bad_assert["failure_classification"] in ("unsupported_test", "test_case_error")


def test_playwright_classifies_locator_and_assertion_failures_without_body_fallback(mock_server_url: str):
    missing_el = execute_playwright_test({
        "test_id": "LOC-FAIL",
        "url": mock_server_url,
        "steps": [
            {"action": "navigate", "value": mock_server_url},
            {"action": "assert", "selector": "#does-not-exist", "value": "ResQ"},
        ],
        "expected": [{"type": "element_visible", "selector": "#does-not-exist"}],
    })
    assert missing_el["status"] == "failed"
    assert missing_el["failure_classification"] == "locator_failure"
    assert missing_el["trace_url"].endswith("trace.zip")

    wrong_text = execute_playwright_test({
        "test_id": "AST-FAIL",
        "url": mock_server_url,
        "steps": [{"action": "navigate", "value": mock_server_url}],
        "expected": [{"type": "text_contains", "value": "This text is definitely missing"}],
    })
    assert wrong_text["status"] == "failed"
    assert wrong_text["failure_classification"] == "assertion_failure"


def test_playwright_suite_and_login_flow_isolation(mock_server_url: str):
    auth = AuthConfig(
        required=True,
        mode="login_flow",
        login_url=f"{mock_server_url}/login",
        username="qa@example.com",
        password="MockPassword123",
    )
    tests = [
        {
            "test_id": "AUTH-01",
            "title": "Dashboard after login",
            "url": f"{mock_server_url}/dashboard",
            "steps": [{"action": "wait_for", "selector": "h1"}],
            "expected": [{"type": "text_contains", "value": "Welcome Dashboard"}],
        },
        {
            "test_id": "SUITE-02",
            "title": "Issues page check",
            "url": f"{mock_server_url}/issues",
            "steps": [{"action": "wait_for", "selector": "[data-testid='search-issues']"}],
            "expected": [{"type": "url_contains", "value": "/issues"}],
        },
    ]
    results = execute_playwright_suite(tests, auth_override=auth, max_workers=2)
    assert len(results) == 2
    assert all(r["status"] == "passed" for r in results)


def test_brain_json_direct_execute_tests_multi_screen_against_mock(mock_server_url: str, run_to_report):
    """Posts a raw Brain TestSuite envelope directly to /execute-tests without manual edits."""
    client = TestClient(app)
    resp = client.post("/execute-tests", json={
        "app_url": f"{mock_server_url}/Shiv-727-nov/ResQ",
        "load_enabled": False,
        "security_enabled": False,
        "api_enabled": False,
        "test_suite": {
            "schema_version": 1,
            "qa": [
                {
                    "test_id": "QA-001",
                    "title": "Navigate to repository issues",
                    "screen_id": "main-repo",
                    "steps": [{"step_number": 1, "action": "Click the Issues link", "target": "issues-link", "test_data": None}],
                    "assertions": [{"assertion": "URL contains /Shiv-727-nov/ResQ/issues", "verification_method": "URL"}],
                },
                {
                    "test_id": "QA-005",
                    "title": "Browse app directory contents",
                    "screen_id": "main-repo",
                    "steps": [{"step_number": 1, "action": "Click the app directory link", "target": "app-dir", "test_data": None}],
                    "assertions": [{"assertion": "URL contains /tree/main/app", "verification_method": "URL"}],
                },
                {
                    "test_id": "QA-011",
                    "title": "Navigate to analytics directory",
                    "screen_id": "app-tree",
                    "steps": [{"step_number": 1, "action": "Click the analytics directory link", "target": "analytics-dir", "test_data": None}],
                    "assertions": [{"assertion": "URL contains /app/analytics", "verification_method": "URL"}],
                },
                {
                    "test_id": "QA-016",
                    "title": "Navigate to pull requests from analytics",
                    "screen_id": "analytics-tree",
                    "steps": [{"step_number": 1, "action": "Click the Pull requests link", "target": "pull-requests-link", "test_data": None}],
                    "assertions": [{"assertion": "URL is /Shiv-727-nov/ResQ/pulls", "verification_method": "URL"}],
                },
                {
                    "test_id": "QA-025",
                    "title": "Pull requests list empty state",
                    "screen_id": "pull-requests",
                    "steps": [{"step_number": 1, "action": "Observe PR list area", "target": None, "test_data": None}],
                    "expected_result": "Shows 'No pull requests matched your search' message.",
                    "assertions": [{"assertion": "Empty state text is visible", "verification_method": "UI text"}],
                },
            ],
            "developer": [
                {"test_id": "UT-001", "title": "Unit check", "assertions": ["1 == 1"]}
            ],
        },
    })
    report_data = run_to_report(client, resp)
    summary = report_data["summary"]
    assert summary["playwright_tests_run"] == 5
    assert summary["playwright_tests_passed"] == 5, report_data["details"]["playwright"]
    assert summary["excluded_tests_count"] == 1


def test_user_selected_browsers_validation_and_forwarding():
    import pytest
    from fastapi.testclient import TestClient
    from main import app
    from utils.playwright_runner import resolve_browser_selection

    assert resolve_browser_selection(browser="firefox") == ["firefox"]
    assert resolve_browser_selection(browser="all") == ["chromium", "firefox", "webkit"]
    assert resolve_browser_selection(browsers=["webkit", "chromium"]) == ["webkit", "chromium"]
    with pytest.raises(ValueError):
        resolve_browser_selection(browsers=["unsupported_browser"])

    client = TestClient(app)
    resp = client.post("/runs", json={"app_url": "http://127.0.0.1:8000", "browsers": ["unsupported_browser"]})
    assert resp.status_code == 422

    func_bad = client.post("/execute/functional", json={"test_id": "B-BAD", "browser": "unsupported_browser"})
    assert func_bad.status_code == 422

    ready = client.get("/health/ready").json()
    assert ready["checks"]["supported_browsers"] == ["chromium", "firefox", "webkit"]


def test_generic_spa_hydration_currency_spacing_clickable_div_and_3_screenshots(mock_server_url: str):
    res = execute_playwright_test(
        {
            "id": "GEN-SPA-01",
            "name": "Delayed SPA hydration + currency whitespace + clickable div",
            "url": f"{mock_server_url}/spa-delayed",
            "steps": [
                {"action": "goto", "value": f"{mock_server_url}/spa-delayed"},
                {"action": "click", "selector": 'role=link[name="CATALOG"]'},
                {"action": "click", "selector": 'role=button[name="Deluxe Pack $42.00"]'},
                {"action": "check", "selector": 'role=checkbox[name="+ $7.50"]'},
            ],
            "expected": [
                {"type": "text_contains", "value": "Catalog Opened"},
                {"type": "text_contains", "value": "Deluxe Pack $42.00"},
            ],
        },
        take_screenshots=True,
    )
    assert res["status"] == "passed", res
    assert len(res["screenshots"]) == 3, res["screenshots"]


def test_generic_waf_blocked_skipped_suite_and_redirect_diagnostics(mock_server_url: str):
    suite_results = execute_playwright_suite(
        [
            {
                "id": "GEN-BLK-01",
                "name": "WAF blocked page",
                "url": f"{mock_server_url}/waf-blocked",
                "steps": [{"action": "goto", "value": f"{mock_server_url}/waf-blocked"}],
                "expected": [{"type": "text_contains", "value": "Welcome"}],
            },
            {
                "id": "GEN-SKIP-01",
                "name": "Unexecutable manual stub",
                "steps": [],
            },
            {
                "id": "GEN-REDIR-01",
                "name": "Protected route redirect diagnostics",
                "url": f"{mock_server_url}/protected-cart",
                "steps": [
                    {"action": "goto", "value": f"{mock_server_url}/protected-cart"},
                    {"action": "click", "selector": "#checkout-now-btn", "timeout_ms": 1200},
                ],
                "expected": [{"type": "url_contains", "value": "/protected-cart"}],
            },
        ],
        hitl_enabled=False,
        max_workers=1,
    )
    by_id = {r["test_id"]: r for r in suite_results}
    assert by_id["GEN-BLK-01"]["status"] == "blocked", by_id["GEN-BLK-01"]
    assert by_id["GEN-BLK-01"]["failure_classification"] == "site_blocked"
    assert by_id["GEN-SKIP-01"]["status"] == "skipped", by_id["GEN-SKIP-01"]
    assert by_id["GEN-REDIR-01"]["status"] == "failed", by_id["GEN-REDIR-01"]
    assert "[Redirected:" in by_id["GEN-REDIR-01"]["error"], by_id["GEN-REDIR-01"]["error"]


def test_hitl_detector_email_and_phone_prompt_messages(mock_server_url: str):
    from hitl.detector import inspect_auth_challenge
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_page()
            page.set_content("""<!doctype html><html><body>
                <div role="dialog" aria-modal="true">
                    <h2>Sign in to continue</h2>
                    <form>
                        <input type="email" placeholder="Enter your email ID" name="email" />
                        <button type="submit">Continue</button>
                    </form>
                </div>
            </body></html>""")
            email_state = inspect_auth_challenge(page)
            assert email_state.is_challenge is True
            assert email_state.challenge_kind == "email_login"
            assert "email id" in email_state.prompt_message.lower()

            page.set_content("""<!doctype html><html><body>
                <div role="dialog" aria-modal="true">
                    <h2>Enter mobile number</h2>
                    <form>
                        <input type="tel" placeholder="Phone number" name="mobile" />
                        <button type="submit">Send OTP</button>
                    </form>
                </div>
            </body></html>""")
            phone_state = inspect_auth_challenge(page)
            assert phone_state.is_challenge is True
            assert phone_state.challenge_kind == "phone_login"
            assert "phone" in phone_state.prompt_message.lower()
        finally:
            browser.close()
