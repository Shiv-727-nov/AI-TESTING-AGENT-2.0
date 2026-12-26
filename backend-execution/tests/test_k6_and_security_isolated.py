"""Isolated k6, Security, and Full-Pipeline integration tests against local mock HTTP server."""

import http.server
import os
import socketserver
import sys
import threading

import pytest
from fastapi.testclient import TestClient

backend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from contracts.schemas import FailureClassification, PerformanceTestSpec, SecurityTestSpec
from main import app
from utils.k6_runner import run_load_test_spec, validate_k6_script
from utils.zap_runner import run_security_scan_spec


class _MockTargetHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path == "/fail":
            self.send_response(500)
            self.end_headers()
            self.wfile.write(b"Server Error")
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Credentials", "true")
        self.send_header("Server", "MockServer/1.0")
        self.send_header("Set-Cookie", "session=abc123; Path=/")
        self.end_headers()
        self.wfile.write(b"<html><body><main><h1>Mock App</h1></main></body></html>")

    def log_message(self, format: str, *args: object) -> None:
        return


@pytest.fixture(scope="module")
def mock_http_url():
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockTargetHandler) as httpd:
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        yield f"http://127.0.0.1:{port}"
        httpd.shutdown()


def test_k6_script_static_validation():
    script_path = os.path.join(backend_dir, "k6", "load_test.js")
    ok, msg = validate_k6_script(script_path)
    assert ok is True, msg


def test_k6_runner_thresholds_and_safety_isolated(mock_http_url: str):
    # 1. Passing load test against local mock
    pass_spec = PerformanceTestSpec(
        test_id="PERF-OK",
        target_url=mock_http_url,
        vus=2,
        duration="1s",
        thresholds={"max_error_rate": 0.05, "max_p95_ms": 5000.0},
    )
    res_ok = run_load_test_spec(pass_spec)
    assert res_ok["status"] == "passed"
    assert res_ok["total_requests"] >= 1
    assert res_ok["error_rate"] == 0.0

    # 2. HTTP 500 endpoint must fail with performance_threshold_failure (never false pass)
    fail_spec = PerformanceTestSpec(
        test_id="PERF-500",
        target_url=f"{mock_http_url}/fail",
        vus=2,
        duration="1s",
        thresholds={"max_error_rate": 0.05},
    )
    res_fail = run_load_test_spec(fail_spec)
    assert res_fail["status"] == "failed"
    assert res_fail["failure_classification"] == FailureClassification.PERFORMANCE_THRESHOLD_FAILURE.value
    assert res_fail["error_rate"] == 1.0

    # 3. Unreachable local port classifies as infrastructure_error
    down_spec = PerformanceTestSpec(
        test_id="PERF-DOWN",
        target_url="http://127.0.0.1:59999",
        vus=1,
        duration="1s",
    )
    res_down = run_load_test_spec(down_spec)
    assert res_down["status"] == "failed"
    assert res_down["failure_classification"] == FailureClassification.INFRASTRUCTURE_ERROR.value

    # 4. External target without authorization is blocked safely
    blocked = run_load_test_spec(PerformanceTestSpec(target_url="https://example.com", vus=1, duration="1s"))
    assert blocked["status"] == "rejected"
    assert blocked["failure_classification"] == FailureClassification.SAFETY_BLOCKED.value


def test_security_runner_findings_classification_and_safety(mock_http_url: str):
    # 1. Passive HTTP audit against local mock detects missing headers, insecure CORS, cookie flags
    sec_spec = SecurityTestSpec(
        test_id="SEC-LOCAL",
        target_url=mock_http_url,
        fail_on_risk="high",
    )
    res = run_security_scan_spec(sec_spec)
    assert res["engine_mode"] == "passive_http_audit"
    assert res["status"] == "failed"
    assert res["failure_classification"] == FailureClassification.SECURITY_POLICY_FAILURE.value
    descriptions = [f["description"] for f in res["findings"]]
    assert any("Content-Security-Policy" in d for d in descriptions)
    assert any("CORS" in d for d in descriptions)
    assert any("HttpOnly" in d for d in descriptions)
    assert all("cwe_id" in f and "owasp_category" in f for f in res["findings"])

    # 2. Unreachable port classifies as infrastructure_error (not fake Low finding)
    down_res = run_security_scan_spec(SecurityTestSpec(target_url="http://127.0.0.1:59998"))
    assert down_res["status"] == "error"
    assert down_res["failure_classification"] == FailureClassification.INFRASTRUCTURE_ERROR.value

    # 3. Unauthorized external scan is blocked safely
    blocked = run_security_scan_spec(SecurityTestSpec(target_url="https://example.com"))
    assert blocked["status"] == "rejected"
    assert blocked["failure_classification"] == FailureClassification.SAFETY_BLOCKED.value


def test_full_execute_tests_endpoint_against_local_mock(mock_http_url: str, run_to_report):
    client = TestClient(app)
    resp = client.post("/execute-tests", json={
        "run_id": "run_isolated_test_01",
        "app_url": mock_http_url,
        "vus": 2,
        "duration": "1s",
        "raw_test_suite": {
            "id": "suite-1",
            "test_suite": {
                "schema_version": 1,
                "qa": [
                    {
                        "test_id": "QA-MOCK-01",
                        "title": "Verify mock heading",
                        "category": "ui",
                        "test_level": "UI",
                        "steps": [{"step_number": 1, "action": "wait_for", "selector": "h1"}],
                        "assertions": [{"assertion": "Text 'Mock App' is visible", "verification_method": "UI text"}],
                    }
                ],
                "developer": [
                    {"test_id": "UT-MOCK-01", "title": "Unit check", "assertions": ["1 == 1"]}
                ],
            },
        },
    })
    data = run_to_report(client, resp)
    assert data["run_id"] == "run_isolated_test_01"
    assert data["summary"]["playwright_tests_run"] == 1
    assert data["summary"]["playwright_tests_passed"] == 1
    assert data["summary"]["excluded_tests_count"] == 1
    assert data["summary"]["api_tests_passed"] == 1
    assert data["summary"]["k6_status"] == "passed"
    assert data["summary"]["zap_findings_count"] > 0


def test_secure_httponly_samesite_cookie_has_no_false_positives():
    import httpx
    from utils.zap_runner import _audit_headers_and_cookies

    req = httpx.Request("GET", "https://app.example.test/")
    resp = httpx.Response(
        200,
        headers={
            "Set-Cookie": "sid=abc123; Path=/; Secure; HttpOnly; SameSite=Lax",
        },
        request=req,
    )
    findings = _audit_headers_and_cookies(
        "https://app.example.test/",
        {},
        resp.cookies,
        ["cookies"],
    )
    assert findings == [], findings
