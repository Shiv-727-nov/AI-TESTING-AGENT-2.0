import os
import sys

backend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

def test_report_list_endpoint():
    response = client.get("/report/")
    assert response.status_code == 200
    json_data = response.json()
    assert "reports" in json_data

def test_report_latest_or_not_found():
    response = client.get("/report/latest")
    assert response.status_code in [200, 404]


def test_generate_report_handles_unicode_and_outputs_valid_pdf(tmp_path):
    from utils.report_generator import generate_report

    pw_results = [
        {
            "test_id": "QA-037",
            "name": "Milestones empty state — verify",
            "status": "failed",
            "failure_classification": "assertion_failure",
            "error": "Expected 'You haven\u2019t created any Milestones.' \u2192 not found " + ("X" * 160),
            "steps": [{"step": 1, "action": "navigate", "status": "passed"}],
        }
    ]
    res = generate_report(
        playwright_results=pw_results,
        k6_result={"status": "passed", "avg_response_time_ms": 12.3, "engine_mode": "k6_cli"},
        zap_result={"status": "completed", "alerts": [{"risk": "Low", "alert": "Missing CSP", "url": "http://127.0.0.1/"}], "engine_mode": "passive_http_audit"},
        output_dir=str(tmp_path),
        execution_time_seconds=1.5,
        api_result={"total_run": 1, "passed": 1, "failed": 0, "results": [{"test_id": "API-1", "method": "GET", "url": "http://127.0.0.1/", "status": "passed", "response_time_ms": 5.0}]},
        excluded_tests=[{"test_id": "UT-001", "title": "Unit helper \u2014 pytest", "engine": "unit", "reason": "Unit test"}],
        run_id="run_pdf_unicode_test",
    )
    assert res["pdf_report"] is not None
    rel_pdf = res["pdf_report"].replace("/evidence/", "", 1)
    pdf_bytes = (tmp_path / rel_pdf).read_bytes()
    assert pdf_bytes.startswith(b"%PDF-"), f"Expected valid PDF header, got: {pdf_bytes[:120]!r}"


def test_generate_report_separates_blocked_and_skipped_from_failed(tmp_path):
    from utils.report_generator import generate_report

    pw_results = [
        {"test_id": "TC-PASS", "name": "Pass case", "status": "passed", "steps": [{"step": 1, "action": "navigate", "status": "passed"}]},
        {"test_id": "TC-FAIL", "name": "Fail case", "status": "failed", "failure_classification": "assertion_failure", "error": "Mismatch", "steps": []},
        {"test_id": "TC-BLK", "name": "Blocked case", "status": "blocked", "failure_classification": "site_blocked", "error": "HTTP 403 WAF", "steps": []},
        {"test_id": "TC-SKIP", "name": "Skipped manual case", "status": "skipped", "failure_classification": "unsupported_test", "error": "Manual only", "steps": []},
    ]
    res = generate_report(
        playwright_results=pw_results,
        k6_result={"status": "skipped"},
        zap_result={"status": "skipped"},
        output_dir=str(tmp_path),
        execution_time_seconds=2.0,
        run_id="run_status_separation_test",
    )
    summary = res["data"]["summary"]
    assert summary["playwright_tests_run"] == 4
    assert summary["playwright_tests_passed"] == 1
    assert summary["playwright_tests_failed"] == 1
    assert summary["playwright_tests_blocked"] == 1
    assert summary["playwright_tests_skipped"] == 1
    assert summary["total_tests_failed"] == 1
    assert summary["total_tests_blocked"] == 1
    assert summary["total_tests_skipped"] == 1
    # 1 passed out of 3 evaluated (4 total - 1 skipped) = 33.3%
    assert summary["accuracy_percentage"] == 33.3
    rel_html = res["html_report"].replace("/evidence/", "", 1)
    html_text = (tmp_path / rel_html).read_text(encoding="utf-8")
    assert "badge-blocked" in html_text
    assert "badge-skipped" in html_text
