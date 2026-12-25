"""Unit tests for Phase 2 feedback-loop packaging, redaction, engine gates, and run comparison."""

from __future__ import annotations

import os
import sys

import pytest

BACKEND_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_ROOT not in sys.path:
    sys.path.insert(0, BACKEND_ROOT)

from utils.feedback_loop import (  # noqa: E402
    build_feedback_bundle,
    check_all_engines_completed,
    compare_execution_runs,
    extract_lineage,
    normalize_evidence_path,
    normalize_selection_mode,
    redact_sensitive,
)


def _sample_report(
    *,
    run_id: str,
    pw_results: list[dict],
    api_results: list[dict] | None = None,
    k6_status: str = "passed",
    k6_avg: float = 120.0,
    k6_p95: float = 210.0,
    k6_err: float = 0.0,
    zap_status: str = "completed",
    zap_findings: list[dict] | None = None,
    engine_executions: list[dict] | None = None,
) -> dict:
    api_list = api_results or []
    pw_passed = sum(1 for r in pw_results if r["status"] == "passed")
    api_passed = sum(1 for r in api_list if r["status"] == "passed")
    total = len(pw_results) + len(api_list)
    passed = pw_passed + api_passed
    return {
        "run_id": run_id,
        "completeness_status": "complete",
        "summary": {
            "total_execution_time_seconds": 12.5,
            "total_tests_run": total,
            "total_tests_passed": passed,
            "total_tests_failed": total - passed,
            "playwright_tests_run": len(pw_results),
            "playwright_tests_passed": pw_passed,
            "playwright_tests_failed": len(pw_results) - pw_passed,
            "api_tests_run": len(api_list),
            "api_tests_passed": api_passed,
            "api_tests_failed": len(api_list) - api_passed,
            "k6_status": k6_status,
            "k6_engine_mode": "k6_native",
            "k6_avg_response_time": k6_avg,
            "k6_p95_response_time": k6_p95,
            "zap_status": zap_status,
            "zap_engine_mode": "passive_http_audit",
            "zap_findings_count": len(zap_findings or []),
        },
        "engine_executions": engine_executions
        if engine_executions is not None
        else [
            {"engine": "playwright", "status": "completed", "engine_mode": "playwright"},
            {"engine": "api", "status": "completed" if api_list else "skipped", "engine_mode": "rest_api"},
            {"engine": "k6", "status": k6_status, "engine_mode": "k6_native"},
            {"engine": "zap", "status": zap_status, "engine_mode": "passive_http_audit"},
        ],
        "details": {
            "playwright": pw_results,
            "api": {"total_run": len(api_list), "passed": api_passed, "failed": len(api_list) - api_passed, "results": api_list},
            "k6": {
                "status": k6_status,
                "engine_mode": "k6_native",
                "total_requests": 40,
                "avg_response_time": k6_avg,
                "p50_response_time": 90.0,
                "p95_response_time": k6_p95,
                "error_rate": k6_err,
                "requests_per_sec": 8.0,
                "threshold_checks": [],
                "targets_tested": ["https://example.org/"],
            },
            "zap": {
                "status": zap_status,
                "engine_mode": "passive_http_audit",
                "active_scan_executed": False,
                "findings": zap_findings or [],
                "scan_limitations": [],
            },
        },
    }


def test_normalize_selection_mode_valid_and_invalid():
    assert normalize_selection_mode("failed") == "failed"
    assert normalize_selection_mode("PASSED") == "passed"
    assert normalize_selection_mode(" all ") == "all"
    with pytest.raises(ValueError):
        normalize_selection_mode("random")


def test_redact_sensitive_strips_credentials_and_bearer():
    payload = {
        "test_id": "T-1",
        "password": "secret-value",
        "auth": {"storage_state": {"cookies": [{"name": "sid", "value": "xyz"}]}, "api_key": "k"},
        "error": "Failed with header Bearer abc.def.ghi",
    }
    redacted = redact_sensitive(payload)
    assert "password" not in redacted
    assert redacted["auth"] == {}
    assert "Bearer [REDACTED]" in redacted["error"]


def test_normalize_evidence_path():
    assert normalize_evidence_path("https://example.org/evidence/runs/r1/shot.png") == "/evidence/runs/r1/shot.png"
    assert normalize_evidence_path("runs/r1/shot.png") == "/evidence/runs/r1/shot.png"
    assert normalize_evidence_path("/evidence/runs/r1/shot.png") == "/evidence/runs/r1/shot.png"
    assert normalize_evidence_path("") == ""


def test_check_all_engines_completed_gates_pending_engines():
    pending_report = _sample_report(
        run_id="r1",
        pw_results=[{"test_id": "T1", "status": "passed"}],
        k6_status="running",
        zap_status="not_run",
        engine_executions=[
            {"engine": "playwright", "status": "completed", "engine_mode": "playwright"},
            {"engine": "k6", "status": "running", "engine_mode": "k6_native"},
            {"engine": "zap", "status": "not_run", "engine_mode": "passive_http_audit"},
        ],
    )
    gate = check_all_engines_completed(
        pending_report,
        {"functional_enabled": True, "api_enabled": False, "load_enabled": True, "security_enabled": True},
    )
    assert gate["all_engines_completed"] is False
    assert set(gate["pending_engines"]) == {"k6", "security"}

    done_report = _sample_report(
        run_id="r2",
        pw_results=[{"test_id": "T1", "status": "passed"}],
        k6_status="passed",
        zap_status="completed",
    )
    done_gate = check_all_engines_completed(
        done_report,
        {"functional_enabled": True, "api_enabled": True, "load_enabled": True, "security_enabled": True, "api_tests": []},
    )
    assert done_gate["all_engines_completed"] is True
    assert done_gate["pending_engines"] == []


@pytest.mark.parametrize(
    ("selection", "expected_ids"),
    [
        ("failed", ["T2"]),
        ("passed", ["T1"]),
        ("all", ["T1", "T2"]),
    ],
)
def test_build_feedback_bundle_filters_and_redacts(selection: str, expected_ids: list[str]):
    report = _sample_report(
        run_id="run_a",
        pw_results=[
            {"test_id": "T1", "name": "Home loads", "status": "passed", "screenshots": ["/evidence/runs/run_a/t1.png"]},
            {
                "test_id": "T2",
                "name": "Submit fails",
                "status": "failed",
                "error": "Timeout waiting for submit",
                "failure_classification": "LOCATOR_FAILURE",
                "steps": [{"step": 1, "action": "click", "status": "failed", "error": "Missing button"}],
                "screenshots": ["runs/run_a/t2.png"],
            },
        ],
        api_results=[
            {"test_id": "API1", "method": "GET", "url": "https://example.org/ok", "status": "passed", "status_code": 200},
            {"test_id": "API2", "method": "POST", "url": "https://example.org/err", "status": "failed", "status_code": 500, "error": "boom"},
        ],
        zap_findings=[{"risk_level": "Medium", "description": "Missing CSP", "affected_url": "https://example.org/"}],
    )
    req_payload = {
        "functional_enabled": True,
        "api_enabled": True,
        "load_enabled": True,
        "security_enabled": True,
        "iteration_no": 2,
        "baseline_run_id": "run_root",
        "tests": [
            {"test_id": "T1", "name": "Home loads", "password": "do-not-leak"},
            {"test_id": "T2", "name": "Submit fails", "token": "do-not-leak"},
        ],
    }
    bundle = build_feedback_bundle(
        run_summary={"run_id": "run_a", "app_url": "https://example.org", "status": "completed"},
        report_data=report,
        requested_payload=req_payload,
        selection=selection,
    )
    assert [c["test_id"] for c in bundle["playwright_cases"]] == expected_ids
    assert bundle["iteration_no"] == 2
    assert bundle["next_iteration_no"] == 3
    assert bundle["baseline_run_id"] == "run_root"
    assert bundle["all_engines_completed"] is True
    assert bundle["counts"]["security_findings_count"] == 1
    assert bundle["k6_summary"]["avg_response_time"] == 120.0
    for case in bundle["playwright_cases"]:
        if case["original_case"]:
            assert "password" not in case["original_case"]
            assert "token" not in case["original_case"]


def test_compare_execution_runs_deltas_and_verdict():
    before = _sample_report(
        run_id="run_1",
        pw_results=[
            {"test_id": "T1", "name": "Login", "status": "failed", "error": "err1", "screenshots": ["/evidence/runs/run_1/t1.png"]},
            {"test_id": "T2", "name": "Search", "status": "passed", "screenshots": ["/evidence/runs/run_1/t2.png"]},
            {"test_id": "T3", "name": "Profile", "status": "failed", "error": "still bad"},
            {"test_id": "T4", "name": "Legacy", "status": "passed"},
        ],
        k6_avg=300.0,
        k6_p95=500.0,
        k6_err=0.1,
        zap_findings=[
            {"risk_level": "Medium", "description": "Missing CSP", "affected_url": "https://example.org/"},
            {"risk_level": "Low", "description": "Old header", "affected_url": "https://example.org/"},
        ],
    )
    after = _sample_report(
        run_id="run_2",
        pw_results=[
            {"test_id": "T1", "name": "Login", "status": "passed", "screenshots": ["/evidence/runs/run_2/t1.png"]},
            {"test_id": "T2", "name": "Search", "status": "passed", "screenshots": ["/evidence/runs/run_2/t2.png"]},
            {"test_id": "T3", "name": "Profile", "status": "failed", "error": "still bad"},
            {"test_id": "T5", "name": "New check", "status": "passed"},
        ],
        k6_avg=180.0,
        k6_p95=280.0,
        k6_err=0.0,
        zap_findings=[
            {"risk_level": "Medium", "description": "Missing CSP", "affected_url": "https://example.org/"},
        ],
    )
    diff = compare_execution_runs(
        before_summary={"run_id": "run_1", "app_url": "https://example.org", "status": "completed", "lineage": extract_lineage(None)},
        before_report=before,
        after_summary={"run_id": "run_2", "app_url": "https://example.org", "status": "completed", "lineage": extract_lineage({"parent_run_id": "run_1", "iteration_no": 2})},
        after_report=after,
    )
    assert diff["verdict"] == "improved"
    assert diff["playwright_counts"] == {
        "fixed": 1,
        "regressed": 0,
        "still_failing": 1,
        "still_passing": 1,
        "new": 1,
        "removed": 1,
    }
    assert diff["summary_delta"]["passed_delta"] == 1
    assert diff["k6_delta"]["avg_response_time_delta"] == -120.0
    assert diff["k6_delta"]["p95_response_time_delta"] == -220.0
    assert len(diff["security_delta"]["resolved"]) == 1
    assert len(diff["security_delta"]["persistent"]) == 1
    assert len(diff["security_delta"]["new"]) == 0
    t1 = next(row for row in diff["playwright_deltas"] if row["test_id"] == "T1")
    assert t1["change"] == "FIXED"
    assert t1["before_screenshots"] == ["/evidence/runs/run_1/t1.png"]
    assert t1["after_screenshots"] == ["/evidence/runs/run_2/t1.png"]


def test_compare_execution_runs_detects_regression():
    before = _sample_report(
        run_id="r1",
        pw_results=[{"test_id": "T1", "status": "passed"}],
    )
    after = _sample_report(
        run_id="r2",
        pw_results=[{"test_id": "T1", "status": "failed", "error": "broken"}],
        zap_findings=[{"risk_level": "High", "description": "Header leak", "affected_url": "https://example.org/"}],
    )
    diff = compare_execution_runs(
        before_summary={"run_id": "r1"},
        before_report=before,
        after_summary={"run_id": "r2"},
        after_report=after,
    )
    assert diff["verdict"] == "regressed"
    assert diff["playwright_counts"]["regressed"] == 1
    assert len(diff["security_delta"]["new"]) == 1
