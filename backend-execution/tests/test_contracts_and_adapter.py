"""Offline unit tests for Contract v2 schemas, Brain-to-Backend adapter, and validators."""

import json
import os
import sys

backend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from fastapi.testclient import TestClient

from contracts import (
    FailureClassification,
    PerformanceTestSpec,
    SafetyConstraints,
    SecurityTestSpec,
    adapt_payload,
    validate_performance_test,
    validate_security_test,
    validate_ui_test,
)
from main import app
from utils.document_parser import parse_document_or_text, try_parse_json_suite


def _sample_brain_envelope():
    return {
        "id": "20e229b1-0fbd-4bca-8c97-cc80a3a2aef1",
        "version_no": 1,
        "origin": "ai_generated",
        "is_current": True,
        "created_by": "Dev B",
        "test_suite": {
            "schema_version": 1,
            "qa": [
                {
                    "test_id": "QA-001",
                    "title": "Navigate to repository issues",
                    "category": "functional",
                    "test_level": "UI",
                    "screen_id": "main-repo",
                    "steps": [
                        {
                            "step_number": 1,
                            "action": "Click the Issues link",
                            "target": "issues-link",
                            "test_data": None,
                        }
                    ],
                    "assertions": [
                        {"assertion": "URL contains /issues", "verification_method": "URL"}
                    ],
                },
                {
                    "test_id": "QA-003",
                    "title": "Download source code as ZIP",
                    "category": "functional",
                    "test_level": "UI",
                    "screen_id": "main-repo",
                    "steps": [
                        {"step_number": 1, "action": "Click the Code button", "target": "code-btn", "test_data": None},
                        {"step_number": 2, "action": "Click the Download ZIP link", "target": "download-zip", "test_data": None},
                    ],
                    "assertions": [
                        {"assertion": "A ZIP file download is initiated by the browser", "verification_method": "manual"}
                    ],
                },
                {
                    "test_id": "QA-007",
                    "title": "Search issues filter",
                    "category": "ui",
                    "test_level": "UI",
                    "screen_id": "issues",
                    "steps": [
                        {"step_number": 1, "action": "Focus the search issues input", "target": "search-issues", "test_data": "is:issue is:open"}
                    ],
                    "assertions": [
                        {"assertion": "Search issues input is present", "verification_method": "element state"}
                    ],
                },
                {
                    "test_id": "QA-022",
                    "title": "Search PR input observation",
                    "category": "ui",
                    "test_level": "UI",
                    "screen_id": "pull-requests",
                    "steps": [
                        {"step_number": 1, "action": "Observe the search pull requests input", "target": "search-pulls", "test_data": None}
                    ],
                    "assertions": [
                        {"assertion": "search-pulls input exists", "verification_method": "element state"}
                    ],
                },
                {
                    "test_id": "QA-025",
                    "title": "Empty state with concrete expected_result recovery",
                    "category": "ui",
                    "test_level": "UI",
                    "screen_id": "pull-requests",
                    "steps": [
                        {"step_number": 1, "action": "Observe PR list area", "target": None, "test_data": None}
                    ],
                    "expected_result": "Shows 'No pull requests matched your search' message.",
                    "assertions": [
                        {"assertion": "Empty state text is visible", "verification_method": "UI text"}
                    ],
                },
                {
                    "test_id": "QA-032",
                    "title": "Search projects input with test_data",
                    "category": "ui",
                    "test_level": "UI",
                    "screen_id": "projects",
                    "steps": [
                        {"step_number": 1, "action": "Locate search projects input", "target": "search-projects", "test_data": "Sample Project Name"}
                    ],
                    "assertions": [
                        {"assertion": "search-projects input exists", "verification_method": "element state"}
                    ],
                },
                {
                    "test_id": "QA-999",
                    "title": "Truly ambiguous assertion with no expected_result",
                    "category": "ui",
                    "test_level": "UI",
                    "screen_id": "pull-requests",
                    "steps": [
                        {"step_number": 1, "action": "Observe PR list area", "target": None, "test_data": None}
                    ],
                    "assertions": [
                        {"assertion": "Empty state text is visible", "verification_method": "UI text"}
                    ],
                },
            ],
            "developer": [
                {
                    "test_id": "UT-001",
                    "title": "Restrict fork action for signed-out users",
                    "assertions": ["isActionPermitted('FORK', user) returns false"],
                }
            ],
        },
    }


def test_adapt_brain_envelope_separates_unit_tests_and_preserves_assertions():
    adapted = adapt_payload(_sample_brain_envelope(), base_url="http://127.0.0.1:8080/repo")
    assert adapted.source_format == "brain_test_case_version_v1"
    assert len(adapted.excluded_tests) == 1
    assert adapted.excluded_tests[0].test_id == "UT-001"
    assert adapted.excluded_tests[0].engine.value == "unit"

    by_id = {t.test_id: t for t in adapted.ui_tests}
    assert set(by_id.keys()) == {"QA-001", "QA-003", "QA-007", "QA-022", "QA-025", "QA-032", "QA-999"}
    # Wrapper UUID must NEVER appear as a test case
    assert "20e229b1-0fbd-4bca-8c97-cc80a3a2aef1" not in by_id

    qa1 = by_id["QA-001"]
    assert qa1.steps[0].action == "navigate"
    assert qa1.steps[1].action == "click"
    assert qa1.steps[1].locator is not None
    assert qa1.steps[1].locator.semantic_id == "issues-link"
    assert qa1.steps[1].locator.role == "link"
    assert qa1.steps[1].locator.name == "Issues"
    assert qa1.assertions[0].type == "url_contains"
    assert qa1.assertions[0].value == "/issues"
    assert validate_ui_test(qa1).executable is True

    # QA-007 preserves step-level test_data and maps focus+test_data -> fill
    qa7 = by_id["QA-007"]
    assert qa7.steps[1].action == "fill"
    assert qa7.steps[1].value == "is:issue is:open"
    assert validate_ui_test(qa7).executable is True

    # QA-022 ("Observe ... input") without test_data stays wait_for
    qa22 = by_id["QA-022"]
    assert qa22.steps[1].action == "wait_for"
    assert validate_ui_test(qa22).executable is True

    # QA-032 ("Locate ... input") WITH test_data becomes fill so test_data is preserved
    qa32 = by_id["QA-032"]
    assert qa32.steps[1].action == "fill"
    assert qa32.steps[1].value == "Sample Project Name"
    assert validate_ui_test(qa32).executable is True

    # QA-025 recovers concrete text from expected_result when assertions[] is generic
    qa25 = by_id["QA-025"]
    assert qa25.assertions[0].type == "text_contains"
    assert qa25.assertions[0].value == "No pull requests matched your search"
    assert validate_ui_test(qa25).executable is True

    # QA-003 manual verification is rejected safely
    v3 = validate_ui_test(by_id["QA-003"])
    assert v3.executable is False
    assert v3.feedback.failure_classification == FailureClassification.UNSUPPORTED_TEST

    # QA-999 truly ambiguous assertion (no expected_result) is rejected safely
    v999 = validate_ui_test(by_id["QA-999"])
    assert v999.executable is False
    assert v999.feedback.failure_classification == FailureClassification.TEST_CASE_ERROR


def test_document_parser_parses_brain_json_without_wrapper_or_crawling():
    raw_json = json.dumps(_sample_brain_envelope())
    suite = try_parse_json_suite(raw_json, default_url="http://127.0.0.1:9000")
    assert suite is not None
    assert len(suite.ui_tests) == 7
    assert len(suite.excluded_tests) == 1

    res = parse_document_or_text(raw_json, filename="suite.json", target_url="http://127.0.0.1:9000", auto_crawl=False)
    assert res["status"] == "success"
    assert res["format"] == "brain_test_case_version_v1"
    assert res["count"] == 7
    assert len(res["excluded_tests"]) == 1
    assert all(tc["test_id"] != "20e229b1-0fbd-4bca-8c97-cc80a3a2aef1" for tc in res["test_cases"])


def test_validate_endpoint_dry_run():
    client = TestClient(app)
    resp = client.post("/validate-tests", json={
        "base_url": "http://127.0.0.1:8080",
        "payload": _sample_brain_envelope(),
    })
    assert resp.status_code == 200
    body = resp.json()
    assert body["summary"]["ui_total"] == 7
    assert body["summary"]["ui_executable"] == 5
    assert body["summary"]["ui_rejected"] == 2
    assert body["summary"]["excluded_total"] == 1


def test_k6_and_security_safety_blocks_unauthorized_external_hosts():
    perf = PerformanceTestSpec(target_url="https://example.com", vus=5, duration="5s")
    v_perf = validate_performance_test(perf)
    assert v_perf.executable is False
    assert v_perf.feedback.failure_classification == FailureClassification.SAFETY_BLOCKED

    sec = SecurityTestSpec(target_url="https://example.com")
    v_sec = validate_security_test(sec)
    assert v_sec.executable is False
    assert v_sec.feedback.failure_classification == FailureClassification.SAFETY_BLOCKED

    local_perf = PerformanceTestSpec(target_url="http://127.0.0.1:8000", vus=5, duration="5s")
    assert validate_performance_test(local_perf).executable is True

    allowed_sec = SecurityTestSpec(
        target_url="https://staging.internal",
        safety=SafetyConstraints(allowed_hosts=["staging.internal"]),
    )
    assert validate_security_test(allowed_sec).executable is True


def test_parse_document_to_execute_roundtrip_preserves_locators_and_manual_only():
    envelope = {
        "id": "roundtrip-1",
        "version_no": 1,
        "test_suite": {
            "schema_version": 1,
            "qa": [
                {
                    "id": "QA-002",
                    "screen_id": "main-repo",
                    "title": "Navigate to Issues",
                    "category": "functional",
                    "test_level": "UI",
                    "steps": [{"action": "Click Issues tab", "target": "issues-tab", "input": None}],
                    "assertions": [{"assertion": "URL contains /issues", "verification_method": "URL"}],
                    "expected_result": "Issues tab opens",
                    "verification_method": "automated_ui",
                },
                {
                    "id": "QA-003",
                    "screen_id": "main-repo",
                    "title": "Download source code as ZIP",
                    "category": "edge",
                    "test_level": "UI",
                    "steps": [{"action": "Click Download ZIP", "target": "download-zip", "input": None}],
                    "assertions": [
                        {
                            "assertion": "A ZIP file download is initiated by the browser",
                            "verification_method": "manual",
                        }
                    ],
                    "expected_result": "ZIP downloads",
                },
                {
                    "id": "QA-007",
                    "screen_id": "issues",
                    "title": "Search issues box visible",
                    "category": "functional",
                    "test_level": "UI",
                    "steps": [{"action": "Click the search issues field", "target": "search-issues", "input": None}],
                    "assertions": ["Search issues input is present"],
                    "expected_result": "Search issues input is visible",
                    "verification_method": "automated_ui",
                },
            ],
            "developer": [],
        },
    }

    parsed = parse_document_or_text(json.dumps(envelope), auto_crawl=False)
    assert parsed["count"] == 3

    re_adapted = adapt_payload({"tests": parsed["test_cases"]}, base_url="http://127.0.0.1:9000")
    by_id = {t.test_id: t for t in re_adapted.ui_tests}

    assert set(by_id.keys()) == {"QA-002", "QA-003", "QA-007"}

    qa_003 = by_id["QA-003"]
    assert qa_003.manual_only is True
    v_003 = validate_ui_test(qa_003)
    assert v_003.executable is False
    assert v_003.feedback.failure_classification == FailureClassification.UNSUPPORTED_TEST

    qa_007 = by_id["QA-007"]
    assert qa_007.steps[0].action == "navigate"
    assert qa_007.steps[0].value == "http://127.0.0.1:9000/issues"
    # Navigate step was added cleanly once (not duplicated with empty pre-clicks)
    assert [s.action for s in qa_007.steps].count("navigate") == 1

    assert len(qa_007.assertions) == 1
    assert qa_007.assertions[0].target is not None
    assert not (qa_007.assertions[0].target.primary or "").startswith("{")
    assert qa_007.assertions[0].target.test_id == "search-issues"


def test_legacy_expected_with_dict_target_does_not_stringify():
    legacy = {
        "id": "TC-LEGACY-DICT",
        "name": "Dict target assertion",
        "steps": [{"action": "click", "target": "submit-btn"}],
        "expected": [
            {
                "type": "element_visible",
                "selector": None,
                "target": {"primary": None, "role": "button", "name": "Submit"},
            }
        ],
    }
    adapted = adapt_payload(legacy, base_url="http://127.0.0.1:9000")
    assert len(adapted.ui_tests) == 1
    target = adapted.ui_tests[0].assertions[0].target
    assert target is not None
    assert target.primary is None
    assert target.role == "button"
    assert target.name == "Submit"
