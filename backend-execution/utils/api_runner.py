"""REST API Execution Engine with TLS verification, SSRF guards, and secret redaction."""

import time
from typing import Any, Dict, List, Optional
from urllib.parse import urljoin

import httpx

from contracts.schemas import FailureClassification
from core.logging_config import get_logger, redact_sensitive_text
from core.security import SSRFBlockedError, assert_url_safe_to_connect
from core.settings import get_settings

logger = get_logger("api_runner")


def _extract_dotted_key(data: Any, dotted_key: str) -> tuple[bool, Any]:
    cur = data
    for part in dotted_key.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return False, None
    return True, cur


def execute_api_test(
    test_case: Dict[str, Any],
    *,
    verify_tls: Optional[bool] = None,
    allowed_hosts: Optional[List[str]] = None,
    authorized: bool = False,
    allow_external: bool = False,
) -> Dict[str, Any]:
    """Execute an API test case cleanly with SSRF checks, redirect validation, and TLS enabled by default."""
    settings = get_settings()
    tls_verify = settings.default_verify_tls if verify_tls is None else bool(verify_tls)

    test_id = str(test_case.get("test_id") or "API_TEST_01")
    name = str(test_case.get("name") or "REST API Endpoint Test")
    method = str(test_case.get("method") or "GET").upper().strip()
    url = str(test_case.get("url") or "").strip()

    if not url.startswith(("http://", "https://")):
        url = f"http://{url}" if ("localhost" in url or "127.0.0.1" in url) else f"https://{url}"

    headers = dict(test_case.get("headers") or {}) if isinstance(test_case.get("headers"), dict) else {}
    if not any(k.lower() == "user-agent" for k in headers):
        headers["User-Agent"] = "Perigee-AI-QA/2.0 (Automated API Verification)"
    params = test_case.get("params") or {}
    body = test_case.get("body")
    expected_status = int(test_case.get("expected_status", 200))
    timeout_s = float(test_case.get("timeout_seconds") or 15.0)
    assertions = test_case.get("assertions") or []

    assertion_results: List[Dict[str, Any]] = []
    status = "passed"
    failure_class = FailureClassification.NONE
    error_msg = ""
    response_body_text = ""
    status_code = 0
    latency_ms = 0.0

    safety_kwargs: Dict[str, Any] = {
        "allowed_hosts": allowed_hosts,
        "authorized": authorized,
        "allow_external": allow_external,
        "require_explicit_scope": False,
    }

    try:
        assert_url_safe_to_connect(url, **safety_kwargs)
    except SSRFBlockedError as ssrf_err:
        return {
            "test_id": test_id,
            "name": name,
            "method": method,
            "url": url,
            "status": "rejected",
            "failure_classification": FailureClassification.SAFETY_BLOCKED.value,
            "status_code": 0,
            "response_time_ms": 0.0,
            "response_body_snippet": "",
            "assertions": [
                {"check": "Target URL SSRF Safety Guard", "passed": False, "detail": str(ssrf_err)}
            ],
            "error": str(ssrf_err),
        }

    start_time = time.time()
    try:
        current_url = url
        current_method = method
        resp: Optional[httpx.Response] = None
        with httpx.Client(verify=tls_verify, timeout=timeout_s, follow_redirects=False) as client:
            for _ in range(6):
                assert_url_safe_to_connect(current_url, **safety_kwargs)
                req_kwargs: Dict[str, Any] = {
                    "method": current_method,
                    "url": current_url,
                    "headers": headers,
                    "params": params if (isinstance(params, dict) and current_url == url) else None,
                }
                if body is not None and current_method in ("POST", "PUT", "PATCH", "DELETE"):
                    if isinstance(body, (dict, list)):
                        req_kwargs["json"] = body
                    elif isinstance(body, str):
                        req_kwargs["content"] = body

                resp = client.request(**req_kwargs)
                if resp.is_redirect and resp.headers.get("location"):
                    current_url = urljoin(current_url, resp.headers["location"])
                    if resp.status_code in (301, 302, 303):
                        current_method = "GET"
                    continue
                break

        if resp is None:
            raise RuntimeError("No HTTP response received.")

        latency_ms = round((time.time() - start_time) * 1000, 2)
        status_code = resp.status_code
        response_body_text = redact_sensitive_text(resp.text[:2000])

        # 1. Base Status Code Assertion
        if status_code != expected_status:
            assertion_results.append({
                "check": f"Status code {status_code} == expected {expected_status}",
                "passed": False,
                "detail": f"Received HTTP {status_code} instead of expected HTTP {expected_status}",
            })
            status = "failed"
            failure_class = FailureClassification.ASSERTION_FAILURE
        else:
            assertion_results.append({
                "check": f"Status code == {expected_status}",
                "passed": True,
                "detail": f"HTTP {status_code} matched expected status",
            })

        # 2. Response Latency Assertion
        max_latency = test_case.get("max_latency_ms")
        if max_latency:
            if latency_ms <= float(max_latency):
                assertion_results.append({
                    "check": f"Response latency ({latency_ms}ms) <= {max_latency}ms",
                    "passed": True,
                    "detail": f"Response time {latency_ms}ms within limit",
                })
            else:
                assertion_results.append({
                    "check": f"Response latency ({latency_ms}ms) <= {max_latency}ms",
                    "passed": False,
                    "detail": f"Response time {latency_ms}ms exceeded limit {max_latency}ms",
                })
                status = "failed"
                failure_class = FailureClassification.PERFORMANCE_THRESHOLD_FAILURE

        # 3. Custom Assertions
        if isinstance(assertions, list):
            for ast in assertions:
                if not isinstance(ast, dict):
                    continue
                ast_type = str(ast.get("type") or "").lower()
                target_key = str(ast.get("key") or "")
                expected_val = ast.get("value")

                if ast_type == "status_code":
                    # Emitted by `orchestration.pipeline` on every synthesised
                    # API test. It was never implemented here and so fell
                    # through unevaluated, which the base status-code check
                    # above happened to cover — but only while the two agree.
                    # A case declaring `expected_status: 200` and an assertion
                    # of 404 would have been reported as passed, because
                    # nothing compared them. Checked on its own terms instead.
                    try:
                        wanted = int(expected_val)
                    except (TypeError, ValueError):
                        assertion_results.append({
                            "check": f"Status code == {expected_val!r}",
                            "passed": False,
                            "detail": f"Assertion value {expected_val!r} is not a status code",
                        })
                        status = "failed"
                        if failure_class is FailureClassification.NONE:
                            failure_class = FailureClassification.TEST_CASE_ERROR
                    else:
                        matched = status_code == wanted
                        assertion_results.append({
                            "check": f"Status code == {wanted}",
                            "passed": matched,
                            "detail": f"Received HTTP {status_code}",
                        })
                        if not matched:
                            status = "failed"
                            failure_class = FailureClassification.ASSERTION_FAILURE

                elif ast_type == "json_key_exists":
                    try:
                        json_data = resp.json()
                        exists, _ = _extract_dotted_key(json_data, target_key)
                        assertion_results.append({
                            "check": f"JSON key '{target_key}' exists",
                            "passed": exists,
                            "detail": f"Key '{target_key}' {'found' if exists else 'missing'} in response JSON",
                        })
                        if not exists:
                            status = "failed"
                            failure_class = FailureClassification.ASSERTION_FAILURE
                    except Exception:
                        assertion_results.append({
                            "check": f"JSON key '{target_key}' exists",
                            "passed": False,
                            "detail": "Response is not valid JSON",
                        })
                        status = "failed"
                        failure_class = FailureClassification.ASSERTION_FAILURE

                elif ast_type == "json_value_equals":
                    try:
                        json_data = resp.json()
                        exists, actual = _extract_dotted_key(json_data, target_key)
                        ok = exists and actual == expected_val
                        assertion_results.append({
                            "check": f"JSON '{target_key}' == {expected_val!r}",
                            "passed": ok,
                            "detail": f"Actual: {actual!r}" if exists else f"Key '{target_key}' missing",
                        })
                        if not ok:
                            status = "failed"
                            failure_class = FailureClassification.ASSERTION_FAILURE
                    except Exception:
                        assertion_results.append({
                            "check": f"JSON '{target_key}' == {expected_val!r}",
                            "passed": False,
                            "detail": "Response is not valid JSON",
                        })
                        status = "failed"
                        failure_class = FailureClassification.ASSERTION_FAILURE

                elif ast_type == "body_contains":
                    contains = str(expected_val).lower() in resp.text.lower()
                    assertion_results.append({
                        "check": f"Body contains '{expected_val}'",
                        "passed": contains,
                        "detail": f"Text '{expected_val}' {'found' if contains else 'missing'} in response",
                    })
                    if not contains:
                        status = "failed"
                        failure_class = FailureClassification.ASSERTION_FAILURE

                elif ast_type == "header_exists":
                    h_exists = target_key.lower() in [k.lower() for k in resp.headers.keys()]
                    assertion_results.append({
                        "check": f"Header '{target_key}' exists",
                        "passed": h_exists,
                        "detail": f"Header '{target_key}' {'present' if h_exists else 'missing'}",
                    })
                    if not h_exists:
                        status = "failed"
                        failure_class = FailureClassification.ASSERTION_FAILURE

                else:
                    # An assertion this runner does not implement is REPORTED,
                    # never skipped. Skipping it let a case be recorded as
                    # passed having checked less than it claimed: a test asking
                    # for `json_path` (a type this runner has never supported)
                    # came back `passed` with only the status-code check in its
                    # assertion list, and nothing said the rest was dropped.
                    #
                    # The same rule the Playwright runner states in its own
                    # safety contract - "silently passing a step the runner does
                    # not implement is the worst possible answer" - and the
                    # same classification it uses: the *case* is wrong for this
                    # runner, which is not a finding about the application.
                    assertion_results.append({
                        "check": f"Assertion type {ast_type or '(missing)'!r}",
                        "passed": False,
                        "detail": (
                            f"Unsupported assertion type {ast_type or '(missing)'!r}; this "
                            "runner implements status_code, json_key_exists, "
                            "json_value_equals, body_contains and header_exists. "
                            "Nothing was checked for it."
                        ),
                    })
                    status = "failed"
                    if failure_class is FailureClassification.NONE:
                        # Only when nothing more specific has been recorded. An
                        # assertion that already failed on its merits is a
                        # finding about the application, and overwriting it with
                        # "the case is unsupported" would hide the finding.
                        failure_class = FailureClassification.UNSUPPORTED_TEST

    except SSRFBlockedError as ssrf_exc:
        status = "rejected"
        failure_class = FailureClassification.SAFETY_BLOCKED
        error_msg = str(ssrf_exc)
        assertion_results.append({"check": "Redirect SSRF Guard", "passed": False, "detail": error_msg})
    except (httpx.ConnectError, httpx.TimeoutException) as net_exc:
        status = "failed"
        failure_class = FailureClassification.INFRASTRUCTURE_ERROR
        error_msg = redact_sensitive_text(str(net_exc))
        assertion_results.append({"check": "API Connectivity", "passed": False, "detail": error_msg})
    except Exception as exc:
        status = "failed"
        failure_class = FailureClassification.APPLICATION_FAILURE
        error_msg = redact_sensitive_text(str(exc))
        assertion_results.append({"check": "API HTTP Request Execution", "passed": False, "detail": error_msg})

    return {
        "test_id": test_id,
        "name": name,
        "method": method,
        "url": url,
        "status": status,
        "failure_classification": failure_class.value,
        "status_code": status_code,
        "response_time_ms": latency_ms,
        "response_body_snippet": response_body_text,
        "assertions": assertion_results,
        "error": error_msg,
    }


def execute_api_test_suite(
    api_tests: List[Dict[str, Any]],
    *,
    verify_tls: Optional[bool] = None,
    allowed_hosts: Optional[List[str]] = None,
    authorized: bool = False,
    allow_external: bool = False,
) -> Dict[str, Any]:
    """Execute a list of API test cases and return aggregated metrics."""
    results = []
    passed_count = 0
    failed_count = 0

    for test in api_tests:
        res = execute_api_test(
            test,
            verify_tls=verify_tls,
            allowed_hosts=allowed_hosts,
            authorized=authorized,
            allow_external=allow_external,
        )
        results.append(res)
        if res["status"] == "passed":
            passed_count += 1
        else:
            failed_count += 1

    return {
        "status": "completed",
        "total_run": len(api_tests),
        "passed": passed_count,
        "failed": failed_count,
        "results": results,
    }
