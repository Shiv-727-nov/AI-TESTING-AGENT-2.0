"""k6 Performance & Load Testing Runner.

Runs real k6 CLI subprocesses with static validation (`k6 inspect`), SSRF/scope
enforcement, percentile extraction (avg, p50, p90, p95, max, rps, error_rate),
persistent EvidenceStore output, and strict failure classification (never
silently falling back to Python simulation if `k6` CLI crashed/errored).
"""

import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from contracts.schemas import FailureClassification, PerformanceTestSpec, SafetyConstraints
from contracts.validator import parse_duration_seconds, validate_performance_test
from core.logging_config import get_logger
from core.security import SSRFBlockedError, assert_url_safe_to_connect, safe_path_segment
from storage.evidence_store import EvidenceStore, get_evidence_store

logger = get_logger("k6_runner")


def find_k6_binary() -> Optional[str]:
    k6_bin = shutil.which("k6") or shutil.which("k6.exe")
    if not k6_bin:
        potential_bin = os.path.join(os.path.dirname(sys.executable), "k6.exe")
        if os.path.exists(potential_bin):
            k6_bin = potential_bin
    return k6_bin


def validate_k6_script(script_path: str) -> Tuple[bool, str]:
    """Validate that a k6 script exists, has basic structure, and passes `k6 inspect` if installed."""
    if not os.path.exists(script_path):
        return False, f"k6 script not found at {script_path}"
    with open(script_path, "r", encoding="utf-8") as f:
        src = f.read()
    if "export default function" not in src:
        return False, "k6 script missing 'export default function'"
    k6_bin = find_k6_binary()
    if k6_bin:
        try:
            proc = subprocess.run(
                [k6_bin, "inspect", script_path],
                capture_output=True,
                text=True,
                timeout=15,
            )
            if proc.returncode != 0:
                return False, f"k6 inspect failed: {proc.stderr.strip() or proc.stdout.strip()}"
        except Exception as exc:
            return False, f"k6 inspect error: {exc}"
    return True, "valid"


def _evaluate_thresholds(
    *,
    avg_ms: float,
    p95_ms: float,
    error_rate: float,
    rps: float,
    total_requests: int,
    connection_errors: int,
    thresholds: Dict[str, float],
) -> Tuple[str, FailureClassification, List[Dict[str, Any]]]:
    checks: List[Dict[str, Any]] = []
    if total_requests == 0 or (connection_errors > 0 and connection_errors == total_requests):
        checks.append({
            "metric": "connectivity",
            "passed": False,
            "detail": f"All {total_requests} requests failed due to connection/network errors.",
        })
        return "failed", FailureClassification.INFRASTRUCTURE_ERROR, checks

    max_err = thresholds.get("max_error_rate", 0.05)
    err_ok = error_rate <= max_err
    checks.append({
        "metric": "error_rate",
        "actual": error_rate,
        "threshold": f"<= {max_err}",
        "passed": err_ok,
    })

    all_ok = err_ok
    if "max_avg_ms" in thresholds:
        ok = avg_ms <= thresholds["max_avg_ms"]
        checks.append({"metric": "avg_response_time_ms", "actual": avg_ms, "threshold": f"<= {thresholds['max_avg_ms']}", "passed": ok})
        all_ok = all_ok and ok

    if "max_p95_ms" in thresholds:
        ok = p95_ms <= thresholds["max_p95_ms"]
        checks.append({"metric": "p95_response_time_ms", "actual": p95_ms, "threshold": f"<= {thresholds['max_p95_ms']}", "passed": ok})
        all_ok = all_ok and ok

    if "min_rps" in thresholds:
        ok = rps >= thresholds["min_rps"]
        checks.append({"metric": "requests_per_sec", "actual": rps, "threshold": f">= {thresholds['min_rps']}", "passed": ok})
        all_ok = all_ok and ok

    if all_ok:
        return "passed", FailureClassification.NONE, checks
    return "failed", FailureClassification.PERFORMANCE_THRESHOLD_FAILURE, checks


def run_native_load_test(
    target_url: str,
    vus: int = 5,
    duration_seconds: float = 5.0,
    method: str = "GET",
    headers: Optional[Dict[str, str]] = None,
    body: Optional[Any] = None,
    thresholds: Optional[Dict[str, float]] = None,
    verify_tls: bool = True,
) -> Dict[str, Any]:
    """Thread-safe native HTTP load fallback ONLY when k6 CLI binary is absent."""
    import httpx

    url = target_url.strip()
    if not url.startswith(("http://", "https://")):
        url = f"http://{url}" if ("localhost" in url or "127.0.0.1" in url) else f"https://{url}"

    latencies_ms: List[float] = []
    http_errors = 0
    connection_errors = 0
    total_requests = 0
    lock = threading.Lock()

    start_time = time.time()
    end_time = start_time + max(0.5, min(duration_seconds, 300.0))

    def worker_loop() -> None:
        nonlocal http_errors, connection_errors, total_requests
        with httpx.Client(verify=verify_tls, timeout=10.0, follow_redirects=False) as client:
            while time.time() < end_time:
                req_start = time.time()
                req_kwargs: Dict[str, Any] = {
                    "method": method.upper(),
                    "url": url,
                    "headers": headers or {},
                }
                if body is not None and method.upper() in ("POST", "PUT", "PATCH", "DELETE"):
                    if isinstance(body, (dict, list)):
                        req_kwargs["json"] = body
                    else:
                        req_kwargs["content"] = str(body)

                is_http_err = False
                is_conn_err = False
                dur_ms = 0.0
                try:
                    resp = client.request(**req_kwargs)
                    dur_ms = (time.time() - req_start) * 1000.0
                    if resp.status_code >= 400:
                        is_http_err = True
                except Exception:
                    is_conn_err = True

                with lock:
                    total_requests += 1
                    if is_conn_err:
                        connection_errors += 1
                    else:
                        latencies_ms.append(dur_ms)
                        if is_http_err:
                            http_errors += 1
                time.sleep(0.05)

    workers = min(max(1, vus), 20)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(worker_loop) for _ in range(workers)]
        concurrent.futures.wait(futures)

    actual_duration = max(0.05, time.time() - start_time)
    if latencies_ms:
        latencies_ms.sort()
        n = len(latencies_ms)
        avg_resp = round(sum(latencies_ms) / n, 2)
        p50_resp = round(latencies_ms[min(int(n * 0.50), n - 1)], 2)
        p90_resp = round(latencies_ms[min(int(n * 0.90), n - 1)], 2)
        p95_resp = round(latencies_ms[min(int(n * 0.95), n - 1)], 2)
        max_resp = round(latencies_ms[-1], 2)
    else:
        avg_resp = p50_resp = p90_resp = p95_resp = max_resp = 0.0

    total_errors = http_errors + connection_errors
    err_rate = round(total_errors / float(total_requests), 4) if total_requests > 0 else 1.0
    req_rate = round(total_requests / float(actual_duration), 2)

    status, classification, checks = _evaluate_thresholds(
        avg_ms=avg_resp,
        p95_ms=p95_resp,
        error_rate=err_rate,
        rps=req_rate,
        total_requests=total_requests,
        connection_errors=connection_errors,
        thresholds=thresholds or {"max_error_rate": 0.05},
    )

    return {
        "target_url": url,
        "status": status,
        "engine_mode": "native_http_fallback",
        "failure_classification": classification.value,
        "total_requests": total_requests,
        "http_errors": http_errors,
        "connection_errors": connection_errors,
        "avg_response_time": avg_resp,
        "p50_response_time": p50_resp,
        "p90_response_time": p90_resp,
        "p95_response_time": p95_resp,
        "max_response_time": max_resp,
        "error_rate": err_rate,
        "requests_per_sec": req_rate,
        "threshold_checks": checks,
    }


def _k6_thresholds_env(thresholds: Dict[str, float]) -> Dict[str, List[str]]:
    k6_t: Dict[str, List[str]] = {}
    if "max_p95_ms" in thresholds:
        k6_t["http_req_duration"] = [f"p(95)<{thresholds['max_p95_ms']}"]
    elif "max_avg_ms" in thresholds:
        k6_t["http_req_duration"] = [f"avg<{thresholds['max_avg_ms']}"]
    if "max_error_rate" in thresholds:
        k6_t["http_req_failed"] = [f"rate<={thresholds['max_error_rate']}"]
    return k6_t


def run_load_test_spec(
    spec: PerformanceTestSpec,
    *,
    extra_urls: Optional[List[str]] = None,
    run_id: Optional[str] = None,
    evidence_store: Optional[EvidenceStore] = None,
) -> Dict[str, Any]:
    """Validate and execute a PerformanceTestSpec via real k6 CLI (never masking k6 CLI crashes)."""
    validation = validate_performance_test(spec)
    if not validation.executable:
        return {
            "test_id": spec.test_id,
            "target_url": spec.target_url,
            "status": "rejected",
            "engine_mode": "blocked",
            "failure_classification": validation.feedback.failure_classification.value,
            "error": validation.feedback.reason,
            "avg_response_time": None,
            "p50_response_time": None,
            "p90_response_time": None,
            "p95_response_time": None,
            "max_response_time": None,
            "error_rate": None,
            "requests_per_sec": None,
            "feedback": validation.feedback.model_dump(mode="json"),
        }

    # Pre-connect DNS/SSRF validation across primary target + discovered extra URLs
    candidate_urls = [spec.target_url]
    base_host = (urlparse(spec.target_url if "://" in spec.target_url else f"https://{spec.target_url}").hostname or "").lower()
    for u in (extra_urls or []):
        if u and u not in candidate_urls:
            candidate_urls.append(u)

    safe_urls: List[str] = []
    for u in candidate_urls:
        try:
            assert_url_safe_to_connect(
                u,
                allowed_hosts=list(dict.fromkeys([*(spec.safety.allowed_hosts or []), base_host])),
                authorized=spec.safety.authorized,
                allow_external=spec.safety.allow_external,
                require_explicit_scope=True,
            )
            safe_urls.append(u)
        except SSRFBlockedError as ssrf_exc:
            if u == spec.target_url:
                return {
                    "test_id": spec.test_id,
                    "target_url": spec.target_url,
                    "status": "rejected",
                    "engine_mode": "blocked",
                    "failure_classification": FailureClassification.SAFETY_BLOCKED.value,
                    "error": str(ssrf_exc),
                    "avg_response_time": None,
                    "p95_response_time": None,
                    "error_rate": None,
                    "requests_per_sec": None,
                }

    k6_script = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "k6", "load_test.js"))
    k6_bin = find_k6_binary()

    if k6_bin and os.path.exists(k6_script):
        script_ok, script_err = validate_k6_script(k6_script)
        if not script_ok:
            return {
                "test_id": spec.test_id,
                "target_url": spec.target_url,
                "status": "failed",
                "engine_mode": "k6_cli",
                "failure_classification": FailureClassification.TEST_CASE_ERROR.value,
                "error": script_err,
            }

        env = os.environ.copy()
        env["TARGET_URL"] = spec.target_url
        if len(safe_urls) > 1:
            env["TARGET_URLS_JSON"] = json.dumps(safe_urls)
        env["VUS"] = str(spec.vus)
        env["DURATION"] = spec.duration
        env["METHOD"] = spec.method.upper()
        env["INSECURE_SKIP_TLS_VERIFY"] = "false" if spec.verify_tls else "true"
        if spec.headers:
            env["HEADERS_JSON"] = json.dumps(spec.headers)
        if spec.body is not None:
            env["BODY"] = json.dumps(spec.body) if isinstance(spec.body, (dict, list)) else str(spec.body)
        if spec.stages:
            env["STAGES_JSON"] = json.dumps([s.model_dump() for s in spec.stages])
        k6_t = _k6_thresholds_env(spec.thresholds)
        if k6_t:
            env["THRESHOLDS_JSON"] = json.dumps(k6_t)

        with tempfile.TemporaryDirectory(prefix="perigee_k6_") as tmp_dir:
            summary_file = os.path.join(tmp_dir, "k6_summary.json")
            command = [k6_bin, "run", "--summary-export", summary_file, k6_script]
            try:
                proc = subprocess.run(
                    command,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=min(spec.safety.max_duration_seconds + 30, 330),
                )
            except Exception as exc:
                return {
                    "test_id": spec.test_id,
                    "target_url": spec.target_url,
                    "status": "failed",
                    "engine_mode": "k6_cli",
                    "failure_classification": FailureClassification.INFRASTRUCTURE_ERROR.value,
                    "error": f"k6 CLI execution error: {exc}",
                }

            if not os.path.exists(summary_file):
                err_tail = (proc.stderr or proc.stdout or "").strip()[-400:]
                return {
                    "test_id": spec.test_id,
                    "target_url": spec.target_url,
                    "status": "failed",
                    "engine_mode": "k6_cli",
                    "failure_classification": FailureClassification.INFRASTRUCTURE_ERROR.value,
                    "error": f"k6 CLI exited with code {proc.returncode} without writing summary: {err_tail}",
                }

            with open(summary_file, "r", encoding="utf-8") as f:
                summary = json.load(f)

            evidence_url = None
            if run_id:
                store = evidence_store or get_evidence_store()
                art = store.save_json(run_id, f"k6/{safe_path_segment(spec.test_id)}_summary.json", summary, kind="k6_summary", test_id=spec.test_id)
                evidence_url = art.public_url

            metrics = summary.get("metrics", {})
            http_req_duration = metrics.get("http_req_duration", {})
            http_reqs = metrics.get("http_reqs", {})
            http_req_failed = metrics.get("http_req_failed", {})

            avg_response_time = round(float(http_req_duration.get("avg", 0.0)), 2)
            p50_response_time = round(float(http_req_duration.get("med", 0.0)), 2)
            p90_response_time = round(float(http_req_duration.get("p(90)", 0.0)), 2)
            p95_response_time = round(float(http_req_duration.get("p(95)", 0.0)), 2)
            max_response_time = round(float(http_req_duration.get("max", 0.0)), 2)
            error_rate = round(float(http_req_failed.get("value", 0.0)), 4)
            requests_per_sec = round(float(http_reqs.get("rate", 0.0)), 2)
            total_reqs = int(http_reqs.get("count", 0))

            status, classification, checks = _evaluate_thresholds(
                avg_ms=avg_response_time,
                p95_ms=p95_response_time,
                error_rate=error_rate,
                rps=requests_per_sec,
                total_requests=total_reqs,
                connection_errors=total_reqs if (total_reqs > 0 and avg_response_time == 0 and error_rate >= 1.0) else 0,
                thresholds=spec.thresholds,
            )
            if proc.returncode == 99 and status == "passed":
                status = "failed"
                classification = FailureClassification.PERFORMANCE_THRESHOLD_FAILURE

            return {
                "test_id": spec.test_id,
                "target_url": spec.target_url,
                "targets_tested": safe_urls,
                "status": status,
                "engine_mode": "k6_cli",
                "failure_classification": classification.value,
                "total_requests": total_reqs,
                "avg_response_time": avg_response_time,
                "p50_response_time": p50_response_time,
                "p90_response_time": p90_response_time,
                "p95_response_time": p95_response_time,
                "max_response_time": max_response_time,
                "error_rate": error_rate,
                "requests_per_sec": requests_per_sec,
                "threshold_checks": checks,
                "evidence_url": evidence_url,
            }

    # Explicit fallback ONLY when k6 CLI binary is genuinely missing from PATH / venv
    dur_sec = parse_duration_seconds(spec.duration) or 5.0
    if spec.stages:
        stage_total = sum(parse_duration_seconds(s.duration) or 0.0 for s in spec.stages)
        if stage_total > 0:
            dur_sec = stage_total
    res = run_native_load_test(
        spec.target_url,
        vus=spec.vus,
        duration_seconds=dur_sec,
        method=spec.method,
        headers=spec.headers,
        body=spec.body,
        thresholds=spec.thresholds,
        verify_tls=spec.verify_tls,
    )
    res["test_id"] = spec.test_id
    return res


def run_load_test(
    target_url: str,
    vus: int = 10,
    duration: str = "30s",
    thresholds: Optional[Dict[str, float]] = None,
    safety: Optional[SafetyConstraints] = None,
    verify_tls: bool = True,
) -> dict:
    """Backward-compatible entry point wrapping PerformanceTestSpec."""
    spec = PerformanceTestSpec(
        target_url=target_url,
        vus=vus,
        duration=duration,
        thresholds=thresholds or {"max_error_rate": 0.05},
        safety=safety or SafetyConstraints(),
        verify_tls=verify_tls,
    )
    return run_load_test_spec(spec)
