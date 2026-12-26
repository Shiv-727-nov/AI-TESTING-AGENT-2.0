"""Pure helpers for Phase 2 -> Phase 1 Execution Feedback Loop and Run Comparison.

No database, network, or LLM dependencies: all functions take plain dicts
from `repository.get_run_summary()`, `report.json`, and `requested_payload_json`
so they can be unit-tested deterministically.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib.parse import urlparse

SELECTION_MODES = ("failed", "passed", "all")

_NON_TERMINAL_ENGINE_STATUSES = frozenset(
    {
        "",
        "queued",
        "running",
        "pending",
        "in_progress",
        "not_started",
        "not_run",
        "discovering",
        "reporting",
        "awaiting_human",
        "unknown",
    }
)

_SENSITIVE_KEY_RE = re.compile(
    r"(password|passwd|secret|token|cookie|authorization|api_key|apikey|storage_state|otp|totp)",
    re.IGNORECASE,
)
_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-+/=]+", re.IGNORECASE)


def normalize_selection_mode(selection: Optional[str]) -> str:
    """Validate and normalize the feedback selection mode (`failed` | `passed` | `all`)."""
    cleaned = str(selection or "failed").strip().lower()
    if cleaned not in SELECTION_MODES:
        raise ValueError(
            f"Invalid feedback selection {selection!r}. Expected one of: {', '.join(SELECTION_MODES)}."
        )
    return cleaned


def redact_sensitive(value: Any) -> Any:
    """Recursively drop secret/credential values before persisting or sharing feedback."""
    if isinstance(value, dict):
        out: Dict[str, Any] = {}
        for k, v in value.items():
            key_str = str(k)
            if _SENSITIVE_KEY_RE.search(key_str):
                continue
            out[key_str] = redact_sensitive(v)
        return out
    if isinstance(value, list):
        return [redact_sensitive(item) for item in value]
    if isinstance(value, str):
        return _BEARER_RE.sub(r"\1[REDACTED]", value)
    return value


def normalize_evidence_path(raw_url: Any) -> str:
    """Normalize evidence URLs to safe `/evidence/...` relative paths when applicable."""
    text = str(raw_url or "").strip()
    if not text:
        return ""
    if text.startswith(("http://", "https://")):
        try:
            parsed = urlparse(text)
            if parsed.path.startswith("/evidence/"):
                return f"{parsed.path}{'?' + parsed.query if parsed.query else ''}"
        except Exception:
            return text
        return text
    clean = text if text.startswith("/") else f"/{text}"
    return clean if clean.startswith("/evidence/") else f"/evidence{clean}"


def extract_lineage(requested_payload: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Return only safe iteration lineage fields from a run's requested payload."""
    payload = requested_payload if isinstance(requested_payload, dict) else {}
    iteration_raw = payload.get("iteration_no")
    suite_ver_raw = payload.get("suite_version_no")
    return {
        "parent_run_id": _clean_str(payload.get("parent_run_id")),
        "baseline_run_id": _clean_str(payload.get("baseline_run_id")),
        "iteration_no": int(iteration_raw) if isinstance(iteration_raw, int) and not isinstance(iteration_raw, bool) else None,
        "suite_version_no": int(suite_ver_raw) if isinstance(suite_ver_raw, int) and not isinstance(suite_ver_raw, bool) else None,
        "selection_mode": _clean_str(payload.get("selection_mode")),
    }


def _clean_str(val: Any) -> Optional[str]:
    if val is None:
        return None
    text = str(val).strip()
    return text or None


def _as_dict(val: Any) -> Dict[str, Any]:
    return val if isinstance(val, dict) else {}


def _as_list(val: Any) -> List[Any]:
    return val if isinstance(val, list) else []


def _engine_status_from_executions(
    engine_executions: Iterable[Any], names: Tuple[str, ...]
) -> Tuple[Optional[str], Optional[str]]:
    """Aggregate status and mode for an engine family across `engine_executions`."""
    matches = []
    for entry in engine_executions:
        if not isinstance(entry, dict):
            continue
        eng = str(entry.get("engine") or "").strip().lower()
        if eng in names:
            matches.append(entry)
    if not matches:
        return None, None
    statuses = [str(m.get("status") or "").strip().lower() for m in matches]
    modes = [str(m.get("engine_mode") or "").strip() for m in matches if m.get("engine_mode")]
    # Any still-running entry keeps the family unfinished.
    for s in statuses:
        if s in _NON_TERMINAL_ENGINE_STATUSES:
            return s or "running", modes[0] if modes else None
    if len(set(statuses)) == 1:
        return statuses[0], modes[0] if modes else None
    if all(s in ("passed", "completed", "skipped") for s in statuses):
        return "completed", modes[0] if modes else None
    if any(s in ("failed", "error", "rejected", "incomplete") for s in statuses):
        return "partial", modes[0] if modes else None
    return statuses[0], modes[0] if modes else None


def check_all_engines_completed(
    report_data: Optional[Dict[str, Any]],
    requested_payload: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Check whether all enabled engines (Playwright, API, k6, Security/ZAP) finished."""
    data = _as_dict(report_data)
    summary = _as_dict(data.get("summary"))
    details = _as_dict(data.get("details"))
    engine_executions = _as_list(data.get("engine_executions"))
    req = _as_dict(requested_payload)

    pw_list = _as_list(details.get("playwright"))
    api_obj = _as_dict(details.get("api"))
    api_results = _as_list(api_obj.get("results"))
    k6_obj = _as_dict(details.get("k6"))
    zap_obj = _as_dict(details.get("zap"))

    def enabled_flag(req_key: str, default: bool) -> bool:
        val = req.get(req_key)
        return val if isinstance(val, bool) else default

    has_api_tests = bool(api_results) or bool(_as_list(req.get("api_tests")))

    pw_exec_status, pw_exec_mode = _engine_status_from_executions(engine_executions, ("playwright",))
    api_exec_status, api_exec_mode = _engine_status_from_executions(engine_executions, ("api", "rest_api"))
    k6_exec_status, k6_exec_mode = _engine_status_from_executions(engine_executions, ("k6", "performance", "load"))
    sec_exec_status, sec_exec_mode = _engine_status_from_executions(engine_executions, ("zap", "security"))

    pw_enabled = enabled_flag("functional_enabled", bool(pw_list) or pw_exec_status is not None)
    api_enabled = enabled_flag("api_enabled", has_api_tests or api_exec_status is not None) and (
        has_api_tests or api_exec_status is not None
    )
    k6_enabled = enabled_flag("load_enabled", bool(k6_obj) or k6_exec_status is not None)
    sec_enabled = enabled_flag("security_enabled", bool(zap_obj) or sec_exec_status is not None)

    def resolve_state(
        *,
        enabled: bool,
        exec_status: Optional[str],
        exec_mode: Optional[str],
        fallback_status: Any,
        fallback_mode: Any,
        infer_completed: bool = False,
    ) -> Dict[str, Any]:
        mode = str(exec_mode or fallback_mode or "unknown")
        if not enabled:
            return {"enabled": False, "status": "skipped", "engine_mode": mode, "finished": True}
        raw_status = str(exec_status or fallback_status or "").strip().lower()
        if not raw_status and infer_completed:
            raw_status = "completed"
        finished = raw_status not in _NON_TERMINAL_ENGINE_STATUSES
        return {
            "enabled": True,
            "status": raw_status or "not_run",
            "engine_mode": mode,
            "finished": finished,
        }

    engines = {
        "playwright": resolve_state(
            enabled=pw_enabled,
            exec_status=pw_exec_status,
            exec_mode=pw_exec_mode,
            fallback_status="completed" if pw_list else None,
            fallback_mode="playwright",
            infer_completed=bool(pw_list),
        ),
        "api": resolve_state(
            enabled=api_enabled,
            exec_status=api_exec_status,
            exec_mode=api_exec_mode,
            fallback_status=api_obj.get("status") or ("completed" if api_results else None),
            fallback_mode="rest_api",
            infer_completed=bool(api_results),
        ),
        "k6": resolve_state(
            enabled=k6_enabled,
            exec_status=k6_exec_status,
            exec_mode=k6_exec_mode,
            fallback_status=summary.get("k6_status") or k6_obj.get("status"),
            fallback_mode=summary.get("k6_engine_mode") or k6_obj.get("engine_mode"),
        ),
        "security": resolve_state(
            enabled=sec_enabled,
            exec_status=sec_exec_status,
            exec_mode=sec_exec_mode,
            fallback_status=summary.get("zap_status") or zap_obj.get("status"),
            fallback_mode=summary.get("zap_engine_mode") or zap_obj.get("engine_mode"),
        ),
    }

    pending = [name for name, state in engines.items() if state["enabled"] and not state["finished"]]
    return {
        "all_engines_completed": len(pending) == 0,
        "pending_engines": pending,
        "engines": engines,
    }


def _index_original_specs(requested_payload: Optional[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Index original test case specs by `test_id` across accepted request shapes."""
    specs: Dict[str, Dict[str, Any]] = {}
    req = _as_dict(requested_payload)
    candidates: List[Any] = []
    candidates.extend(_as_list(req.get("tests")))
    candidates.extend(_as_list(req.get("qa")))
    raw_suite = _as_dict(req.get("raw_test_suite"))
    candidates.extend(_as_list(raw_suite.get("qa")))
    test_suite = _as_dict(req.get("test_suite"))
    candidates.extend(_as_list(test_suite.get("qa")))

    for item in candidates:
        if not isinstance(item, dict):
            continue
        tid = str(item.get("test_id") or item.get("id") or "").strip()
        if tid and tid not in specs:
            specs[tid] = redact_sensitive(item)
    return specs


def _extract_source_suite_meta(requested_payload: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Preserve redacted top-level schema metadata so Phase 1 can mirror the input JSON shape."""
    req = _as_dict(requested_payload)
    suite_src: Dict[str, Any] = {}
    for cand in (_as_dict(req.get("raw_test_suite")), _as_dict(req.get("test_suite")), req):
        if cand.get("export_schema_version") is not None or isinstance(cand.get("qa"), list):
            suite_src = cand
            break
    qa_list = _as_list(suite_src.get("qa")) or _as_list(req.get("tests"))
    is_exec_export = bool(
        suite_src.get("export_schema_version") is not None
        or any(
            isinstance(c, dict)
            and (
                isinstance(c.get("expected"), list)
                or "execution_readiness" in c
                or any(isinstance(s, dict) and "selector" in s for s in _as_list(c.get("steps")))
            )
            for c in qa_list
        )
    )
    return redact_sensitive(
        {
            "input_format": "execution_export_v1" if is_exec_export else "test_suite",
            "export_schema_version": suite_src.get("export_schema_version", 1) if is_exec_export else None,
            "project_id": suite_src.get("project_id") or req.get("project_id"),
            "suite_version_no": suite_src.get("suite_version_no") or req.get("suite_version_no"),
            "flow_version_no": suite_src.get("flow_version_no"),
            "runner": suite_src.get("runner") or "playwright-service",
            "engine": suite_src.get("engine") or "service",
            "developer": _as_list(suite_src.get("developer")),
            "qa_total": len(qa_list),
        }
    )


def _matches_selection(status: str, selection: str) -> bool:
    st_low = str(status or "").strip().lower()
    if selection == "passed":
        return st_low == "passed"
    if selection == "failed":
        return st_low not in ("passed", "skipped")
    return True


def build_feedback_bundle(
    *,
    run_summary: Dict[str, Any],
    report_data: Dict[str, Any],
    requested_payload: Optional[Dict[str, Any]],
    selection: str = "failed",
) -> Dict[str, Any]:
    """Package a redacted Execution -> Phase 1 feedback bundle filtered by selection mode."""
    mode = normalize_selection_mode(selection)
    summary = _as_dict(report_data.get("summary"))
    details = _as_dict(report_data.get("details"))
    lineage = extract_lineage(requested_payload)
    completion = check_all_engines_completed(report_data, requested_payload)
    original_specs = _index_original_specs(requested_payload)

    raw_pw = [r for r in _as_list(details.get("playwright")) if isinstance(r, dict)]
    selected_pw: List[Dict[str, Any]] = []
    screenshot_refs: List[Dict[str, Any]] = []
    seen_shots = set()

    for row in raw_pw:
        status = str(row.get("status") or "failed").strip().lower()
        if not _matches_selection(status, mode):
            continue
        test_id = str(row.get("test_id") or row.get("id") or "").strip()
        shots = []
        for raw_shot in _as_list(row.get("screenshots")):
            norm = normalize_evidence_path(raw_shot)
            if not norm:
                continue
            shots.append(norm)
            shot_key = (test_id, norm)
            if shot_key not in seen_shots:
                seen_shots.add(shot_key)
                screenshot_refs.append(
                    {
                        "test_id": test_id,
                        "url": norm,
                        "label": str(row.get("name") or test_id),
                        "step": None,
                    }
                )
        raw_steps = []
        for idx, step in enumerate(_as_list(row.get("steps"))):
            if isinstance(step, dict):
                raw_steps.append(
                    {
                        "step": step.get("step", idx + 1),
                        "action": str(step.get("action") or "step"),
                        "status": str(step.get("status") or "unknown"),
                        "error": _clean_str(redact_sensitive(step.get("error"))) or "",
                    }
                )
        selected_pw.append(
            {
                "test_id": test_id,
                "name": str(row.get("name") or test_id),
                "status": status,
                "browser": _clean_str(row.get("browser")) or "chromium",
                "page_url": _clean_str(row.get("page_url") or row.get("target_url")),
                "error": _clean_str(redact_sensitive(row.get("error"))),
                "failure_classification": _clean_str(row.get("failure_classification")) or "none",
                "duration_ms": _safe_float(row.get("duration_ms")),
                "steps": raw_steps,
                "screenshots": shots,
                "original_case": original_specs.get(test_id),
            }
        )

    api_obj = _as_dict(details.get("api"))
    raw_api = [r for r in _as_list(api_obj.get("results")) if isinstance(r, dict)]
    selected_api: List[Dict[str, Any]] = []
    for item in raw_api:
        status = str(item.get("status") or "failed").strip().lower()
        if not _matches_selection(status, mode):
            continue
        selected_api.append(
            {
                "test_id": str(item.get("test_id") or "").strip(),
                "name": _clean_str(item.get("name")),
                "method": str(item.get("method") or "GET").upper(),
                "url": str(item.get("url") or ""),
                "status": status,
                "status_code": item.get("status_code") if isinstance(item.get("status_code"), int) else None,
                "response_time_ms": _safe_float(item.get("response_time_ms")),
                "error": _clean_str(redact_sensitive(item.get("error"))),
            }
        )

    k6_obj = _as_dict(details.get("k6"))
    k6_metrics = _as_dict(k6_obj.get("metrics"))
    k6_duration = _as_dict(k6_metrics.get("http_req_duration"))
    k6_summary = {
        "status": str(summary.get("k6_status") or k6_obj.get("status") or "not_run"),
        "engine_mode": str(summary.get("k6_engine_mode") or k6_obj.get("engine_mode") or "unknown"),
        "total_requests": _safe_int(k6_obj.get("total_requests")),
        "avg_response_time": _safe_float(summary.get("k6_avg_response_time") if summary.get("k6_avg_response_time") is not None else k6_duration.get("avg")),
        "p50_response_time": _safe_float(k6_obj.get("p50_response_time")),
        "p90_response_time": _safe_float(k6_obj.get("p90_response_time")),
        "p95_response_time": _safe_float(summary.get("k6_p95_response_time") if summary.get("k6_p95_response_time") is not None else k6_obj.get("p95_response_time")),
        "max_response_time": _safe_float(k6_obj.get("max_response_time")),
        "error_rate": _safe_float(k6_obj.get("error_rate")),
        "requests_per_sec": _safe_float(k6_obj.get("requests_per_sec")),
        "threshold_checks": redact_sensitive(_as_list(k6_obj.get("threshold_checks"))),
        "targets_tested": [str(t) for t in _as_list(k6_obj.get("targets_tested")) if t],
        "error": _clean_str(redact_sensitive(k6_obj.get("error"))),
    }

    zap_obj = _as_dict(details.get("zap"))
    zap_findings_raw = [f for f in _as_list(zap_obj.get("findings")) if isinstance(f, dict)]
    zap_findings = [
        {
            "risk_level": str(f.get("risk_level") or "Low"),
            "confidence": _clean_str(f.get("confidence")),
            "description": str(f.get("description") or f.get("alert") or "Finding"),
            "affected_url": str(f.get("affected_url") or ""),
            "cwe_id": _clean_str(f.get("cwe_id")),
            "owasp_category": _clean_str(f.get("owasp_category")),
            "owasp_ref": _clean_str(f.get("owasp_ref")),
            "scope": _clean_str(f.get("scope")),
            "remediation": _clean_str(redact_sensitive(f.get("remediation"))),
        }
        for f in zap_findings_raw
    ]
    security_summary = {
        "status": str(summary.get("zap_status") or zap_obj.get("status") or "not_run"),
        "engine_mode": str(summary.get("zap_engine_mode") or zap_obj.get("engine_mode") or "unknown"),
        "active_scan_executed": bool(zap_obj.get("active_scan_executed")),
        "findings_count": len(zap_findings),
        "findings": zap_findings,
        "scan_limitations": [str(x) for x in _as_list(zap_obj.get("scan_limitations")) if x],
        "error": _clean_str(redact_sensitive(zap_obj.get("error"))),
    }

    pw_passed = sum(1 for r in raw_pw if str(r.get("status") or "").lower() == "passed")
    pw_blocked = sum(1 for r in raw_pw if str(r.get("status") or "").lower() == "blocked")
    pw_skipped = sum(1 for r in raw_pw if str(r.get("status") or "").lower() == "skipped")
    pw_failed = sum(
        1
        for r in raw_pw
        if str(r.get("status") or "").lower() not in ("passed", "blocked", "skipped")
    )
    api_passed = sum(1 for r in raw_api if str(r.get("status") or "").lower() == "passed")
    api_failed = len(raw_api) - api_passed
    current_iteration = lineage["iteration_no"] or 1

    return {
        "source_run_id": str(run_summary.get("run_id") or report_data.get("run_id") or ""),
        "app_url": str(run_summary.get("app_url") or _as_dict(report_data.get("website_intelligence")).get("start_url") or ""),
        "run_status": str(run_summary.get("status") or ""),
        "completeness_status": str(report_data.get("completeness_status") or "complete"),
        "selection_mode": mode,
        "iteration_no": current_iteration,
        "next_iteration_no": current_iteration + 1,
        "baseline_run_id": lineage["baseline_run_id"] or str(run_summary.get("run_id") or ""),
        "parent_run_id": lineage["parent_run_id"],
        "suite_version_no": lineage["suite_version_no"],
        "all_engines_completed": completion["all_engines_completed"],
        "pending_engines": completion["pending_engines"],
        "engine_completion": completion["engines"],
        "counts": {
            "playwright_total": len(raw_pw),
            "playwright_passed": pw_passed,
            "playwright_failed": pw_failed,
            "playwright_blocked": pw_blocked,
            "playwright_skipped": pw_skipped,
            "playwright_selected": len(selected_pw),
            "api_total": len(raw_api),
            "api_passed": api_passed,
            "api_failed": api_failed,
            "api_selected": len(selected_api),
            "screenshot_count": len(screenshot_refs),
            "k6_status": k6_summary["status"],
            "security_status": security_summary["status"],
            "security_findings_count": security_summary["findings_count"],
        },
        "playwright_cases": selected_pw,
        "api_cases": selected_api,
        "k6_summary": k6_summary,
        "security_summary": security_summary,
        "screenshots": screenshot_refs,
        "source_suite_meta": _extract_source_suite_meta(requested_payload),
    }


def _safe_float(val: Any) -> Optional[float]:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        return round(float(val), 3)
    return None


def _safe_int(val: Any) -> Optional[int]:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        return int(val)
    return None


def _delta(before: Optional[float], after: Optional[float]) -> Optional[float]:
    if before is None or after is None:
        return None
    return round(after - before, 3)


def _classify_pair(before_status: Optional[str], after_status: Optional[str]) -> str:
    if before_status is None and after_status is not None:
        return "NEW"
    if before_status is not None and after_status is None:
        return "REMOVED"
    b_pass = str(before_status or "").lower() == "passed"
    a_pass = str(after_status or "").lower() == "passed"
    if not b_pass and a_pass:
        return "FIXED"
    if b_pass and not a_pass:
        return "REGRESSED"
    if b_pass and a_pass:
        return "STILL_PASSING"
    return "STILL_FAILING"


def _extract_k6_metrics(report_data: Dict[str, Any]) -> Dict[str, Any]:
    summary = _as_dict(report_data.get("summary"))
    k6_obj = _as_dict(_as_dict(report_data.get("details")).get("k6"))
    duration = _as_dict(_as_dict(k6_obj.get("metrics")).get("http_req_duration"))
    return {
        "status": str(summary.get("k6_status") or k6_obj.get("status") or "not_run"),
        "engine_mode": str(summary.get("k6_engine_mode") or k6_obj.get("engine_mode") or "unknown"),
        "avg_response_time": _safe_float(summary.get("k6_avg_response_time") if summary.get("k6_avg_response_time") is not None else duration.get("avg")),
        "p50_response_time": _safe_float(k6_obj.get("p50_response_time")),
        "p95_response_time": _safe_float(summary.get("k6_p95_response_time") if summary.get("k6_p95_response_time") is not None else k6_obj.get("p95_response_time")),
        "error_rate": _safe_float(k6_obj.get("error_rate")),
        "requests_per_sec": _safe_float(k6_obj.get("requests_per_sec")),
        "total_requests": _safe_int(k6_obj.get("total_requests")),
    }


def _security_finding_key(finding: Dict[str, Any]) -> Tuple[str, str, str]:
    risk = str(finding.get("risk_level") or "Low").strip().lower()
    desc = str(finding.get("description") or finding.get("alert") or "Finding").strip().lower()
    url = str(finding.get("affected_url") or "").strip().lower()
    return (risk, desc, url)


def _normalize_security_finding(finding: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "risk_level": str(finding.get("risk_level") or "Low"),
        "description": str(finding.get("description") or finding.get("alert") or "Finding"),
        "affected_url": str(finding.get("affected_url") or ""),
        "owasp_category": _clean_str(finding.get("owasp_category")),
        "owasp_ref": _clean_str(finding.get("owasp_ref")),
        "cwe_id": _clean_str(finding.get("cwe_id")),
    }


def compare_execution_runs(
    *,
    before_summary: Dict[str, Any],
    before_report: Dict[str, Any],
    after_summary: Dict[str, Any],
    after_report: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute a deterministic Before vs. After diff across Playwright, API, k6, and Security."""
    b_sum = _as_dict(before_report.get("summary"))
    a_sum = _as_dict(after_report.get("summary"))
    b_det = _as_dict(before_report.get("details"))
    a_det = _as_dict(after_report.get("details"))

    b_pw = [r for r in _as_list(b_det.get("playwright")) if isinstance(r, dict)]
    a_pw = [r for r in _as_list(a_det.get("playwright")) if isinstance(r, dict)]

    all_browsers = {
        str(r.get("browser") or "").strip().lower()
        for r in (*b_pw, *a_pw)
        if str(r.get("browser") or "").strip()
    }
    multi_browser = len(all_browsers) > 1

    def pw_key(row: Dict[str, Any]) -> str:
        tid = str(row.get("test_id") or row.get("id") or "").strip()
        if multi_browser:
            browser = str(row.get("browser") or "chromium").strip().lower()
            return f"{tid}::{browser}"
        return tid

    b_pw_map: Dict[str, Dict[str, Any]] = {}
    for row in b_pw:
        k = pw_key(row)
        if k:
            b_pw_map[k] = row
    a_pw_map: Dict[str, Dict[str, Any]] = {}
    for row in a_pw:
        k = pw_key(row)
        if k:
            a_pw_map[k] = row

    ordered_keys = list(dict.fromkeys([*b_pw_map.keys(), *a_pw_map.keys()]))
    test_deltas: List[Dict[str, Any]] = []
    counts = {
        "fixed": 0,
        "regressed": 0,
        "still_failing": 0,
        "still_passing": 0,
        "new": 0,
        "removed": 0,
    }
    for key in ordered_keys:
        b_row = b_pw_map.get(key)
        a_row = a_pw_map.get(key)
        b_status = str(b_row.get("status") or "failed").lower() if b_row else None
        a_status = str(a_row.get("status") or "failed").lower() if a_row else None
        change = _classify_pair(b_status, a_status)
        counts[change.lower()] += 1
        ref = a_row or b_row or {}
        test_deltas.append(
            {
                "key": key,
                "test_id": str(ref.get("test_id") or ref.get("id") or key),
                "name": str(ref.get("name") or ref.get("test_id") or key),
                "browser": _clean_str(ref.get("browser")) or "chromium",
                "change": change,
                "before_status": b_status,
                "after_status": a_status,
                "before_error": _clean_str(redact_sensitive(b_row.get("error"))) if b_row else None,
                "after_error": _clean_str(redact_sensitive(a_row.get("error"))) if a_row else None,
                "before_failure_classification": _clean_str(b_row.get("failure_classification")) if b_row else None,
                "after_failure_classification": _clean_str(a_row.get("failure_classification")) if a_row else None,
                "before_duration_ms": _safe_float(b_row.get("duration_ms")) if b_row else None,
                "after_duration_ms": _safe_float(a_row.get("duration_ms")) if a_row else None,
                "duration_delta_ms": _delta(
                    _safe_float(b_row.get("duration_ms")) if b_row else None,
                    _safe_float(a_row.get("duration_ms")) if a_row else None,
                ),
                "before_screenshots": [
                    normalize_evidence_path(s) for s in _as_list(b_row.get("screenshots")) if normalize_evidence_path(s)
                ]
                if b_row
                else [],
                "after_screenshots": [
                    normalize_evidence_path(s) for s in _as_list(a_row.get("screenshots")) if normalize_evidence_path(s)
                ]
                if a_row
                else [],
            }
        )

    b_api = [r for r in _as_list(_as_dict(b_det.get("api")).get("results")) if isinstance(r, dict)]
    a_api = [r for r in _as_list(_as_dict(a_det.get("api")).get("results")) if isinstance(r, dict)]

    def api_key(item: Dict[str, Any]) -> str:
        tid = str(item.get("test_id") or "").strip()
        return tid or f"{str(item.get('method') or 'GET').upper()} {str(item.get('url') or '').strip()}"

    b_api_map = {api_key(i): i for i in b_api if api_key(i)}
    a_api_map = {api_key(i): i for i in a_api if api_key(i)}
    api_deltas: List[Dict[str, Any]] = []
    for k in dict.fromkeys([*b_api_map.keys(), *a_api_map.keys()]):
        bi = b_api_map.get(k)
        ai = a_api_map.get(k)
        bs = str(bi.get("status") or "failed").lower() if bi else None
        as_ = str(ai.get("status") or "failed").lower() if ai else None
        ref = ai or bi or {}
        api_deltas.append(
            {
                "key": k,
                "test_id": str(ref.get("test_id") or k),
                "method": str(ref.get("method") or "GET").upper(),
                "url": str(ref.get("url") or ""),
                "change": _classify_pair(bs, as_),
                "before_status": bs,
                "after_status": as_,
                "before_status_code": bi.get("status_code") if bi and isinstance(bi.get("status_code"), int) else None,
                "after_status_code": ai.get("status_code") if ai and isinstance(ai.get("status_code"), int) else None,
                "before_error": _clean_str(redact_sensitive(bi.get("error"))) if bi else None,
                "after_error": _clean_str(redact_sensitive(ai.get("error"))) if ai else None,
            }
        )

    b_k6 = _extract_k6_metrics(before_report)
    a_k6 = _extract_k6_metrics(after_report)
    k6_delta = {
        "before": b_k6,
        "after": a_k6,
        "avg_response_time_delta": _delta(b_k6["avg_response_time"], a_k6["avg_response_time"]),
        "p50_response_time_delta": _delta(b_k6["p50_response_time"], a_k6["p50_response_time"]),
        "p95_response_time_delta": _delta(b_k6["p95_response_time"], a_k6["p95_response_time"]),
        "error_rate_delta": _delta(b_k6["error_rate"], a_k6["error_rate"]),
        "requests_per_sec_delta": _delta(b_k6["requests_per_sec"], a_k6["requests_per_sec"]),
    }

    b_sec_raw = [f for f in _as_list(_as_dict(b_det.get("zap")).get("findings")) if isinstance(f, dict)]
    a_sec_raw = [f for f in _as_list(_as_dict(a_det.get("zap")).get("findings")) if isinstance(f, dict)]
    b_sec_map = {_security_finding_key(f): _normalize_security_finding(f) for f in b_sec_raw}
    a_sec_map = {_security_finding_key(f): _normalize_security_finding(f) for f in a_sec_raw}

    resolved_sec = [v for k, v in b_sec_map.items() if k not in a_sec_map]
    new_sec = [v for k, v in a_sec_map.items() if k not in b_sec_map]
    persistent_sec = [v for k, v in a_sec_map.items() if k in b_sec_map]

    security_delta = {
        "before_status": str(b_sum.get("zap_status") or _as_dict(b_det.get("zap")).get("status") or "not_run"),
        "after_status": str(a_sum.get("zap_status") or _as_dict(a_det.get("zap")).get("status") or "not_run"),
        "before_count": len(b_sec_map),
        "after_count": len(a_sec_map),
        "count_delta": len(a_sec_map) - len(b_sec_map),
        "resolved": resolved_sec,
        "new": new_sec,
        "persistent": persistent_sec,
    }

    b_total = int(b_sum.get("total_tests_run") if isinstance(b_sum.get("total_tests_run"), (int, float)) else len(b_pw) + len(b_api))
    a_total = int(a_sum.get("total_tests_run") if isinstance(a_sum.get("total_tests_run"), (int, float)) else len(a_pw) + len(a_api))
    b_passed = int(
        b_sum.get("total_tests_passed")
        if isinstance(b_sum.get("total_tests_passed"), (int, float))
        else sum(1 for r in b_pw if str(r.get("status") or "").lower() == "passed")
        + sum(1 for r in b_api if str(r.get("status") or "").lower() == "passed")
    )
    a_passed = int(
        a_sum.get("total_tests_passed")
        if isinstance(a_sum.get("total_tests_passed"), (int, float))
        else sum(1 for r in a_pw if str(r.get("status") or "").lower() == "passed")
        + sum(1 for r in a_api if str(r.get("status") or "").lower() == "passed")
    )
    b_skipped = int(
        b_sum.get("total_tests_skipped")
        if isinstance(b_sum.get("total_tests_skipped"), (int, float))
        else sum(1 for r in b_pw if str(r.get("status") or "").lower() == "skipped")
    )
    a_skipped = int(
        a_sum.get("total_tests_skipped")
        if isinstance(a_sum.get("total_tests_skipped"), (int, float))
        else sum(1 for r in a_pw if str(r.get("status") or "").lower() == "skipped")
    )
    b_failed = int(
        b_sum.get("total_tests_failed")
        if isinstance(b_sum.get("total_tests_failed"), (int, float))
        else max(0, b_total - b_passed - b_skipped)
    )
    a_failed = int(
        a_sum.get("total_tests_failed")
        if isinstance(a_sum.get("total_tests_failed"), (int, float))
        else max(0, a_total - a_passed - a_skipped)
    )
    b_eval = max(0, b_total - b_skipped)
    a_eval = max(0, a_total - a_skipped)
    b_rate = round((b_passed / b_eval) * 100.0, 1) if b_eval > 0 else 0.0
    a_rate = round((a_passed / a_eval) * 100.0, 1) if a_eval > 0 else 0.0

    # Overall deterministic verdict
    improved_signals = (
        counts["fixed"] > 0
        or len(resolved_sec) > 0
        or a_rate > b_rate
        or (
            k6_delta["error_rate_delta"] is not None
            and k6_delta["error_rate_delta"] < 0
        )
    )
    regressed_signals = (
        counts["regressed"] > 0
        or len(new_sec) > 0
        or a_rate < b_rate
        or (
            k6_delta["error_rate_delta"] is not None
            and k6_delta["error_rate_delta"] > 0
        )
    )
    if improved_signals and not regressed_signals:
        verdict = "improved"
    elif regressed_signals and not improved_signals:
        verdict = "regressed"
    elif improved_signals and regressed_signals:
        verdict = "mixed"
    else:
        verdict = "unchanged"

    return {
        "verdict": verdict,
        "before_run": {
            "run_id": str(before_summary.get("run_id") or before_report.get("run_id") or ""),
            "app_url": str(before_summary.get("app_url") or ""),
            "status": str(before_summary.get("status") or ""),
            "created_at": before_summary.get("created_at"),
            "lineage": before_summary.get("lineage") or {},
        },
        "after_run": {
            "run_id": str(after_summary.get("run_id") or after_report.get("run_id") or ""),
            "app_url": str(after_summary.get("app_url") or ""),
            "status": str(after_summary.get("status") or ""),
            "created_at": after_summary.get("created_at"),
            "lineage": after_summary.get("lineage") or {},
        },
        "summary_delta": {
            "before_total": b_total,
            "after_total": a_total,
            "total_delta": a_total - b_total,
            "before_passed": b_passed,
            "after_passed": a_passed,
            "passed_delta": a_passed - b_passed,
            "before_failed": b_failed,
            "after_failed": a_failed,
            "failed_delta": a_failed - b_failed,
            "before_pass_rate": b_rate,
            "after_pass_rate": a_rate,
            "pass_rate_delta": round(a_rate - b_rate, 1),
            "before_execution_time_seconds": _safe_float(b_sum.get("total_execution_time_seconds")),
            "after_execution_time_seconds": _safe_float(a_sum.get("total_execution_time_seconds")),
            "execution_time_delta_seconds": _delta(
                _safe_float(b_sum.get("total_execution_time_seconds")),
                _safe_float(a_sum.get("total_execution_time_seconds")),
            ),
        },
        "playwright_counts": counts,
        "playwright_deltas": test_deltas,
        "api_deltas": api_deltas,
        "k6_delta": k6_delta,
        "security_delta": security_delta,
    }
