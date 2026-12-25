"""Full Production Execution Pipeline Orchestrator.

Executes:
1. Input adaptation & validation (`contracts.adapter`)
2. Website Discovery & Navigation Graph (`discovery.crawler`) when enabled
3. Multi-Browser Playwright UI matrix (`chromium`, `firefox`, `webkit`)
4. REST API verification (`utils.api_runner`)
5. Hybrid Performance testing (real `k6` CLI across discovered endpoints + browser timing)
6. Security auditing (`zap_baseline` or `passive_http_audit`)
7. Unified Page-by-Page Report generation + DB/EvidenceStore persistence
"""

from __future__ import annotations

import time
import uuid
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from contracts.adapter import adapt_payload
from contracts.schemas import AuthConfig, PerformanceTestSpec, SafetyConstraints, SecurityTestSpec
from core.logging_config import correlation_context, get_logger, metrics
from core.settings import get_settings
from db import repository
from hitl.manager import get_hitl_manager
from storage.evidence_store import EvidenceStore, StoredArtifact, get_evidence_store
from utils.api_runner import execute_api_test_suite
from utils.k6_runner import run_load_test_spec
from utils.playwright_runner import execute_playwright_multi_browser
from utils.report_generator import generate_report
from utils.zap_runner import run_security_scan_spec

logger = get_logger("pipeline")


def execute_run_pipeline(
    payload: Dict[str, Any],
    *,
    run_id: Optional[str] = None,
    persist_db: bool = True,
    evidence_store: Optional[EvidenceStore] = None,
) -> Dict[str, Any]:
    """Run all enabled engines for a single execution run and persist results/report."""
    settings = get_settings()
    store = evidence_store or get_evidence_store()
    eff_run_id = run_id or payload.get("run_id") or f"run_{int(time.time())}_{uuid.uuid4().hex[:6]}"
    app_url = str(payload.get("app_url") or "").strip()
    start_time = time.time()

    with correlation_context(run_id=eff_run_id, component="pipeline"):
        metrics.inc("runs_started")
        safety_raw = payload.get("safety") or {}
        safety = SafetyConstraints.model_validate(safety_raw) if isinstance(safety_raw, dict) else SafetyConstraints()
        from utils.playwright_runner import resolve_browser_selection

        browsers = resolve_browser_selection(
            browsers=payload.get("browsers"),
            browser=payload.get("browser"),
        )

        verify_tls = payload.get("verify_tls")
        tls_verify = settings.default_verify_tls if verify_tls is None else bool(verify_tls)

        base_host = (urlparse(app_url if "://" in app_url else f"https://{app_url}").hostname or "").lower()
        safety_kwargs: Dict[str, Any] = {
            "allowed_hosts": list(dict.fromkeys([*(safety.allowed_hosts or []), base_host])),
            "authorized": safety.authorized,
            "allow_external": safety.allow_external,
            "require_explicit_scope": False,
        }

        if persist_db:
            if not repository.update_run_stage(eff_run_id, status="discovering", stage="adapting_payload", lease_seconds=settings.job_lease_seconds):
                return {"run_id": eff_run_id, "status": "cancelled", "message": "Run cancelled before start."}

        engine_executions: List[Dict[str, Any]] = []
        discovery_result: Dict[str, Any] = {
            "status": "skipped",
            "start_url": app_url,
            "pages_crawled_count": 0,
            "discovered_pages": [],
            "navigation_edges": [],
        }

        # 1. Website Discovery & Navigation Intelligence (learns live routes & navigation links before test adaptation)
        discovery_enabled = bool(payload.get("discovery_enabled", False))
        if discovery_enabled and app_url:
            from discovery.crawler import discover_website

            if persist_db:
                repository.upsert_engine_execution(eff_run_id, engine_key="discovery", engine="discovery", browser=None, status="running", engine_mode="playwright_crawler")
            discovery_result = discover_website(
                app_url,
                max_pages=int(payload.get("max_crawl_pages") or 8),
                verify_tls=tls_verify,
                allowed_hosts=safety_kwargs["allowed_hosts"],
                authorized=safety.authorized,
                allow_external=safety.allow_external,
            )
            if persist_db:
                repository.save_discovered_pages(eff_run_id, discovery_result.get("discovered_pages") or [])
                repository.upsert_engine_execution(
                    eff_run_id,
                    engine_key="discovery",
                    engine="discovery",
                    browser=None,
                    status="completed" if discovery_result.get("status") == "success" else discovery_result.get("status", "failed"),
                    engine_mode="playwright_crawler",
                    summary={"pages_discovered": discovery_result.get("pages_crawled_count", 0)},
                    error_message="; ".join(discovery_result.get("errors") or []),
                )
            engine_executions.append({
                "engine_key": "discovery",
                "engine": "discovery",
                "browser": None,
                "status": "completed" if discovery_result.get("status") == "success" else discovery_result.get("status", "failed"),
                "engine_mode": "playwright_crawler",
                "error_message": "; ".join(discovery_result.get("errors") or []),
            })

        # 2. Adapt Brain / v1 / v2 / legacy payload using live site navigation & routes
        if payload.get("raw_test_suite") is not None:
            source_payload: Any = payload["raw_test_suite"]
        elif payload.get("test_suite") is not None:
            source_payload = {"test_suite": payload["test_suite"]}
        elif payload.get("qa") is not None or payload.get("developer") is not None:
            source_payload = {"qa": payload.get("qa") or [], "developer": payload.get("developer") or []}
        else:
            source_payload = list(payload.get("tests") or [])

        adapted = adapt_payload(
            source_payload,
            base_url=app_url,
            flow=payload.get("flow"),
            screen_routes=payload.get("screen_routes"),
            discovered_pages=discovery_result.get("discovered_pages"),
            navigation_edges=discovery_result.get("navigation_edges"),
        )
        # If user did not provide explicit UI tests, execute discovered page tests
        if not adapted.ui_tests and discovery_result.get("tests"):
            adapted = adapt_payload(
                discovery_result["tests"],
                base_url=app_url,
                screen_routes=discovery_result.get("screen_routes"),
            )
        if len(adapted.ui_tests) > settings.max_tests_per_run:
            adapted.ui_tests = adapted.ui_tests[: settings.max_tests_per_run]
            adapted.warnings.append(f"Truncated UI tests to MAX_TESTS_PER_RUN={settings.max_tests_per_run}.")

        if persist_db and not repository.update_run_stage(eff_run_id, status="running", stage="playwright", lease_seconds=settings.job_lease_seconds):
            repository.update_run_stage(eff_run_id, status="cancelled", stage="cancelled", finished=True)
            return {"run_id": eff_run_id, "status": "cancelled"}

        # 3. Playwright Multi-Browser Functional Matrix (with HITL pause/resume)
        playwright_results: List[Dict[str, Any]] = []
        hitl_events: List[Dict[str, Any]] = []
        raw_auth = payload.get("auth")
        auth_override = (
            AuthConfig.model_validate(raw_auth)
            if isinstance(raw_auth, dict)
            else raw_auth
        )
        if payload.get("functional_enabled", True) and adapted.ui_tests:
            playwright_results, browser_status_map = execute_playwright_multi_browser(
                adapted.ui_tests,  # type: ignore[arg-type]
                browsers=browsers,
                base_url=app_url,
                auth_override=auth_override,
                max_workers=settings.browser_workers,
                headless=bool(payload.get("headless", True)),
                take_screenshots=bool(payload.get("take_screenshots", True)),
                run_id=eff_run_id,
                evidence_store=store,
                verify_tls=tls_verify,
                safety_kwargs=safety_kwargs,
                hitl_enabled=payload.get("hitl_enabled"),
                hitl_timeout_seconds=payload.get("hitl_timeout_seconds"),
                persist_db=persist_db,
            )
            for pw_r in playwright_results:
                hitl_events.extend(pw_r.get("hitl_events") or [])
            for b_name, b_meta in browser_status_map.items():
                rec = {
                    "engine_key": f"playwright:{b_name}",
                    "engine": "playwright",
                    "browser": b_name,
                    "status": b_meta["status"],
                    "engine_mode": b_name,
                    "summary": b_meta,
                    "error_message": "" if b_meta["infrastructure_errors"] == 0 else f"{b_meta['infrastructure_errors']} tests hit browser infrastructure error",
                }
                engine_executions.append(rec)
                if persist_db:
                    repository.upsert_engine_execution(
                        eff_run_id,
                        engine_key=rec["engine_key"],
                        engine="playwright",
                        browser=b_name,
                        status=rec["status"],
                        engine_mode=b_name,
                        summary=b_meta,
                        error_message=rec["error_message"],
                    )
        else:
            engine_executions.append({
                "engine_key": "playwright",
                "engine": "playwright",
                "browser": None,
                "status": "skipped",
                "engine_mode": "disabled" if not payload.get("functional_enabled", True) else "no_tests",
                "error_message": "",
            })

        if persist_db and not repository.update_run_stage(eff_run_id, status="running", stage="api", lease_seconds=settings.job_lease_seconds):
            repository.update_run_stage(eff_run_id, status="cancelled", stage="cancelled", finished=True)
            get_hitl_manager().clear_run_ephemeral_state(eff_run_id)
            return {"run_id": eff_run_id, "status": "cancelled"}

        # 4. REST API Testing
        api_result: Dict[str, Any] = {"total_run": 0, "passed": 0, "failed": 0, "results": []}
        if payload.get("api_enabled", True):
            api_tests_list = list(payload.get("api_tests") or []) + list(adapted.api_tests)
            if not api_tests_list and discovery_result.get("api_tests"):
                api_tests_list = list(discovery_result["api_tests"])
            elif not api_tests_list and app_url:
                base_app = app_url
                if not base_app.startswith(("http://", "https://")):
                    base_app = f"http://{base_app}" if ("localhost" in base_app or "127.0.0.1" in base_app) else f"https://{base_app}"
                api_tests_list.append({
                    "test_id": "API_ROOT_01",
                    "name": "Root Service Endpoint (GET /)",
                    "method": "GET",
                    "url": base_app,
                    "expected_status": 200,
                    "max_latency_ms": 6000.0,
                    "assertions": [{"type": "status_code", "value": 200}],
                })
                seen_ep = {base_app}
                for spec in adapted.ui_tests:
                    for st in spec.steps:
                        if st.action == "navigate" and isinstance(st.value, str) and st.value.startswith("http"):
                            if st.value not in seen_ep:
                                seen_ep.add(st.value)
                                path_part = urlparse(st.value).path or "/"
                                api_tests_list.append({
                                    "test_id": f"API_EP_{len(api_tests_list) + 1}",
                                    "name": f"Service Route Verification (GET {path_part[:30]})",
                                    "method": "GET",
                                    "url": st.value,
                                    "expected_status": 200,
                                    "max_latency_ms": 6000.0,
                                    "assertions": [{"type": "status_code", "value": 200}],
                                })
                                if len(api_tests_list) >= 8:
                                    break
            if api_tests_list:
                api_result = execute_api_test_suite(
                    api_tests_list,
                    verify_tls=tls_verify,
                    allowed_hosts=safety_kwargs["allowed_hosts"],
                    authorized=safety.authorized,
                    allow_external=safety.allow_external,
                )
            api_status = "completed" if api_result.get("failed", 0) == 0 else "failed"
            engine_executions.append({
                "engine_key": "api",
                "engine": "api",
                "browser": None,
                "status": api_status if api_result.get("total_run", 0) > 0 else "skipped",
                "engine_mode": "httpx",
                "error_message": "",
            })
            if persist_db:
                repository.upsert_engine_execution(
                    eff_run_id,
                    engine_key="api",
                    engine="api",
                    browser=None,
                    status=engine_executions[-1]["status"],
                    engine_mode="httpx",
                    summary={"total": api_result.get("total_run", 0), "passed": api_result.get("passed", 0), "failed": api_result.get("failed", 0)},
                )

        if persist_db and not repository.update_run_stage(eff_run_id, status="running", stage="k6", lease_seconds=settings.job_lease_seconds):
            repository.update_run_stage(eff_run_id, status="cancelled", stage="cancelled", finished=True)
            return {"run_id": eff_run_id, "status": "cancelled"}

        # 5. Hybrid k6 Load Testing (executes ALL performance_tests specs + discovered & suite pages)
        k6_result: Dict[str, Any] = {"status": "skipped", "engine_mode": "disabled"}
        k6_runs_list: List[Dict[str, Any]] = []
        discovered_urls = [p["url"] for p in (discovery_result.get("discovered_pages") or []) if p.get("url")]

        # Collect unique same-origin URLs from the submitted UI test suite so k6 and ZAP
        # cover real representative pages even when discovery/crawling is disabled.
        suite_seed_urls: List[str] = []
        seen_seed: set[str] = set(discovered_urls)
        for _spec in adapted.ui_tests:
            for _st in _spec.steps:
                if _st.action == "navigate" and isinstance(_st.value, str) and _st.value.startswith(("http://", "https://")):
                    _host = (urlparse(_st.value).hostname or "").lower()
                    if _host == base_host and _st.value not in seen_seed:
                        seen_seed.add(_st.value)
                        suite_seed_urls.append(_st.value)
                        if len(suite_seed_urls) >= 15:
                            break
            if len(suite_seed_urls) >= 15:
                break
        all_seed_urls = list(dict.fromkeys([*discovered_urls, *suite_seed_urls]))

        if payload.get("load_enabled", True):
            perf_specs = list(adapted.performance_tests)
            if not perf_specs:
                k6_cfg = payload.get("k6_config") or {}
                perf_specs = [
                    PerformanceTestSpec(
                        target_url=app_url,
                        vus=int(payload.get("vus") if payload.get("vus") is not None else k6_cfg.get("vus", 10)),
                        duration=str(payload.get("duration") or k6_cfg.get("duration") or "5s"),
                        thresholds=k6_cfg.get("thresholds") or {"max_error_rate": 0.05},
                        verify_tls=tls_verify,
                        safety=safety,
                    )
                ]
            for ps in perf_specs:
                ps.safety = safety
                ps.verify_tls = tls_verify
                res = run_load_test_spec(ps, extra_urls=all_seed_urls[:10], run_id=eff_run_id, evidence_store=store)
                k6_runs_list.append(res)
            k6_result = k6_runs_list[0] if k6_runs_list else k6_result
            engine_executions.append({
                "engine_key": "k6",
                "engine": "k6",
                "browser": None,
                "status": "completed" if k6_result.get("status") == "passed" else str(k6_result.get("status") or "failed"),
                "engine_mode": str(k6_result.get("engine_mode") or "k6_cli"),
                "error_message": str(k6_result.get("error") or ""),
            })
            if persist_db:
                repository.upsert_engine_execution(
                    eff_run_id,
                    engine_key="k6",
                    engine="k6",
                    browser=None,
                    status=engine_executions[-1]["status"],
                    engine_mode=engine_executions[-1]["engine_mode"],
                    summary={"avg_ms": k6_result.get("avg_response_time"), "p95_ms": k6_result.get("p95_response_time")},
                    error_message=engine_executions[-1]["error_message"],
                )

        if persist_db and not repository.update_run_stage(eff_run_id, status="running", stage="security", lease_seconds=settings.job_lease_seconds):
            repository.update_run_stage(eff_run_id, status="cancelled", stage="cancelled", finished=True)
            return {"run_id": eff_run_id, "status": "cancelled"}

        # 6. Security Scanning (OWASP ZAP or Passive HTTP Audit)
        zap_result: Dict[str, Any] = {"status": "skipped", "engine_mode": "disabled", "findings": []}
        sec_findings_all: List[Dict[str, Any]] = []
        if payload.get("security_enabled", True):
            sec_specs = list(adapted.security_tests)
            sec_cfg = payload.get("security_config") or {}
            allow_active = bool(sec_cfg.get("allow_active_scan", False))
            if not sec_specs:
                sec_specs = [
                    SecurityTestSpec(
                        target_url=app_url,
                        scan_mode=sec_cfg.get("scan_mode", "passive_http_audit"),
                        verify_tls=bool(sec_cfg.get("verify_tls", tls_verify)),
                        fail_on_risk=sec_cfg.get("fail_on_risk", "none"),
                        safety=safety,
                    )
                ]
            for ss in sec_specs:
                ss.safety = safety
                zap_result = run_security_scan_spec(ss, seed_urls=all_seed_urls, allow_active_scan=allow_active)
                sec_findings_all.extend(zap_result.get("findings") or [])
            zap_result["findings"] = sec_findings_all
            engine_executions.append({
                "engine_key": "security",
                "engine": "security",
                "browser": None,
                "status": str(zap_result.get("status") or "completed"),
                "engine_mode": str(zap_result.get("engine_mode") or "passive_http_audit"),
                "error_message": str(zap_result.get("error") or ""),
            })
            if persist_db:
                repository.upsert_engine_execution(
                    eff_run_id,
                    engine_key="security",
                    engine="security",
                    browser=None,
                    status=engine_executions[-1]["status"],
                    engine_mode=engine_executions[-1]["engine_mode"],
                    summary={"findings": len(sec_findings_all)},
                    error_message=engine_executions[-1]["error_message"],
                )

        # 7. Report Generation & Persistence
        if persist_db:
            repository.update_run_stage(eff_run_id, status="reporting", stage="reporting", lease_seconds=settings.job_lease_seconds)

        execution_time_seconds = round(time.time() - start_time, 2)
        excluded_dicts = [ex.model_dump(mode="json") for ex in adapted.excluded_tests]
        report = generate_report(
            playwright_results,
            k6_result,
            zap_result,
            store.root_dir,
            execution_time_seconds,
            api_result,
            excluded_tests=excluded_dicts,
            run_id=eff_run_id,
            discovery_result=discovery_result,
            engine_executions=engine_executions,
            k6_results_list=k6_runs_list,
            hitl_events=hitl_events,
            evidence_store=store,
        )

        # Always clear ephemeral in-memory HITL storage states & frames once run finishes
        get_hitl_manager().clear_run_ephemeral_state(eff_run_id)

        # Collect all StoredArtifacts from Playwright + Reports
        all_artifacts: List[StoredArtifact] = list(report.get("artifacts") or [])
        for pw in playwright_results:
            for art_dict in pw.get("artifacts") or []:
                if isinstance(art_dict, dict):
                    all_artifacts.append(StoredArtifact(**art_dict))

        final_run_status = "partial" if report.get("completeness_status") == "incomplete" else "completed"
        if persist_db:
            repository.save_test_results(eff_run_id, playwright_results=playwright_results, api_results=api_result.get("results") or [])
            repository.save_security_findings(eff_run_id, str(zap_result.get("engine_mode") or "passive_http_audit"), sec_findings_all)
            repository.save_performance_metrics(eff_run_id, k6_runs_list)
            repository.save_evidence_artifacts(all_artifacts)
            repository.save_report_record(
                eff_run_id,
                json_key=f"runs/{eff_run_id}/report.json",
                html_key=f"runs/{eff_run_id}/report.html",
                pdf_key=f"runs/{eff_run_id}/report.pdf" if report.get("pdf_report") else None,
                completeness_status=str(report.get("completeness_status") or "complete"),
                summary=report["data"]["summary"],
            )
            repository.update_run_stage(eff_run_id, status=final_run_status, stage="completed", finished=True)

        metrics.inc("runs_completed" if final_run_status == "completed" else "runs_partial")
        metrics.observe_duration("execution_pipeline", execution_time_seconds)

        return {
            "message": "Execution pipeline completed",
            "run_id": eff_run_id,
            "status": final_run_status,
            "completeness_status": report.get("completeness_status"),
            "report_urls": {
                "json": report["json_report"],
                "html": report["html_report"],
                "pdf": report["pdf_report"],
            },
            "report_data": report["data"],
        }
