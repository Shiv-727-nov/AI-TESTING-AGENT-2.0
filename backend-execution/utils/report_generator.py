"""Unified Website Intelligence Report Generator (JSON, HTML, PDF).

Consolidates Discovery navigation graph, Multi-Browser Playwright results,
REST API results, Hybrid k6 + Browser Performance metrics, Security findings
(site-wide vs page-specific), Excluded tests, and BrainFeedback into persistent
EvidenceStore artifacts (`runs/<run_id>/report.{json,html,pdf}`).
"""

from __future__ import annotations

import html
import os
import time
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from storage.evidence_store import EvidenceStore, LocalVolumeEvidenceStore, StoredArtifact

_PDF_UNICODE_MAP = str.maketrans({
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\u2026": "...",
    "\u2192": "->",
    "\u2190": "<-",
    "\u00a0": " ",
    "\u2022": "*",
})


def _safe(val: Any) -> str:
    return html.escape(str(val if val is not None else ""))


def _pdf_safe(val: Any) -> str:
    text = str(val if val is not None else "").translate(_PDF_UNICODE_MAP)
    return text.encode("latin-1", "replace").decode("latin-1")


def _norm_url_key(url: Optional[str]) -> str:
    if not url:
        return ""
    u = str(url).strip().split("#", 1)[0]
    p = urlparse(u)
    if not p.scheme or not p.netloc:
        return u
    path = (p.path or "/").rstrip("/") or "/"
    return f"{p.scheme.lower()}://{p.netloc.lower()}{path}"


def _build_page_matrix(
    discovered_pages: List[Dict[str, Any]],
    playwright_results: List[Dict[str, Any]],
    perf_list: List[Dict[str, Any]],
    security_findings: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    pages_map: Dict[str, Dict[str, Any]] = {}

    for pg in discovered_pages:
        if not isinstance(pg, dict) or not pg.get("url"):
            continue
        k = _norm_url_key(pg["url"])
        pages_map[k] = {
            "url": pg["url"],
            "canonical_url": pg.get("canonical_url"),
            "path": pg.get("path") or "/",
            "status_code": pg.get("status_code"),
            "title": pg.get("title") or pg["url"],
            "load_time_ms": pg.get("load_time_ms"),
            "discovery_source": pg.get("discovery_source") or "crawl",
            "incoming_links": list(pg.get("incoming_links") or []),
            "outgoing_links": list(pg.get("outgoing_links") or []),
            "redirect_chain": list(pg.get("redirect_chain") or []),
            "browser_timing": dict((pg.get("metadata") or {}).get("browser_timing") or {}),
            "console_errors": list((pg.get("metadata") or {}).get("console_errors") or []),
            "failed_requests": list((pg.get("metadata") or {}).get("failed_requests") or []),
            "browser_results": defaultdict(list),
            "performance_metrics": [],
            "security_findings": [],
            "evidence_urls": [],
        }

    def ensure_page(raw_url: str) -> Dict[str, Any]:
        k = _norm_url_key(raw_url)
        if k not in pages_map:
            p = urlparse(raw_url)
            pages_map[k] = {
                "url": raw_url,
                "canonical_url": None,
                "path": p.path or "/",
                "status_code": None,
                "title": raw_url,
                "load_time_ms": None,
                "discovery_source": "execution",
                "incoming_links": [],
                "outgoing_links": [],
                "redirect_chain": [],
                "browser_timing": {},
                "console_errors": [],
                "failed_requests": [],
                "browser_results": defaultdict(list),
                "performance_metrics": [],
                "security_findings": [],
                "evidence_urls": [],
            }
        return pages_map[k]

    for pw in playwright_results:
        if not isinstance(pw, dict):
            continue
        pg_url = str(pw.get("page_url") or pw.get("target_url") or "")
        if not pg_url:
            continue
        entry = ensure_page(pg_url)
        b_name = str(pw.get("browser") or "chromium")
        entry["browser_results"][b_name].append({
            "test_id": pw.get("test_id") or pw.get("id"),
            "name": pw.get("name"),
            "status": pw.get("status"),
            "failure_classification": pw.get("failure_classification"),
            "duration_ms": pw.get("duration_ms"),
        })
        for sc in pw.get("screenshots") or []:
            if sc not in entry["evidence_urls"]:
                entry["evidence_urls"].append(sc)
        if pw.get("trace_url") and pw["trace_url"] not in entry["evidence_urls"]:
            entry["evidence_urls"].append(pw["trace_url"])
        if pw.get("browser_timing") and not entry["browser_timing"]:
            entry["browser_timing"] = pw["browser_timing"]

    for pm in perf_list:
        if not isinstance(pm, dict):
            continue
        targets = pm.get("targets_tested") or ([pm.get("target_url")] if pm.get("target_url") else [])
        for tu in targets:
            if not tu:
                continue
            entry = ensure_page(str(tu))
            entry["performance_metrics"].append({
                "test_id": pm.get("test_id"),
                "engine_mode": pm.get("engine_mode"),
                "status": pm.get("status"),
                "avg_ms": pm.get("avg_response_time"),
                "p95_ms": pm.get("p95_response_time"),
                "error_rate": pm.get("error_rate"),
                "rps": pm.get("requests_per_sec"),
            })

    for sec in security_findings:
        if not isinstance(sec, dict):
            continue
        if sec.get("scope") == "site_wide":
            continue
        aff = str(sec.get("affected_url") or "")
        if aff:
            entry = ensure_page(aff)
            entry["security_findings"].append(sec)

    out = []
    for entry in pages_map.values():
        entry["browser_results"] = dict(entry["browser_results"])
        out.append(entry)
    return out


def generate_report(
    playwright_results: List[Any],
    k6_result: Dict[str, Any],
    zap_result: Dict[str, Any],
    output_dir: str,
    execution_time_seconds: float = 0.0,
    api_result: Optional[Dict[str, Any]] = None,
    excluded_tests: Optional[List[Dict[str, Any]]] = None,
    run_id: Optional[str] = None,
    discovery_result: Optional[Dict[str, Any]] = None,
    engine_executions: Optional[List[Dict[str, Any]]] = None,
    k6_results_list: Optional[List[Dict[str, Any]]] = None,
    hitl_events: Optional[List[Dict[str, Any]]] = None,
    evidence_store: Optional[EvidenceStore] = None,
) -> Dict[str, Any]:
    """Generate consolidated JSON, HTML, and PDF execution reports using EvidenceStore."""
    effective_run_id = run_id or f"run_{int(time.time())}"
    store: EvidenceStore = (
        evidence_store
        if evidence_store is not None
        else LocalVolumeEvidenceStore(root_dir=output_dir)
    )

    api_summary: Dict[str, Any] = (
        api_result
        if isinstance(api_result, dict)
        else {"total_run": 0, "passed": 0, "failed": 0, "results": []}
    )
    raw_api_results = api_summary.get("results")
    api_results_list: List[Dict[str, Any]] = (
        [r for r in raw_api_results if isinstance(r, dict)]
        if isinstance(raw_api_results, list)
        else []
    )
    excluded_list: List[Dict[str, Any]] = excluded_tests or []

    pw_run = len(playwright_results)
    pw_passed = sum(1 for r in playwright_results if isinstance(r, dict) and r.get("status") == "passed")
    pw_blocked = sum(1 for r in playwright_results if isinstance(r, dict) and r.get("status") == "blocked")
    pw_skipped = sum(1 for r in playwright_results if isinstance(r, dict) and r.get("status") == "skipped")
    pw_failed = sum(
        1
        for r in playwright_results
        if isinstance(r, dict) and r.get("status") not in ("passed", "blocked", "skipped")
    )
    api_run = len(api_results_list)
    raw_api_passed = api_summary.get("passed", 0)
    api_passed = int(raw_api_passed) if isinstance(raw_api_passed, (int, float)) else 0
    raw_api_failed = api_summary.get("failed", 0)
    api_failed = int(raw_api_failed) if isinstance(raw_api_failed, (int, float)) else 0

    total_tests_run = pw_run + api_run
    total_tests_passed = pw_passed + api_passed
    total_tests_failed = pw_failed + api_failed
    total_tests_blocked = pw_blocked
    total_tests_skipped = pw_skipped
    evaluated_tests = max(0, total_tests_run - total_tests_skipped)
    accuracy_percentage = (
        round((total_tests_passed / evaluated_tests) * 100.0, 1)
        if evaluated_tests > 0
        else 0.0
    )

    perf_all = list(k6_results_list or ([k6_result] if isinstance(k6_result, dict) and k6_result.get("status") != "skipped" else []))

    classification_counts: Counter[str] = Counter()
    brain_feedback: List[Dict[str, Any]] = []
    for r in playwright_results:
        if not isinstance(r, dict):
            continue
        cls = r.get("failure_classification")
        if cls and cls != "none":
            classification_counts[str(cls)] += 1
        fb = r.get("feedback")
        if isinstance(fb, dict) and r.get("status") != "passed":
            brain_feedback.append(fb)

    for sub_res in [*perf_all, zap_result]:
        if isinstance(sub_res, dict):
            cls = sub_res.get("failure_classification")
            if cls and cls != "none":
                classification_counts[str(cls)] += 1
            fb = sub_res.get("feedback")
            if isinstance(fb, dict) and sub_res.get("status") in ("failed", "rejected", "error", "incomplete"):
                brain_feedback.append(fb)

    raw_zap = zap_result.get("findings") if isinstance(zap_result, dict) else []
    zap_findings_list: List[Dict[str, Any]] = (
        [f for f in raw_zap if isinstance(f, dict)] if isinstance(raw_zap, list) else []
    )
    site_wide_findings = [f for f in zap_findings_list if f.get("scope") == "site_wide"]
    page_specific_findings = [f for f in zap_findings_list if f.get("scope") != "site_wide"]

    disc = discovery_result or {}
    discovered_pages = list(disc.get("discovered_pages") or [])
    navigation_edges = list(disc.get("navigation_edges") or [])
    page_matrix = _build_page_matrix(discovered_pages, playwright_results, perf_all, zap_findings_list)

    hitl_list: List[Dict[str, Any]] = [
        h for h in (hitl_events or [])
        if isinstance(h, dict)
    ]

    # Determine overall report completeness honestly
    incomplete_engines = [
        e for e in (engine_executions or [])
        if isinstance(e, dict) and e.get("status") in ("incomplete", "error")
    ]
    completeness_status = "incomplete" if incomplete_engines else "complete"

    report_json = {
        "run_id": effective_run_id,
        "completeness_status": completeness_status,
        "summary": {
            "total_execution_time_seconds": execution_time_seconds,
            "accuracy_percentage": accuracy_percentage,
            "total_tests_run": total_tests_run,
            "total_tests_passed": total_tests_passed,
            "total_tests_failed": total_tests_failed,
            "total_tests_blocked": total_tests_blocked,
            "total_tests_skipped": total_tests_skipped,
            "playwright_tests_run": pw_run,
            "playwright_tests_passed": pw_passed,
            "playwright_tests_failed": pw_failed,
            "playwright_tests_blocked": pw_blocked,
            "playwright_tests_skipped": pw_skipped,
            "excluded_tests_count": len(excluded_list),
            "api_tests_run": api_run,
            "api_tests_passed": api_passed,
            "api_tests_failed": api_failed,
            "pages_discovered_count": len(discovered_pages),
            "navigation_edges_count": len(navigation_edges),
            "k6_status": k6_result.get("status"),
            "k6_engine_mode": k6_result.get("engine_mode"),
            "k6_avg_response_time": k6_result.get("avg_response_time"),
            "k6_p95_response_time": k6_result.get("p95_response_time"),
            "zap_status": zap_result.get("status"),
            "zap_engine_mode": zap_result.get("engine_mode"),
            "zap_findings_count": len(zap_findings_list),
            "hitl_interventions_count": len(hitl_list),
            "failure_classification_counts": dict(classification_counts),
        },
        "website_intelligence": {
            "start_url": disc.get("start_url"),
            "origin": disc.get("origin"),
            "navigation_edges": navigation_edges,
            "pages": page_matrix,
        },
        "engine_executions": engine_executions or [],
        "details": {
            "playwright": playwright_results,
            "api": api_summary,
            "k6": k6_result,
            "k6_runs": perf_all,
            "zap": zap_result,
            "site_wide_security_findings": site_wide_findings,
            "page_specific_security_findings": page_specific_findings,
            "security_scan_limitations": zap_result.get("scan_limitations", []),
            "excluded_tests": excluded_list,
            "hitl_events": hitl_list,
            "brain_feedback": brain_feedback,
        },
    }

    json_art: StoredArtifact = store.save_json(
        effective_run_id, "report.json", report_json, kind="report_json"
    )

    k6_avg = report_json["summary"]["k6_avg_response_time"]
    k6_avg_str = f"{k6_avg:.2f} ms" if isinstance(k6_avg, (int, float)) else "N/A"
    k6_p95 = report_json["summary"]["k6_p95_response_time"]
    k6_p95_str = f"{k6_p95:.2f} ms" if isinstance(k6_p95, (int, float)) else "N/A"

    engine_rows = "".join(
        f"<tr><td><code>{_safe(e.get('engine_key'))}</code></td><td>{_safe(e.get('engine_mode'))}</td>"
        f"<td><strong>{_safe(str(e.get('status', '')).upper())}</strong></td><td>{_safe(e.get('error_message') or 'OK')}</td></tr>"
        for e in (engine_executions or [])
        if isinstance(e, dict)
    )

    page_rows = "".join(
        f"<tr><td><code>{_safe(pg.get('path'))}</code><br><small>{_safe(pg.get('title'))}</small></td>"
        f"<td>HTTP {_safe(pg.get('status_code') or 'N/A')}<br><small>{_safe(pg.get('load_time_ms') or 0)} ms</small></td>"
        f"<td>In: {len(pg.get('incoming_links', []))} | Out: {len(pg.get('outgoing_links', []))}</td>"
        f"<td>{_safe(', '.join(f'{b}:{len(items)}' for b, items in (pg.get('browser_results') or {}).items()) or 'N/A')}</td>"
        f"<td>{len(pg.get('security_findings') or [])} page issues</td></tr>"
        for pg in page_matrix
    )

    def _pw_badge_class(st_val: Any) -> str:
        st_low = str(st_val or "").strip().lower()
        if st_low == "passed":
            return "badge-pass"
        if st_low == "blocked":
            return "badge-blocked"
        if st_low == "skipped":
            return "badge-skipped"
        return "badge-fail"

    pw_rows = "".join(
        f"<tr><td><strong>{_safe(r.get('name') or r.get('test_id'))}</strong><br><code>{_safe(r.get('test_id'))}</code> "
        f"<small>[{_safe(r.get('browser', 'chromium'))}]</small></td>"
        f"<td><span class='badge {_pw_badge_class(r.get('status'))}'>{_safe(str(r.get('status', '')).upper())}</span>"
        f"<br><small>{_safe(r.get('failure_classification') or 'none')}</small></td>"
        f"<td>{len(r.get('steps', []))} steps</td><td>{_safe(r.get('error') or 'None')}</td></tr>"
        for r in playwright_results
        if isinstance(r, dict)
    )

    api_rows = "".join(
        f"<tr><td><strong>{_safe(a.get('test_id'))}</strong></td><td><code>{_safe(a.get('method', 'GET'))}</code></td>"
        f"<td><span class='badge {'badge-pass' if a.get('status') == 'passed' else 'badge-fail'}'>{_safe(str(a.get('status', '')).upper())} ({_safe(a.get('status_code', 0))})</span></td>"
        f"<td>{_safe(a.get('response_time_ms', 0.0))} ms</td><td><code>{_safe(a.get('url'))}</code></td></tr>"
        for a in api_results_list
    )

    zap_rows = "".join(
        f"<tr><td><span class='badge {'risk-high' if f_item.get('risk_level') == 'High' else ('risk-medium' if f_item.get('risk_level') == 'Medium' else 'risk-low')}'>{_safe(f_item.get('risk_level', 'Info'))}</span>"
        f"<br><small>{_safe(f_item.get('scope', 'page_specific'))}</small></td>"
        f"<td>{_safe(f_item.get('description'))} <code>{_safe(f_item.get('cwe_id'))}</code><br><small>{_safe(f_item.get('remediation'))}</small></td>"
        f"<td><code>{_safe(f_item.get('affected_url'))}</code></td></tr>"
        for f_item in zap_findings_list
    )

    excl_rows = "".join(
        f"<tr><td><code>{_safe(ex.get('test_id'))}</code></td><td>{_safe(ex.get('title'))}</td>"
        f"<td>{_safe(ex.get('engine'))}</td><td>{_safe(ex.get('reason'))}</td></tr>"
        for ex in excluded_list
        if isinstance(ex, dict)
    )
    hitl_rows = "".join(
        f"<tr><td><code>{_safe(h.get('session_id'))}</code><br><small>{_safe(h.get('test_id'))} [{_safe(h.get('browser'))}]</small></td>"
        f"<td><code>{_safe(h.get('challenge_kind'))}</code><br><small>{_safe(h.get('page_url'))}</small></td>"
        f"<td><strong>{_safe(str(h.get('status', '')).upper())}</strong></td>"
        f"<td>Verified: {bool(h.get('verification_succeeded'))} | Resumed: {bool(h.get('resumed'))}</td></tr>"
        for h in hitl_list
    )

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Perigee Execution Report - {_safe(effective_run_id)}</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0f172a; color: #f8fafc; margin: 0; padding: 32px; }}
        .container {{ max-width: 1180px; margin: 0 auto; }}
        h1, h2 {{ color: #38bdf8; border-bottom: 1px solid #334155; padding-bottom: 8px; }}
        .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-bottom: 24px; }}
        .card {{ background: #1e293b; border-radius: 10px; padding: 14px; border-left: 4px solid #38bdf8; }}
        .card .title {{ font-size: 11px; text-transform: uppercase; color: #94a3b8; }}
        .card .val {{ font-size: 20px; font-weight: bold; margin-top: 4px; }}
        table {{ width: 100%; border-collapse: collapse; background: #1e293b; border-radius: 10px; overflow: hidden; margin-bottom: 24px; }}
        th, td {{ text-align: left; padding: 10px 12px; border-bottom: 1px solid #334155; font-size: 13px; vertical-align: top; }}
        th {{ background: #334155; color: #e2e8f0; }}
        .badge {{ padding: 3px 8px; border-radius: 9999px; font-size: 11px; font-weight: bold; display: inline-block; }}
        .badge-pass {{ background: #065f46; color: #34d399; }}
        .badge-fail {{ background: #991b1b; color: #f87171; }}
        .badge-blocked {{ background: #92400e; color: #fbbf24; }}
        .badge-skipped {{ background: #334155; color: #cbd5e1; }}
        .risk-high {{ background: #991b1b; color: #f87171; }}
        .risk-medium {{ background: #92400e; color: #fbbf24; }}
        .risk-low {{ background: #1e3a8a; color: #60a5fa; }}
        code {{ background: #334155; padding: 2px 5px; border-radius: 4px; font-family: monospace; }}
    </style>
</head>
<body>
    <div class="container">
        <h1>Perigee &mdash; Consolidated Execution Report (<code>{_safe(effective_run_id)}</code>)</h1>
        <p>Completeness: <strong>{_safe(completeness_status.upper())}</strong> | Pages Discovered: <strong>{len(discovered_pages)}</strong> | Navigation Links: <strong>{len(navigation_edges)}</strong></p>
        <div class="grid">
            <div class="card"><div class="title">Duration</div><div class="val">{execution_time_seconds:.2f}s</div></div>
            <div class="card"><div class="title">Overall Accuracy</div><div class="val">{accuracy_percentage:.1f}%</div></div>
            <div class="card"><div class="title">UI Tests</div><div class="val">{pw_passed}/{pw_run}</div></div>
            <div class="card"><div class="title">Blocked / Skipped</div><div class="val">{pw_blocked} / {pw_skipped}</div></div>
            <div class="card"><div class="title">API Tests</div><div class="val">{api_passed}/{api_run}</div></div>
            <div class="card"><div class="title">k6 Avg / p95</div><div class="val">{_safe(k6_avg_str)} / {_safe(k6_p95_str)}</div></div>
            <div class="card"><div class="title">Security Issues</div><div class="val">{len(zap_findings_list)}</div></div>
        </div>
        <h2>Engine Execution Status</h2>
        <table><thead><tr><th>Engine</th><th>Mode</th><th>Status</th><th>Notes</th></tr></thead>
        <tbody>{engine_rows or "<tr><td colspan='4'>Direct execution</td></tr>"}</tbody></table>
        <h2>Website Discovery &amp; Per-Page Intelligence</h2>
        <table><thead><tr><th>Page</th><th>HTTP &amp; Load</th><th>Links</th><th>Browser Coverage</th><th>Page Security</th></tr></thead>
        <tbody>{page_rows or "<tr><td colspan='5'>No pages recorded</td></tr>"}</tbody></table>
        <h2>Playwright Test Matrix</h2>
        <table><thead><tr><th>Test Case</th><th>Status</th><th>Steps</th><th>Error / Notes</th></tr></thead>
        <tbody>{pw_rows or "<tr><td colspan='4'>No Playwright tests recorded</td></tr>"}</tbody></table>
        <h2>REST API Test Results</h2>
        <table><thead><tr><th>Test ID</th><th>Method</th><th>Status</th><th>Latency</th><th>URL</th></tr></thead>
        <tbody>{api_rows or "<tr><td colspan='5'>No REST API tests recorded</td></tr>"}</tbody></table>
        <h2>Security Findings &amp; Remediation</h2>
        <table><thead><tr><th>Severity &amp; Scope</th><th>Finding &amp; Remediation</th><th>URL</th></tr></thead>
        <tbody>{zap_rows or "<tr><td colspan='3'>No security findings detected</td></tr>"}</tbody></table>
        <h2>Excluded Non-UI Tests</h2>
        <table><thead><tr><th>Test ID</th><th>Title</th><th>Engine</th><th>Reason</th></tr></thead>
        <tbody>{excl_rows or "<tr><td colspan='4'>None</td></tr>"}</tbody></table>
        <h2>Human-in-the-Loop (HITL) Verification Events</h2>
        <table><thead><tr><th>Session &amp; Test</th><th>Challenge &amp; Page</th><th>Status</th><th>Outcome</th></tr></thead>
        <tbody>{hitl_rows or "<tr><td colspan='4'>No manual verification required</td></tr>"}</tbody></table>
    </div>
</body>
</html>"""

    html_art: StoredArtifact = store.save_bytes(
        effective_run_id,
        "report.html",
        html_content.encode("utf-8"),
        kind="report_html",
        content_type="text/html; charset=utf-8",
    )

    pdf_art: Optional[StoredArtifact] = None
    pdf_error: Optional[str] = None
    try:
        from fpdf import FPDF

        class PDF(FPDF):
            def header(self) -> None:
                self.set_font("helvetica", "B", 15)
                self.cell(0, 9, "Perigee AI QA Platform - Consolidated Report", align="C", new_x="LMARGIN", new_y="NEXT")
                self.set_font("helvetica", "I", 9)
                self.cell(0, 5, "Discovery + Multi-Browser UI + API + k6 Performance + Security", align="C", new_x="LMARGIN", new_y="NEXT")
                self.ln(4)

            def footer(self) -> None:
                self.set_y(-15)
                self.set_font("helvetica", "I", 8)
                self.cell(0, 10, f"Page {self.page_no()}", align="C", new_x="RIGHT", new_y="TOP")

        pdf = PDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()
        pdf.set_font("helvetica", "B", 12)
        pdf.cell(0, 8, "1. Execution Summary", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("helvetica", "", 10)
        summary_lines = [
            f"Run ID: {effective_run_id} | Completeness: {completeness_status.upper()}",
            f"Overall Test Accuracy: {accuracy_percentage:.1f}% ({total_tests_passed} / {total_tests_run} Passed)",
            f"Total Execution Time: {execution_time_seconds:.2f} seconds",
            f"Website Pages Discovered: {len(discovered_pages)} (Navigation Edges: {len(navigation_edges)})",
            f"Playwright UI Tests: {pw_passed} / {pw_run} Passed, {pw_failed} Failed, {pw_blocked} Blocked, {pw_skipped} Skipped (Excluded non-UI: {len(excluded_list)})",
            f"REST API Tests: {api_passed} / {api_run} Passed",
            f"k6 Performance: avg={k6_avg_str}, p95={k6_p95_str} (Status: {k6_result.get('status')}, Mode: {k6_result.get('engine_mode')})",
            f"Security Findings: {len(zap_findings_list)} total ({len(site_wide_findings)} site-wide, {len(page_specific_findings)} page-specific) [{zap_result.get('engine_mode')}]",
        ]
        if classification_counts:
            summary_lines.append("Failure Classifications: " + ", ".join(f"{k}: {v}" for k, v in classification_counts.items()))
        for line in summary_lines:
            pdf.multi_cell(0, 6, _pdf_safe(line), new_x="LMARGIN", new_y="NEXT", wrapmode="CHAR")

        if page_matrix:
            pdf.ln(3)
            pdf.set_font("helvetica", "B", 12)
            pdf.cell(0, 8, "2. Discovered Pages Breakdown", new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("helvetica", "", 9)
            for pg in page_matrix[:40]:
                pdf.multi_cell(
                    0,
                    5,
                    _pdf_safe(
                        f"- {pg.get('path')} ({pg.get('url')}) | HTTP {pg.get('status_code')} | "
                        f"Load {pg.get('load_time_ms')}ms | In={len(pg.get('incoming_links', []))} Out={len(pg.get('outgoing_links', []))}"
                    ),
                    new_x="LMARGIN",
                    new_y="NEXT",
                    wrapmode="CHAR",
                )

        pdf.ln(3)
        pdf.set_font("helvetica", "B", 12)
        pdf.cell(0, 8, "3. Playwright Test Details", new_x="LMARGIN", new_y="NEXT")
        for pw in playwright_results:
            if not isinstance(pw, dict):
                continue
            tid = pw.get("test_id") or pw.get("id") or "Unknown"
            name = pw.get("name", tid)
            status = str(pw.get("status", "Unknown")).upper()
            fcls = pw.get("failure_classification", "none")
            browser_n = pw.get("browser", "chromium")
            error = pw.get("error", "")
            pdf.set_font("helvetica", "B", 9)
            pdf.multi_cell(
                0,
                5,
                _pdf_safe(f"{name} ({tid}) [{browser_n}] | {status} [{fcls}]"),
                new_x="LMARGIN",
                new_y="NEXT",
                wrapmode="CHAR",
            )
            if error:
                pdf.set_font("helvetica", "", 8)
                pdf.multi_cell(0, 5, _pdf_safe(f"Error: {error}"), new_x="LMARGIN", new_y="NEXT", wrapmode="CHAR")

        if zap_findings_list:
            pdf.ln(3)
            pdf.set_font("helvetica", "B", 12)
            pdf.cell(0, 8, "4. Security Findings", new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("helvetica", "", 9)
            for zf in zap_findings_list:
                pdf.multi_cell(
                    0,
                    5,
                    _pdf_safe(
                        f"- [{zf.get('risk_level', 'Info')}/{zf.get('scope', 'page')}] {zf.get('description', '')} ({zf.get('affected_url', '')})"
                    ),
                    new_x="LMARGIN",
                    new_y="NEXT",
                    wrapmode="CHAR",
                )

        if hitl_list:
            pdf.ln(3)
            pdf.set_font("helvetica", "B", 12)
            pdf.cell(0, 8, "5. HITL Authentication Events", new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("helvetica", "", 9)
            for h_ev in hitl_list:
                pdf.multi_cell(
                    0,
                    5,
                    _pdf_safe(
                        f"- {h_ev.get('test_id')} [{h_ev.get('browser')}] ({h_ev.get('challenge_kind')} at {h_ev.get('page_url')}): "
                        f"occurred={h_ev.get('occurred')}, verified={h_ev.get('verification_succeeded')}, resumed={h_ev.get('resumed')}"
                    ),
                    new_x="LMARGIN",
                    new_y="NEXT",
                    wrapmode="CHAR",
                )

        pdf_bytes = bytes(pdf.output())
        pdf_art = store.save_bytes(
            effective_run_id,
            "report.pdf",
            pdf_bytes,
            kind="report_pdf",
            content_type="application/pdf",
        )
    except Exception as exc:
        pdf_error = str(exc)

    # Also write legacy top-level report_<epoch>.{json,html,pdf} alias so existing `/report/latest` continues working seamlessly
    ts_name = str(int(time.time()))
    os.makedirs(output_dir, exist_ok=True)
    for ext, raw_bytes in [
        ("json", store.read_bytes(json_art.relative_key)),
        ("html", store.read_bytes(html_art.relative_key)),
        *([("pdf", store.read_bytes(pdf_art.relative_key))] if pdf_art else []),
    ]:
        alias_path = os.path.join(output_dir, f"report_{ts_name}.{ext}")
        with open(alias_path, "wb") as f:
            f.write(raw_bytes)

    return {
        "json_report": json_art.public_url,
        "html_report": html_art.public_url,
        "pdf_report": pdf_art.public_url if pdf_art else None,
        "pdf_error": pdf_error,
        "completeness_status": completeness_status,
        "artifacts": [a for a in (json_art, html_art, pdf_art) if a is not None],
        "data": report_json,
    }
