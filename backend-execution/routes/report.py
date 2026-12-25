"""Report Retrieval Routes with Path Traversal Protection and EvidenceStore Support."""

import json
import os
from typing import Any, Dict, List

from fastapi import APIRouter, HTTPException

from core.security import is_safe_report_filename, safe_join_within_base
from core.settings import get_settings

router = APIRouter(prefix="/report", tags=["report"])


def _evidence_dir() -> str:
    return get_settings().evidence_root


def _discover_json_reports(ev_dir: str) -> List[Dict[str, str]]:
    if not os.path.exists(ev_dir):
        return []
    entries: List[tuple[float, Dict[str, str]]] = []

    # 1. Run-scoped persistent reports (`runs/<run_id>/report.json`)
    runs_dir = os.path.join(ev_dir, "runs")
    if os.path.isdir(runs_dir):
        for entry in os.scandir(runs_dir):
            if not entry.is_dir():
                continue
            rpt = os.path.join(entry.path, "report.json")
            if os.path.isfile(rpt):
                mtime = os.path.getmtime(rpt)
                rel = f"runs/{entry.name}/report"
                entries.append((
                    mtime,
                    {
                        "filename": f"{entry.name}.json",
                        "run_id": entry.name,
                        "url": f"/evidence/{rel}.json",
                        "html_url": f"/evidence/{rel}.html",
                        "pdf_url": f"/evidence/{rel}.pdf",
                    },
                ))

    # 2. Legacy top-level report_*.json aliases
    for f in os.listdir(ev_dir):
        if f.startswith("report_") and f.endswith(".json"):
            fp = os.path.join(ev_dir, f)
            if os.path.isfile(fp):
                entries.append((
                    os.path.getmtime(fp),
                    {
                        "filename": f,
                        "url": f"/evidence/{f}",
                        "html_url": f"/evidence/{f.replace('.json', '.html')}",
                        "pdf_url": f"/evidence/{f.replace('.json', '.pdf')}",
                    },
                ))

    entries.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in entries]


@router.get("/")
def list_reports() -> Dict[str, Any]:
    """List generated JSON reports in persistent evidence directory."""
    return {"reports": _discover_json_reports(_evidence_dir())}


@router.get("/latest")
def get_latest_report() -> Dict[str, Any]:
    """Return the content of the most recently generated report."""
    ev_dir = _evidence_dir()
    if not os.path.exists(ev_dir):
        raise HTTPException(status_code=404, detail="No evidence directory found")

    reports = _discover_json_reports(ev_dir)
    if not reports:
        raise HTTPException(status_code=404, detail="No reports found")

    latest = reports[0]
    rel_parts = latest["url"].replace("/evidence/", "", 1).split("/")
    file_path = safe_join_within_base(ev_dir, *rel_parts)
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    return {
        "filename": latest["filename"],
        "run_id": latest.get("run_id"),
        "json_url": latest["url"],
        "html_url": latest["html_url"],
        "pdf_url": latest["pdf_url"],
        "data": data,
    }


@router.get("/{filename}")
def get_report_by_filename(filename: str) -> Dict[str, Any]:
    """Return JSON content of a specific report with strict path traversal protection."""
    clean_name = filename if filename.endswith(".json") else f"{filename}.json"
    if not is_safe_report_filename(clean_name):
        raise HTTPException(status_code=400, detail="Invalid report filename.")

    ev_dir = _evidence_dir()
    try:
        candidate = safe_join_within_base(ev_dir, clean_name)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid report path.")

    if not os.path.isfile(candidate):
        # Also allow looking up `<run_id>.json` -> `runs/<run_id>/report.json`
        run_id = clean_name[:-5]
        try:
            run_candidate = safe_join_within_base(ev_dir, "runs", run_id, "report.json")
            if os.path.isfile(run_candidate):
                candidate = run_candidate
        except ValueError:
            pass

    if not os.path.isfile(candidate):
        raise HTTPException(status_code=404, detail="Report file not found")

    with open(candidate, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {"filename": clean_name, "data": data}
