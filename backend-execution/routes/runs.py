"""Asynchronous Execution Run Lifecycle Routes (Queue, Status, Cancel, Retry, Report)."""

from __future__ import annotations

import json
import time
import uuid
from typing import Any, Dict, Optional

from fastapi import APIRouter, Header, HTTPException, Query, Response, status
from pydantic import Field

from core.settings import get_settings
from db import repository
from db.session import init_db
from hitl.transport import (
    extract_capability_token,
    generate_capability_token,
    get_hitl_transport,
    hash_capability_token,
    verify_capability_token,
)
from orchestration.worker import get_worker_pool
from routes.execute import FullExecutionRequest
from storage.evidence_store import get_evidence_store
from utils.feedback_loop import (
    build_feedback_bundle,
    compare_execution_runs,
    normalize_selection_mode,
)

router = APIRouter(prefix="/runs", tags=["runs"])


class AsyncRunRequest(FullExecutionRequest):
    idempotency_key: Optional[str] = Field(default=None, max_length=128)
    browsers: Optional[list[str]] = None
    discovery_enabled: bool = True
    max_crawl_pages: int = Field(default=8, ge=1, le=50)
    verify_tls: Optional[bool] = None
    hitl_enabled: Optional[bool] = True
    hitl_timeout_seconds: Optional[int] = Field(default=None, ge=5, le=3600)
    max_retries: Optional[int] = Field(default=None, ge=0, le=5)
    parent_run_id: Optional[str] = Field(default=None, max_length=128)
    baseline_run_id: Optional[str] = Field(default=None, max_length=128)
    iteration_no: Optional[int] = Field(default=None, ge=1, le=1000)
    suite_version_no: Optional[int] = Field(default=None, ge=1)
    selection_mode: Optional[str] = Field(default=None, max_length=32)


@router.post("", status_code=status.HTTP_202_ACCEPTED)
@router.post("/", status_code=status.HTTP_202_ACCEPTED)
def create_async_run(request: AsyncRunRequest, response: Response) -> Dict[str, Any]:
    """Schedule an asynchronous test execution run backed by persistent DB & worker queue."""
    init_db()
    settings = get_settings()
    run_id = request.run_id or f"run_{int(time.time())}_{uuid.uuid4().hex[:6]}"
    payload = request.model_dump(mode="json")

    from utils.playwright_runner import resolve_browser_selection

    try:
        selected_browsers = resolve_browser_selection(browsers=request.browsers, browser=request.browser)
    except ValueError as val_err:
        raise HTTPException(status_code=422, detail=str(val_err))

    hitl_token = generate_capability_token()
    token_hash = hash_capability_token(hitl_token)

    try:
        rec, created_new = repository.create_run(
            run_id=run_id,
            app_url=request.app_url,
            payload=payload,
            browsers=selected_browsers,
            safety=payload.get("safety") or {},
            idempotency_key=request.idempotency_key,
            max_retries=request.max_retries if request.max_retries is not None else settings.max_job_retries,
            initial_status="queued",
            hitl_capability_hash=token_hash,
        )
    except repository.DuplicateRunError as dup_err:
        raise HTTPException(status_code=409, detail=str(dup_err))

    if settings.start_embedded_worker:
        get_worker_pool().start()

    if not created_new:
        response.status_code = status.HTTP_200_OK

    result_payload: Dict[str, Any] = {
        "run_id": rec.run_id,
        "status": rec.status,
        "stage": rec.stage,
        "deduplicated": not created_new,
        "status_url": f"/runs/{rec.run_id}",
        "report_url": f"/runs/{rec.run_id}/report",
    }
    if created_new:
        result_payload["hitl_access_token"] = hitl_token
    return result_payload


@router.get("")
@router.get("/")
def list_execution_runs(limit: int = 50, offset: int = 0) -> Dict[str, Any]:
    init_db()
    return {"runs": repository.list_runs(limit=limit, offset=offset)}


def _load_persisted_report(run_id: str, summary: Dict[str, Any]) -> Dict[str, Any]:
    report_meta = summary.get("report")
    if not report_meta:
        raise HTTPException(
            status_code=409,
            detail=f"Report not yet available for run {run_id!r} (status={summary['status']}).",
        )
    store = get_evidence_store()
    rel_key = f"runs/{run_id}/report.json"
    if not store.exists(rel_key):
        raise HTTPException(
            status_code=404,
            detail=f"Persisted report artifact for run {run_id!r} is missing from EvidenceStore.",
        )
    return json.loads(store.read_bytes(rel_key).decode("utf-8"))


@router.get("/compare")
def compare_runs_endpoint(
    before: str = Query(..., min_length=1, max_length=128),
    after: str = Query(..., min_length=1, max_length=128),
) -> Dict[str, Any]:
    """Compare two completed execution runs across Playwright, API, k6, and Security."""
    init_db()
    before_summary = repository.get_run_summary(before)
    if before_summary is None:
        raise HTTPException(status_code=404, detail=f"Before run {before!r} not found.")
    after_summary = repository.get_run_summary(after)
    if after_summary is None:
        raise HTTPException(status_code=404, detail=f"After run {after!r} not found.")
    before_report = _load_persisted_report(before, before_summary)
    after_report = _load_persisted_report(after, after_summary)
    return compare_execution_runs(
        before_summary=before_summary,
        before_report=before_report,
        after_summary=after_summary,
        after_report=after_report,
    )


@router.get("/{run_id}/feedback-bundle")
def get_execution_run_feedback_bundle(
    run_id: str,
    selection: str = Query(default="failed", description="One of: failed, passed, all"),
) -> Dict[str, Any]:
    """Package a redacted feedback bundle for Phase 1 test generation."""
    init_db()
    try:
        selection_mode = normalize_selection_mode(selection)
    except ValueError as val_err:
        raise HTTPException(status_code=422, detail=str(val_err))

    summary = repository.get_run_summary(run_id)
    if summary is None:
        raise HTTPException(status_code=404, detail=f"Run {run_id!r} not found.")
    report_data = _load_persisted_report(run_id, summary)
    requested_payload = repository.get_run_requested_payload(run_id)
    return build_feedback_bundle(
        run_summary=summary,
        report_data=report_data,
        requested_payload=requested_payload,
        selection=selection_mode,
    )


@router.get("/{run_id}")
def get_execution_run(run_id: str) -> Dict[str, Any]:
    init_db()
    summary = repository.get_run_summary(run_id)
    if summary is None:
        raise HTTPException(status_code=404, detail=f"Run {run_id!r} not found.")
    from hitl.manager import get_hitl_manager

    live_meta = get_hitl_manager().get_live_run_frame_meta(run_id)
    if live_meta is not None:
        summary["live_frame"] = live_meta
    return summary


@router.get("/{run_id}/live-frame")
def get_execution_run_live_frame(run_id: str) -> Response:
    """Return the latest non-auth live Playwright viewport frame for an active run."""
    init_db()
    summary = repository.get_run_summary(run_id)
    if summary is None:
        raise HTTPException(status_code=404, detail=f"Run {run_id!r} not found.")
    from hitl.manager import get_hitl_manager

    frame = get_hitl_manager().get_live_run_frame(run_id)
    if frame is None or not frame.get("image_bytes"):
        return Response(
            status_code=status.HTTP_204_NO_CONTENT,
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )
    return Response(
        content=frame["image_bytes"],
        media_type=str(frame.get("content_type") or "image/jpeg"),
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate",
            "X-Frame-Seq": str(frame.get("seq") or 0),
            "X-Test-Id": str(frame.get("test_id") or ""),
            "X-Step": str(frame.get("step") or ""),
            "X-Page-Url": str(frame.get("page_url") or ""),
            "X-Browser": str(frame.get("browser") or ""),
        },
    )


@router.get("/{run_id}/report")
def get_execution_run_report(run_id: str) -> Dict[str, Any]:
    init_db()
    summary = repository.get_run_summary(run_id)
    if summary is None:
        raise HTTPException(status_code=404, detail=f"Run {run_id!r} not found.")
    report_meta = summary.get("report")
    if not report_meta:
        raise HTTPException(status_code=409, detail=f"Report not yet available (run status={summary['status']}).")
    store = get_evidence_store()
    rel_key = f"runs/{run_id}/report.json"
    if not store.exists(rel_key):
        raise HTTPException(status_code=404, detail="Persisted report artifact is missing from EvidenceStore.")
    return json.loads(store.read_bytes(rel_key).decode("utf-8"))


@router.post("/{run_id}/cancel")
def cancel_execution_run(run_id: str) -> Dict[str, Any]:
    init_db()
    rec = repository.request_cancel(run_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Run {run_id!r} not found.")
    return {"run_id": rec.run_id, "status": rec.status, "cancel_requested": rec.cancel_requested}


@router.post("/{run_id}/retry")
def retry_execution_run(run_id: str) -> Dict[str, Any]:
    init_db()
    settings = get_settings()
    rec = repository.retry_run(run_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Run {run_id!r} not found.")
    if settings.start_embedded_worker:
        get_worker_pool().start()
    return {"run_id": rec.run_id, "status": rec.status, "stage": rec.stage}


@router.get("/{run_id}/hitl")
def get_run_hitl_sessions(
    run_id: str,
    x_hitl_token: Optional[str] = Header(default=None, alias="X-HITL-Token"),
    authorization: Optional[str] = Header(default=None, alias="Authorization"),
) -> Dict[str, Any]:
    init_db()
    # The token is checked before anything about the run is revealed: a
    # missing run and a wrong token answer the same 403, so this endpoint is
    # not an oracle for which run IDs exist.
    presented = extract_capability_token(header_token=x_hitl_token, authorization=authorization)
    if not presented:
        raise HTTPException(status_code=401, detail="Missing HITL capability token.")
    expected_hash = repository.get_run_hitl_capability_hash(run_id)
    if not verify_capability_token(presented, expected_hash):
        raise HTTPException(status_code=403, detail="Invalid HITL capability token for run.")

    from hitl.manager import get_hitl_manager

    merged: Dict[str, Dict[str, Any]] = {}
    for s_dict in get_hitl_transport().list_sessions(run_id=run_id):
        merged[s_dict["session_id"]] = s_dict
    for s in get_hitl_manager().list_sessions(run_id=run_id):
        merged.setdefault(s.session_id, s.to_public_dict())
    for db_row in repository.list_hitl_sessions_db(run_id):
        merged.setdefault(db_row["session_id"], db_row)
    return {"run_id": run_id, "sessions": list(merged.values())}
