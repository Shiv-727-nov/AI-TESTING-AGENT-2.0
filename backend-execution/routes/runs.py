"""Asynchronous Execution Run Lifecycle Routes (Queue, Status, Cancel, Retry, Report)."""

from __future__ import annotations

import json
import time
import uuid
from typing import Any, Dict, Optional

from fastapi import APIRouter, Header, HTTPException, Response, status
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


@router.get("/{run_id}")
def get_execution_run(run_id: str) -> Dict[str, Any]:
    init_db()
    summary = repository.get_run_summary(run_id)
    if summary is None:
        raise HTTPException(status_code=404, detail=f"Run {run_id!r} not found.")
    return summary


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
