"""Transactional persistence repository for runs, pages, engines, findings, and evidence."""

from __future__ import annotations

import threading
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from sqlalchemy import and_, or_, select, update

from core.logging_config import get_logger
from db.models import (
    DiscoveredPageRecord,
    EngineExecutionRecord,
    EvidenceArtifactRecord,
    ExecutionRunRecord,
    HitlSessionRecord,
    PerformanceMetricRecord,
    ReportRecord,
    SecurityFindingRecord,
    TargetSiteRecord,
    TestResultRecord,
)
from db.session import get_db_session
from storage.evidence_store import StoredArtifact
from utils.feedback_loop import extract_lineage

logger = get_logger("repository")


class DuplicateRunError(ValueError):
    """Raised when an explicit run_id collides with an existing ExecutionRunRecord."""



#: Statuses in which a run is held by a worker.
_ACTIVE_STATUSES = ("running", "discovering", "reporting", "awaiting_human")

def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _normalize_origin(app_url: str) -> str:
    raw = str(app_url or "").strip()
    if not raw.startswith(("http://", "https://")):
        raw = f"http://{raw}" if ("localhost" in raw or "127.0.0.1" in raw) else f"https://{raw}"
    p = urlparse(raw)
    return f"{p.scheme.lower()}://{p.netloc.lower()}"


def create_run(
    *,
    run_id: str,
    app_url: str,
    payload: Dict[str, Any],
    browsers: Optional[List[str]] = None,
    safety: Optional[Dict[str, Any]] = None,
    idempotency_key: Optional[str] = None,
    max_retries: int = 2,
    initial_status: str = "queued",
    hitl_capability_hash: Optional[str] = None,
) -> Tuple[ExecutionRunRecord, bool]:
    """Create a run atomically, returning (record, created_new) with idempotency deduplication."""
    origin = _normalize_origin(app_url)
    with get_db_session() as db:
        if idempotency_key:
            existing = db.execute(
                select(ExecutionRunRecord).where(ExecutionRunRecord.idempotency_key == idempotency_key)
            ).scalar_one_or_none()
            if existing is not None:
                return existing, False

        if db.get(ExecutionRunRecord, run_id) is not None:
            raise DuplicateRunError(f"Execution run_id {run_id!r} already exists.")

        target = db.execute(
            select(TargetSiteRecord).where(TargetSiteRecord.normalized_origin == origin)
        ).scalar_one_or_none()
        if target is None:
            target = TargetSiteRecord(
                id=f"tgt_{uuid.uuid4().hex[:12]}",
                normalized_origin=origin,
                base_url=app_url.strip(),
            )
            db.add(target)
            db.flush()

        run = ExecutionRunRecord(
            run_id=run_id,
            target_id=target.id,
            app_url=app_url.strip(),
            idempotency_key=idempotency_key,
            status=initial_status,
            stage=initial_status,
            requested_payload_json=payload,
            browsers_json=browsers or ["chromium"],
            safety_json=safety or {},
            max_retries=max_retries,
            hitl_capability_hash=hitl_capability_hash,
            # No expiry while the run is queued or running: a pause can come at
            # any point in it. `_finish` starts the clock (R-R7).
            hitl_capability_expires_at=None,
        )
        db.add(run)
        db.flush()
        return run, True


_claim_lock = threading.Lock()


def claim_next_queued_run(worker_id: str, lease_seconds: int = 600) -> Optional[ExecutionRunRecord]:
    """Claim the oldest queued run atomically across threads and containers via CAS update."""
    with _claim_lock:
        for _ in range(3):
            now = _utcnow()
            lease_until = now + timedelta(seconds=lease_seconds)
            with get_db_session() as db:
                stmt = (
                    select(ExecutionRunRecord)
                    .where(
                        and_(
                            ExecutionRunRecord.status == "queued",
                            ExecutionRunRecord.cancel_requested.is_(False),
                        )
                    )
                    .order_by(ExecutionRunRecord.created_at.asc())
                    .limit(1)
                )
                if db.bind is not None and db.bind.dialect.name == "postgresql":
                    stmt = stmt.with_for_update(skip_locked=True)

                candidate = db.execute(stmt).scalar_one_or_none()
                if candidate is None:
                    return None

                upd = db.execute(
                    update(ExecutionRunRecord)
                    .where(
                        and_(
                            ExecutionRunRecord.run_id == candidate.run_id,
                            ExecutionRunRecord.status == "queued",
                        )
                    )
                    .values(
                        status="running",
                        stage="claiming",
                        worker_id=worker_id,
                        attempt_count=candidate.attempt_count + 1,
                        heartbeat_at=now,
                        lease_expires_at=lease_until,
                        started_at=candidate.started_at or now,
                    )
                )
                if upd.rowcount == 1:
                    db.expire(candidate)
                    return db.get(ExecutionRunRecord, candidate.run_id)
        return None


#: The worker executing on this thread, set by the worker pool around each run.
#: `update_run_stage` refuses to write for a worker that no longer owns the run.
_owner = threading.local()


def set_current_owner(worker_id: Optional[str]) -> None:
    _owner.worker_id = worker_id


def _current_owner() -> Optional[str]:
    return getattr(_owner, "worker_id", None)


def heartbeat(run_id: str, worker_id: str, lease_seconds: int = 600) -> bool:
    """Extend this worker's lease on a run. False when it no longer owns it.

    Review item R-21: leases were only extended at stage boundaries, so one long
    stage (hundreds of browser tests) outlived its lease, and nothing ever
    recovered a run whose worker had died - recovery ran only at start-up.
    The worker now heartbeats while it runs, and recovery runs periodically,
    so a stale lease reliably means a dead worker.
    """
    now = _utcnow()
    with get_db_session() as db:
        result = db.execute(
            update(ExecutionRunRecord)
            .where(
                and_(
                    ExecutionRunRecord.run_id == run_id,
                    ExecutionRunRecord.worker_id == worker_id,
                    ExecutionRunRecord.status.in_(_ACTIVE_STATUSES),
                )
            )
            .values(heartbeat_at=now, lease_expires_at=now + timedelta(seconds=lease_seconds))
        )
        return result.rowcount == 1


def update_run_stage(
    run_id: str,
    *,
    status: Optional[str] = None,
    stage: Optional[str] = None,
    lease_seconds: int = 600,
    error_summary: Optional[str] = None,
    finished: bool = False,
) -> bool:
    """Update run stage/heartbeat and return False if cancellation was requested."""
    now = _utcnow()
    with get_db_session() as db:
        run = db.get(ExecutionRunRecord, run_id)
        if run is None:
            return False
        owner = _current_owner()
        if owner is not None and run.worker_id not in (None, owner):
            # The lease expired and another worker took the run over. Writing
            # here would interleave two executions' results in one record;
            # returning False stops this one, as a cancellation does.
            logger.warning(
                "worker no longer owns run; stopping",
                extra={"run_id": run_id, "extra_data": {"owner": run.worker_id, "me": owner}},
            )
            return False
        if status is not None:
            run.status = status
        if stage is not None:
            run.stage = stage
        run.heartbeat_at = now
        run.lease_expires_at = None if finished else (now + timedelta(seconds=lease_seconds))
        if error_summary is not None:
            run.error_summary = error_summary
        if finished:
            _finish(run, now)
        db.flush()
        return not run.cancel_requested


def request_cancel(run_id: str) -> Optional[ExecutionRunRecord]:
    from hitl.manager import get_hitl_manager
    from hitl.transport import get_hitl_transport

    get_hitl_manager().cancel_run_sessions(run_id)
    get_hitl_transport().cancel_run(run_id)
    with get_db_session() as db:
        run = db.get(ExecutionRunRecord, run_id)
        if run is None:
            return None
        run.cancel_requested = True
        if run.status in ("queued", "awaiting_human"):
            if run.status == "queued":
                run.status = "cancelled"
                run.stage = "cancelled"
                _finish(run, _utcnow())
        db.flush()
        return run


def retry_run(run_id: str) -> Optional[ExecutionRunRecord]:
    with get_db_session() as db:
        run = db.get(ExecutionRunRecord, run_id)
        if run is None:
            return None
        if run.status in ("running", "discovering", "reporting", "awaiting_human"):
            return run
        run.status = "queued"
        run.stage = "requeued"
        run.cancel_requested = False
        run.error_summary = ""
        run.finished_at = None
        run.hitl_capability_expires_at = None
        run.lease_expires_at = None
        db.flush()
        return run


def recover_stale_runs() -> Dict[str, int]:
    """Recover interrupted runs whose worker lease expired or server restarted mid-execution."""
    now = _utcnow()
    requeued = 0
    marked_interrupted = 0
    with get_db_session() as db:
        stale = db.execute(
            select(ExecutionRunRecord).where(
                and_(
                    ExecutionRunRecord.status.in_(_ACTIVE_STATUSES),
                    or_(
                        ExecutionRunRecord.lease_expires_at.is_(None),
                        ExecutionRunRecord.lease_expires_at < now,
                    ),
                )
            )
        ).scalars().all()
        for run in stale:
            # Close any orphaned awaiting_human / verified_resuming HITL sessions left behind by worker restart
            for hs in run.hitl_sessions:
                if hs.status in ("awaiting_human", "verified_resuming"):
                    hs.status = "interrupted"
                    hs.resumed = False
                    hs.error_message = "Worker restarted while awaiting manual verification."
                    hs.resolved_at = now
            try:
                from hitl.transport import get_hitl_transport

                get_hitl_transport().cleanup_run(run.run_id)
            except Exception:
                pass
            if run.cancel_requested:
                run.status = "cancelled"
                run.stage = "cancelled"
                _finish(run, now)
            elif run.attempt_count <= run.max_retries:
                run.status = "queued"
                run.stage = "recovered_requeued"
                run.worker_id = None
                run.lease_expires_at = None
                run.error_summary = "Recovered after worker interruption; re-queued."
                requeued += 1
            else:
                run.status = "interrupted"
                run.stage = "interrupted"
                _finish(run, now)
                run.error_summary = "Exceeded max_retries after worker interruption."
                marked_interrupted += 1
    return {"requeued": requeued, "interrupted": marked_interrupted}


def upsert_hitl_session(
    *,
    session_id: str,
    run_id: str,
    test_id: str,
    browser_engine: str,
    page_url: str,
    intended_url: str,
    challenge_kind: str,
    status: str,
    occurred: bool = True,
    verification_succeeded: bool = False,
    resumed: bool = False,
    challenge_transitions: int = 0,
    verification_signals: Optional[List[str]] = None,
    error_message: str = "",
    access_token_hash: Optional[str] = None,
    resolved: bool = False,
) -> None:
    now = _utcnow()
    with get_db_session() as db:
        run_rec = db.get(ExecutionRunRecord, run_id)
        if run_rec is None:
            return
        resolved_hash = access_token_hash or run_rec.hitl_capability_hash
        rec = db.get(HitlSessionRecord, session_id)
        if rec is None:
            rec = HitlSessionRecord(
                session_id=session_id,
                run_id=run_id,
                test_id=test_id,
                browser_engine=browser_engine,
                page_url=page_url[:1024],
                intended_url=intended_url[:1024],
                challenge_kind=challenge_kind,
                status=status,
                occurred=occurred,
                verification_succeeded=verification_succeeded,
                resumed=resumed,
                challenge_transitions=challenge_transitions,
                verification_signals_json=list(verification_signals or []),
                error_message=error_message,
                access_token_hash=resolved_hash,
                started_at=now,
                resolved_at=now if resolved else None,
            )
            db.add(rec)
        else:
            rec.page_url = page_url[:1024]
            rec.challenge_kind = challenge_kind
            rec.status = status
            rec.verification_succeeded = verification_succeeded
            rec.resumed = resumed
            rec.challenge_transitions = challenge_transitions
            rec.verification_signals_json = list(verification_signals or [])
            rec.error_message = error_message
            if resolved_hash and not rec.access_token_hash:
                rec.access_token_hash = resolved_hash
            if resolved:
                rec.resolved_at = now


def _as_aware(value: Optional[datetime]) -> Optional[datetime]:
    if value is not None and value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)  # SQLite drops the zone
    return value


def _finish(run: ExecutionRunRecord, now: datetime) -> None:
    """Mark the run finished, and start its HITL token's clock (R-R7).

    The token lives for the whole run and `HITL_TOKEN_TTL_SECONDS` after it,
    so a viewer can still read the outcome; it is never extended afterwards.
    """
    from core.settings import get_settings

    run.finished_at = now
    if run.hitl_capability_hash:
        run.hitl_capability_expires_at = now + timedelta(
            seconds=get_settings().hitl_token_ttl_seconds
        )


def _capability_expired(run: ExecutionRunRecord) -> bool:
    expires = _as_aware(run.hitl_capability_expires_at)
    return expires is not None and expires <= _utcnow()


def get_run_hitl_capability_hash(run_id: str) -> Optional[str]:
    """The run's HITL token digest, or None once it has expired (R-R7)."""
    with get_db_session() as db:
        run = db.get(ExecutionRunRecord, run_id)
        if run is None or _capability_expired(run):
            return None
        return run.hitl_capability_hash


def is_hitl_capability_expired(run_id: str) -> bool:
    """True when the run exists and its HITL token has expired."""
    with get_db_session() as db:
        run = db.get(ExecutionRunRecord, run_id)
        return run is not None and _capability_expired(run)


def get_hitl_session_db(session_id: str) -> Optional[Dict[str, Any]]:
    with get_db_session() as db:
        r = db.get(HitlSessionRecord, session_id)
        if r is None:
            return None
        return {
            "session_id": r.session_id,
            "run_id": r.run_id,
            "test_id": r.test_id,
            "browser": r.browser_engine,
            "page_url": r.page_url,
            "intended_url": r.intended_url,
            "challenge_kind": r.challenge_kind,
            "status": r.status,
            "occurred": r.occurred,
            "verification_succeeded": r.verification_succeeded,
            "resumed": r.resumed,
            "challenge_transitions": r.challenge_transitions,
            "verification_signals": r.verification_signals_json,
            "error_message": r.error_message,
            "started_at": r.started_at.isoformat() if r.started_at else None,
            "resolved_at": r.resolved_at.isoformat() if r.resolved_at else None,
        }


def get_hitl_session_capability_hash(session_id: str) -> Optional[str]:
    with get_db_session() as db:
        rec = db.get(HitlSessionRecord, session_id)
        if rec is None:
            return None
        run = db.get(ExecutionRunRecord, rec.run_id)
        if run is not None and _capability_expired(run):
            return None
        if rec.access_token_hash:
            return rec.access_token_hash
        return run.hitl_capability_hash if run is not None else None


def list_hitl_sessions_db(run_id: str) -> List[Dict[str, Any]]:
    with get_db_session() as db:
        rows = db.execute(
            select(HitlSessionRecord)
            .where(HitlSessionRecord.run_id == run_id)
            .order_by(HitlSessionRecord.started_at.desc())
        ).scalars().all()
        return [
            {
                "session_id": r.session_id,
                "run_id": r.run_id,
                "test_id": r.test_id,
                "browser": r.browser_engine,
                "page_url": r.page_url,
                "intended_url": r.intended_url,
                "challenge_kind": r.challenge_kind,
                "status": r.status,
                "occurred": r.occurred,
                "verification_succeeded": r.verification_succeeded,
                "resumed": r.resumed,
                "challenge_transitions": r.challenge_transitions,
                "verification_signals": r.verification_signals_json,
                "error_message": r.error_message,
                "started_at": r.started_at.isoformat() if r.started_at else None,
                "resolved_at": r.resolved_at.isoformat() if r.resolved_at else None,
            }
            for r in rows
        ]


def upsert_engine_execution(
    run_id: str,
    *,
    engine_key: str,
    engine: str,
    browser: Optional[str],
    status: str,
    engine_mode: str,
    summary: Optional[Dict[str, Any]] = None,
    error_message: str = "",
) -> None:
    now = _utcnow()
    with get_db_session() as db:
        rec = db.execute(
            select(EngineExecutionRecord).where(
                and_(
                    EngineExecutionRecord.run_id == run_id,
                    EngineExecutionRecord.engine_key == engine_key,
                )
            )
        ).scalar_one_or_none()
        if rec is None:
            rec = EngineExecutionRecord(
                run_id=run_id,
                engine_key=engine_key,
                engine=engine,
                browser=browser,
                status=status,
                engine_mode=engine_mode,
                summary_json=summary or {},
                error_message=error_message,
                started_at=now,
                finished_at=now if status in ("completed", "failed", "skipped", "rejected", "incomplete", "error") else None,
            )
            db.add(rec)
        else:
            rec.status = status
            rec.engine_mode = engine_mode
            rec.summary_json = summary or {}
            rec.error_message = error_message
            if status in ("completed", "failed", "skipped", "rejected", "incomplete", "error"):
                rec.finished_at = now


def save_discovered_pages(run_id: str, pages: List[Dict[str, Any]]) -> None:
    with get_db_session() as db:
        for pg in pages:
            url = str(pg.get("url") or "")
            if not url:
                continue
            existing = db.execute(
                select(DiscoveredPageRecord).where(
                    and_(DiscoveredPageRecord.run_id == run_id, DiscoveredPageRecord.url == url)
                )
            ).scalar_one_or_none()
            if existing is None:
                db.add(
                    DiscoveredPageRecord(
                        run_id=run_id,
                        url=url,
                        canonical_url=pg.get("canonical_url"),
                        path=str(pg.get("path") or "/"),
                        status_code=pg.get("status_code"),
                        title=str(pg.get("title") or "")[:512],
                        content_type=str(pg.get("content_type") or "text/html")[:128],
                        load_time_ms=pg.get("load_time_ms"),
                        discovery_source=str(pg.get("discovery_source") or "crawl")[:64],
                        incoming_links_json=list(pg.get("incoming_links") or []),
                        outgoing_links_json=list(pg.get("outgoing_links") or []),
                        redirect_chain_json=list(pg.get("redirect_chain") or []),
                        metadata_json=dict(pg.get("metadata") or {}),
                    )
                )


def upsert_live_playwright_result(run_id: str, item: Dict[str, Any]) -> None:
    """Persist or update a single Playwright test result in real time as it finishes."""
    if not isinstance(item, dict):
        return
    test_id = str(item.get("test_id") or item.get("id") or "UI")
    browser = str(item.get("browser") or "chromium")
    with get_db_session() as db:
        existing = (
            db.query(TestResultRecord)
            .filter(
                TestResultRecord.run_id == run_id,
                TestResultRecord.engine == "playwright",
                TestResultRecord.test_id == test_id,
                TestResultRecord.browser_engine == browser,
            )
            .first()
        )
        ev_refs = {
            "screenshots": list(item.get("screenshots") or []),
            "trace_url": item.get("trace_url") or "",
            "network_logs_url": item.get("network_logs_url") or "",
            "console_errors_url": item.get("console_errors_url") or "",
        }
        if existing is not None:
            existing.title = str(item.get("name") or "")[:512]
            existing.page_url = item.get("page_url") or item.get("target_url")
            existing.status = str(item.get("status") or "failed")
            existing.failure_classification = str(item.get("failure_classification") or "none")
            existing.duration_ms = float(item.get("duration_ms") or 0.0)
            existing.steps_json = list(item.get("steps") or [])
            existing.error_message = str(item.get("error") or "")
            existing.evidence_refs_json = ev_refs
            existing.feedback_json = dict(item.get("feedback") or {})
        else:
            db.add(
                TestResultRecord(
                    run_id=run_id,
                    test_id=test_id,
                    title=str(item.get("name") or "")[:512],
                    engine="playwright",
                    browser_engine=browser,
                    page_url=item.get("page_url") or item.get("target_url"),
                    status=str(item.get("status") or "failed"),
                    failure_classification=str(item.get("failure_classification") or "none"),
                    duration_ms=float(item.get("duration_ms") or 0.0),
                    steps_json=list(item.get("steps") or []),
                    error_message=str(item.get("error") or ""),
                    evidence_refs_json=ev_refs,
                    feedback_json=dict(item.get("feedback") or {}),
                )
            )


def save_test_results(
    run_id: str,
    *,
    playwright_results: List[Dict[str, Any]],
    api_results: List[Dict[str, Any]],
) -> None:
    for item in playwright_results:
        upsert_live_playwright_result(run_id, item)
    with get_db_session() as db:
        for item in api_results:
            if not isinstance(item, dict):
                continue
            db.add(
                TestResultRecord(
                    run_id=run_id,
                    test_id=str(item.get("test_id") or "API"),
                    title=str(item.get("name") or "")[:512],
                    engine="api",
                    browser_engine=None,
                    page_url=item.get("url"),
                    status=str(item.get("status") or "failed"),
                    failure_classification=str(item.get("failure_classification") or "none"),
                    duration_ms=float(item.get("response_time_ms") or 0.0),
                    steps_json=list(item.get("assertions") or []),
                    error_message=str(item.get("error") or ""),
                    evidence_refs_json={"status_code": item.get("status_code")},
                    feedback_json={},
                )
            )


def save_security_findings(run_id: str, engine_mode: str, findings: List[Dict[str, Any]]) -> None:
    with get_db_session() as db:
        for f in findings:
            if not isinstance(f, dict):
                continue
            db.add(
                SecurityFindingRecord(
                    run_id=run_id,
                    engine_mode=engine_mode,
                    scope=str(f.get("scope") or "page_specific"),
                    affected_url=str(f.get("affected_url") or "")[:1024],
                    risk_level=str(f.get("risk_level") or "Low"),
                    confidence=str(f.get("confidence") or "Medium"),
                    title=str(f.get("description") or f.get("alert") or "Finding")[:512],
                    cwe_id=str(f.get("cwe_id") or "")[:32],
                    owasp_category=str(f.get("owasp_category") or "")[:128],
                    evidence=str(f.get("evidence") or ""),
                    remediation=str(f.get("remediation") or ""),
                )
            )


def save_performance_metrics(run_id: str, perf_items: List[Dict[str, Any]]) -> None:
    with get_db_session() as db:
        for p in perf_items:
            if not isinstance(p, dict):
                continue
            db.add(
                PerformanceMetricRecord(
                    run_id=run_id,
                    test_id=str(p.get("test_id") or "PERF"),
                    page_url=str(p.get("target_url") or p.get("page_url") or "")[:1024],
                    engine_mode=str(p.get("engine_mode") or "unknown"),
                    status=str(p.get("status") or "unknown"),
                    failure_classification=str(p.get("failure_classification") or "none"),
                    total_requests=int(p.get("total_requests") or 0),
                    avg_ms=p.get("avg_response_time"),
                    p50_ms=p.get("p50_response_time"),
                    p90_ms=p.get("p90_response_time"),
                    p95_ms=p.get("p95_response_time"),
                    max_ms=p.get("max_response_time"),
                    error_rate=p.get("error_rate"),
                    rps=p.get("requests_per_sec"),
                    browser_metrics_json=dict(p.get("browser_metrics") or {}),
                    threshold_checks_json=list(p.get("threshold_checks") or []),
                )
            )


def save_evidence_artifacts(artifacts: List[StoredArtifact]) -> None:
    if not artifacts:
        return
    with get_db_session() as db:
        for art in artifacts:
            db.add(
                EvidenceArtifactRecord(
                    artifact_id=art.artifact_id,
                    run_id=art.run_id,
                    test_id=art.test_id,
                    kind=art.kind,
                    relative_key=art.relative_key,
                    storage_backend=art.storage_backend,
                    content_type=art.content_type,
                    size_bytes=art.size_bytes,
                    sha256=art.sha256,
                    public_url=art.public_url,
                )
            )


def save_report_record(
    run_id: str,
    *,
    json_key: str,
    html_key: str,
    pdf_key: Optional[str],
    completeness_status: str,
    summary: Dict[str, Any],
) -> None:
    with get_db_session() as db:
        existing = db.get(ReportRecord, run_id)
        if existing is None:
            db.add(
                ReportRecord(
                    run_id=run_id,
                    json_key=json_key,
                    html_key=html_key,
                    pdf_key=pdf_key,
                    completeness_status=completeness_status,
                    summary_json=summary,
                )
            )
        else:
            existing.json_key = json_key
            existing.html_key = html_key
            existing.pdf_key = pdf_key
            existing.completeness_status = completeness_status
            existing.summary_json = summary


def get_run_requested_payload(run_id: str) -> Optional[Dict[str, Any]]:
    """Return the raw requested payload dict for internal feedback packaging."""
    with get_db_session() as db:
        run = db.get(ExecutionRunRecord, run_id)
        if run is None:
            return None
        payload = run.requested_payload_json
        return dict(payload) if isinstance(payload, dict) else {}


def get_run_summary(run_id: str) -> Optional[Dict[str, Any]]:
    with get_db_session() as db:
        run = db.get(ExecutionRunRecord, run_id)
        if run is None:
            return None
        engines = [
            {
                "engine_key": e.engine_key,
                "engine": e.engine,
                "browser": e.browser,
                "status": e.status,
                "engine_mode": e.engine_mode,
                "summary": e.summary_json,
                "error_message": e.error_message,
            }
            for e in run.engine_executions
        ]
        report = None
        if run.report is not None:
            report = {
                "json_url": f"/evidence/{run.report.json_key}",
                "html_url": f"/evidence/{run.report.html_key}",
                "pdf_url": f"/evidence/{run.report.pdf_key}" if run.report.pdf_key else None,
                "completeness_status": run.report.completeness_status,
                "summary": run.report.summary_json,
            }
        return {
            "run_id": run.run_id,
            "app_url": run.app_url,
            "status": run.status,
            "stage": run.stage,
            "browsers": run.browsers_json,
            "cancel_requested": run.cancel_requested,
            "attempt_count": run.attempt_count,
            "max_retries": run.max_retries,
            "worker_id": run.worker_id,
            "error_summary": run.error_summary,
            "lineage": extract_lineage(run.requested_payload_json),
            "created_at": run.created_at.isoformat() if run.created_at else None,
            "started_at": run.started_at.isoformat() if run.started_at else None,
            "finished_at": run.finished_at.isoformat() if run.finished_at else None,
            "discovered_pages_count": len(run.pages),
            "engines": engines,
            "hitl_sessions": [
                {
                    "session_id": hs.session_id,
                    "test_id": hs.test_id,
                    "browser": hs.browser_engine,
                    "page_url": hs.page_url,
                    "challenge_kind": hs.challenge_kind,
                    "status": hs.status,
                    "occurred": hs.occurred,
                    "verification_succeeded": hs.verification_succeeded,
                    "resumed": hs.resumed,
                }
                for hs in run.hitl_sessions
            ],
            "evidence_count": len(run.evidence_artifacts),
            "live_playwright_results": [
                {
                    "test_id": tr.test_id,
                    "name": tr.title,
                    "browser": tr.browser_engine,
                    "status": tr.status,
                    "error": tr.error_message or "",
                    "duration_ms": tr.duration_ms,
                    "failure_classification": tr.failure_classification,
                    "steps": tr.steps_json or [],
                    "screenshots": list((tr.evidence_refs_json or {}).get("screenshots") or []),
                }
                for tr in run.test_results
                if tr.engine == "playwright"
            ],
            "report": report,
        }


def list_runs(limit: int = 50, offset: int = 0) -> List[Dict[str, Any]]:
    with get_db_session() as db:
        rows = db.execute(
            select(ExecutionRunRecord)
            .order_by(ExecutionRunRecord.created_at.desc())
            .offset(max(0, offset))
            .limit(min(200, max(1, limit)))
        ).scalars().all()
        return [
            {
                "run_id": r.run_id,
                "app_url": r.app_url,
                "status": r.status,
                "stage": r.stage,
                "attempt_count": r.attempt_count,
                "lineage": extract_lineage(r.requested_payload_json),
                "has_report": r.report is not None,
                "created_at": r.created_at.isoformat() if r.created_at else None,
                "finished_at": r.finished_at.isoformat() if r.finished_at else None,
            }
            for r in rows
        ]
