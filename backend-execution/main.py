"""Perigee Phase 2 Execution Backend — FastAPI Application Entrypoint."""

from __future__ import annotations

import contextlib
import os
import shutil
import sys
import uuid
from typing import Any, Dict, Optional

backend_root = os.path.dirname(os.path.abspath(__file__))
if backend_root not in sys.path:
    sys.path.insert(0, backend_root)

from fastapi import FastAPI, File, Form, Request, Response, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

import config  # noqa: F401
from core.auth import BearerAuthMiddleware, validate_auth_settings
from core.logging_config import configure_logging, correlation_context, get_logger, metrics
from core.settings import get_settings
from db.session import check_db_health, init_db
from orchestration.worker import get_worker_pool
from routes import execute, hitl, report, runs
from storage.evidence_store import get_evidence_store
from utils.k6_runner import find_k6_binary

settings = get_settings()
configure_logging(settings.log_level)
logger = get_logger("main")


@contextlib.asynccontextmanager
async def lifespan(application: FastAPI):  # type: ignore[no-untyped-def]
    live_settings = get_settings()
    # Refuse to start when auth is required but no token could ever pass (R-01).
    validate_auth_settings(live_settings)
    init_db()
    store = get_evidence_store()
    os.makedirs(store.root_dir, exist_ok=True)
    if live_settings.start_embedded_worker:
        get_worker_pool().start()
    logger.info(
        "Perigee backend started",
        extra={"extra_data": {"env": live_settings.env, "evidence_root": store.root_dir}},
    )
    try:
        yield
    finally:
        if live_settings.start_embedded_worker:
            get_worker_pool().stop(timeout=10.0)
        logger.info("Perigee backend stopped")


app = FastAPI(title="Perigee AI QA Execution Backend", lifespan=lifespan)

# Added before CORS so CORS stays the outermost layer and a 401 still carries
# CORS headers. Covers the /evidence static mount too (R-01).
app.add_middleware(BearerAuthMiddleware)

allow_origins = settings.cors_allowed_origins
allow_creds = bool(allow_origins and "*" not in allow_origins)
app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_credentials=allow_creds,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


@app.middleware("http")
async def correlation_middleware(request: Request, call_next):  # type: ignore[no-untyped-def]
    req_id = request.headers.get("X-Request-ID") or f"req_{uuid.uuid4().hex[:10]}"
    with correlation_context(request_id=req_id, component="api"):
        resp: Response = await call_next(request)
        resp.headers["X-Request-ID"] = req_id
        return resp


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Generic 500 with an error id; the exception stays in the logs (R-R6)."""
    error_id = f"err_{uuid.uuid4().hex[:12]}"
    logger.error(
        "Unhandled error serving request",
        exc_info=exc,
        extra={"extra_data": {"error_id": error_id, "path": request.url.path, "method": request.method}},
    )
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error.", "error_id": error_id},
    )


evidence_dir = settings.evidence_root
os.makedirs(evidence_dir, exist_ok=True)
app.mount("/evidence", StaticFiles(directory=evidence_dir), name="evidence")

app.include_router(execute.router)
app.include_router(report.router)
app.include_router(runs.router)
app.include_router(hitl.router)


@app.post("/execute-tests", status_code=status.HTTP_202_ACCEPTED, deprecated=True)
def execute_tests_root(request: execute.FullExecutionRequest, response: Response) -> Dict[str, Any]:
    return execute.execute_tests(request, response)


@app.post("/validate-tests")
def validate_tests_root(request: execute.ValidateSuiteRequest) -> Dict[str, Any]:
    return execute.validate_test_suite(request)


@app.post("/crawl-site")
@app.post("/extract-flow")
def crawl_site_root(request: execute.CrawlSiteRequest) -> Dict[str, Any]:
    return execute.crawl_and_extract_flow(request)


@app.post("/parse-document")
@app.post("/extract-document")
async def parse_document_root(
    file: Optional[UploadFile] = File(None),
    target_url: Optional[str] = Form(None),
    text: Optional[str] = Form(None),
    auto_crawl: bool = Form(False),
) -> Dict[str, Any]:
    return await execute.parse_document_file(
        file=file, target_url=target_url, text=text, auto_crawl=auto_crawl
    )


@app.post("/parse-text")
def parse_text_root(request: execute.ParseTextRequest) -> Dict[str, Any]:
    return execute.parse_text_endpoint(request)


@app.get("/health")
@app.get("/health/live")
def health_check() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/health/ready")
def readiness_check() -> Response:
    live_settings = get_settings()
    db_ok = check_db_health()
    storage_ok = get_evidence_store().is_writable()
    k6_path = find_k6_binary()
    browsers_available: Dict[str, bool] = {}
    try:
        from playwright.sync_api import sync_playwright

        with sync_playwright() as p:
            for b in ("chromium", "firefox", "webkit"):
                exe = getattr(p, b).executable_path
                browsers_available[b] = bool(exe and os.path.exists(exe))
    except Exception:
        browsers_available = {"chromium": False, "firefox": False, "webkit": False}

    from hitl.transport import get_hitl_transport

    transport = get_hitl_transport()
    transport_ok = transport.ping()
    ready = bool(db_ok and storage_ok and (transport.backend_name != "redis" or transport_ok))
    payload = {
        "status": "ready" if ready else "not_ready",
        "checks": {
            "database": db_ok,
            "evidence_storage_writable": storage_ok,
            "worker_pool_running": get_worker_pool().is_running() if live_settings.start_embedded_worker else "external",
            "hitl_transport": transport.backend_name,
            "hitl_transport_healthy": transport_ok,
            "k6_cli": k6_path or "unavailable",
            "supported_browsers": ["chromium", "firefox", "webkit"],
            "browsers": browsers_available,
            "zap_configured": bool(live_settings.zap_api_url),
            "disk_free_mb": round(shutil.disk_usage(evidence_dir).free / (1024 * 1024), 1),
        },
    }
    return JSONResponse(status_code=200 if ready else 503, content=payload)


@app.get("/metrics")
def metrics_endpoint(format: str = "json") -> Response:
    if format.lower() == "prometheus":
        return PlainTextResponse(content=metrics.to_prometheus_text(), media_type="text/plain; version=0.0.4")
    return JSONResponse(content=metrics.snapshot())


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=settings.port)
