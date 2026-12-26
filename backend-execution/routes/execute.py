"""Execution & Validation API Routes for Playwright, REST API, k6, and Security Engines."""

import os
import sys
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, File, Form, HTTPException, Response, UploadFile, status
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, Field, ValidationError

backend_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if backend_root not in sys.path:
    sys.path.insert(0, backend_root)

from contracts.adapter import adapt_payload
from contracts.schemas import (
    AuthConfig,
    PerformanceStage,
    PerformanceTestSpec,
    SafetyConstraints,
)
from contracts.validator import (
    validate_performance_test,
    validate_security_test,
    validate_ui_test,
)
from core.settings import get_settings
from discovery.crawler import discover_website
from utils.api_runner import execute_api_test
from utils.document_parser import extract_text_from_file_bytes, parse_document_or_text
from utils.k6_runner import run_load_test_spec
from utils.playwright_runner import execute_playwright_test

router = APIRouter(prefix="/execute", tags=["execution"])

#: Client-supplied run ids: letters, digits, `_`, `.`, `-`; at most 64 chars.
RUN_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$"

FULL_EXECUTION_DEPRECATION = (
    "POST /execute/full (and /execute-tests) is deprecated: it no longer runs the pipeline "
    "inside the request. The run has been queued; poll GET /runs/{run_id} and fetch "
    "GET /runs/{run_id}/report when it finishes. Use POST /runs directly."
)


class ParseTextRequest(BaseModel):
    text: str
    target_url: Optional[str] = ""
    filename: Optional[str] = "input_text"
    auto_crawl: bool = False


class TestRequest(BaseModel):
    target_url: str
    vus: int = 10
    duration: str = "10s"
    method: str = "GET"
    headers: Dict[str, str] = Field(default_factory=dict)
    body: Optional[Any] = None
    stages: List[PerformanceStage] = Field(default_factory=list)
    thresholds: Dict[str, float] = Field(default_factory=lambda: {"max_error_rate": 0.05})
    verify_tls: bool = True
    safety: Optional[SafetyConstraints] = None


class PlaywrightTestRequest(BaseModel):
    model_config = {"extra": "allow"}
    test_id: Optional[str] = None
    id: Optional[str] = None
    name: Optional[str] = "Playwright Test"
    title: Optional[str] = None
    url: Optional[str] = None
    browser: Optional[str] = None
    browser_type: Optional[str] = None
    steps: Optional[List[Dict[str, Any]]] = None
    expected: Optional[List[Dict[str, Any]]] = None
    assertions: Optional[List[Any]] = None
    auth: Optional[AuthConfig] = None
    authentication: Optional[Dict[str, Any]] = None


class ApiTestRequest(BaseModel):
    test_id: Optional[str] = "API_01"
    name: Optional[str] = "REST API Test"
    method: str = "GET"
    url: str
    headers: Optional[Dict[str, Any]] = None
    params: Optional[Dict[str, Any]] = None
    body: Optional[Any] = None
    expected_status: Optional[int] = 200
    max_latency_ms: Optional[float] = None
    assertions: Optional[List[Dict[str, Any]]] = None
    verify_tls: Optional[bool] = None


class ValidateSuiteRequest(BaseModel):
    base_url: str = ""
    payload: Any
    flow: Optional[Dict[str, Any]] = None
    screen_routes: Optional[Dict[str, str]] = None


class FullExecutionRequest(BaseModel):
    model_config = {"extra": "allow"}
    app_url: str
    tests: List[PlaywrightTestRequest] = Field(default_factory=list)
    test_suite: Optional[Dict[str, Any]] = None
    qa: Optional[List[Dict[str, Any]]] = None
    developer: Optional[List[Dict[str, Any]]] = None
    raw_test_suite: Optional[Any] = None
    flow: Optional[Dict[str, Any]] = None
    screen_routes: Optional[Dict[str, str]] = None
    api_tests: Optional[List[Dict[str, Any]]] = None
    vus: Optional[int] = 10
    duration: Optional[str] = "5s"
    functional_enabled: bool = True
    api_enabled: bool = True
    load_enabled: bool = True
    security_enabled: bool = True
    discovery_enabled: bool = False
    max_crawl_pages: int = Field(default=8, ge=1, le=50)
    browser: str = "chromium"
    browsers: Optional[List[str]] = None
    headless: bool = True
    take_screenshots: bool = True
    verify_tls: Optional[bool] = None
    hitl_enabled: Optional[bool] = None
    hitl_timeout_seconds: Optional[int] = None
    auth: Optional[AuthConfig] = None
    safety: Optional[SafetyConstraints] = None
    k6_config: Optional[Dict[str, Any]] = None
    security_config: Optional[Dict[str, Any]] = None
    #: Becomes a primary key (64 chars) and an evidence folder name, so it is
    #: held to a safe charset and length here (R-R2): a longer one used to be a
    #: 500 from the database.
    run_id: Optional[str] = Field(default=None, max_length=64, pattern=RUN_ID_PATTERN)


class CrawlSiteRequest(BaseModel):
    url: str
    max_pages: Optional[int] = 5


@router.post("/validate")
def validate_test_suite(request: ValidateSuiteRequest) -> Dict[str, Any]:
    """Dry-run adapter and pre-execution validator (never launches browsers or hits targets)."""
    adapted = adapt_payload(
        request.payload,
        base_url=request.base_url,
        flow=request.flow,
        screen_routes=request.screen_routes,
    )
    ui_validations = [
        {"test_id": spec.test_id, **validate_ui_test(spec).model_dump(mode="json")}
        for spec in adapted.ui_tests
    ]
    perf_validations = [
        {"test_id": spec.test_id, **validate_performance_test(spec).model_dump(mode="json")}
        for spec in adapted.performance_tests
    ]
    sec_validations = [
        {"test_id": spec.test_id, **validate_security_test(spec).model_dump(mode="json")}
        for spec in adapted.security_tests
    ]
    return {
        "source_format": adapted.source_format,
        "summary": {
            "ui_total": len(adapted.ui_tests),
            "ui_executable": sum(1 for v in ui_validations if v["executable"]),
            "ui_rejected": sum(1 for v in ui_validations if not v["executable"]),
            "api_total": len(adapted.api_tests),
            "performance_total": len(adapted.performance_tests),
            "security_total": len(adapted.security_tests),
            "excluded_total": len(adapted.excluded_tests),
        },
        "ui_validations": ui_validations,
        "performance_validations": perf_validations,
        "security_validations": sec_validations,
        "excluded_tests": [ex.model_dump(mode="json") for ex in adapted.excluded_tests],
        "warnings": adapted.warnings,
    }


@router.post("/crawl-site")
@router.post("/extract-flow")
def crawl_and_extract_flow(request: CrawlSiteRequest) -> Dict[str, Any]:
    return discover_website(request.url, max_pages=request.max_pages or 5)


@router.post("/parse-document")
@router.post("/extract-document")
async def parse_document_file(
    file: Optional[UploadFile] = File(None),
    target_url: Optional[str] = Form(None),
    text: Optional[str] = Form(None),
    auto_crawl: bool = Form(False),
) -> Dict[str, Any]:
    settings = get_settings()
    content = ""
    filename = "document"
    if file:
        filename = file.filename or "document"
        raw_bytes = await file.read(settings.max_upload_bytes + 1)
        if len(raw_bytes) > settings.max_upload_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded file exceeds maximum allowed size ({settings.max_upload_bytes} bytes).",
            )
        content = extract_text_from_file_bytes(raw_bytes, filename)
    elif text:
        if len(text.encode("utf-8")) > settings.max_upload_bytes:
            raise HTTPException(status_code=413, detail="Submitted text exceeds maximum allowed payload size.")
        content = text

    return parse_document_or_text(
        content,
        filename=filename,
        target_url=target_url or "",
        auto_crawl=auto_crawl,
    )


@router.post("/parse-text")
def parse_text_endpoint(request: ParseTextRequest) -> Dict[str, Any]:
    settings = get_settings()
    if len(request.text.encode("utf-8")) > settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail="Submitted text exceeds maximum allowed payload size.")
    return parse_document_or_text(
        request.text,
        filename=request.filename or "pasted_text",
        target_url=request.target_url or "",
        auto_crawl=request.auto_crawl,
    )


@router.post("/load")
def execute_load_test(request: TestRequest) -> Dict[str, Any]:
    spec = PerformanceTestSpec(
        target_url=request.target_url,
        vus=request.vus,
        duration=request.duration,
        method=request.method,
        headers=request.headers,
        body=request.body,
        stages=request.stages,
        thresholds=request.thresholds,
        verify_tls=request.verify_tls,
        safety=request.safety or SafetyConstraints(),
    )
    result = run_load_test_spec(spec)
    return {"message": "Load test completed", "result": result}


@router.post("/functional")
def execute_functional_test(request: PlaywrightTestRequest) -> Dict[str, Any]:
    from utils.playwright_runner import resolve_browser_selection

    test_case = request.model_dump()
    try:
        selected = resolve_browser_selection(browser=request.browser or request.browser_type or "chromium")
    except ValueError as val_err:
        raise HTTPException(status_code=422, detail=str(val_err))
    # No persisted run and no HITL token exist for this synchronous call, so a
    # login/CAPTCHA pause could never be answered (R-22): fail fast instead.
    result = execute_playwright_test(
        test_case,
        browser_type=selected[0],
        auth_override=request.auth,
        hitl_fail_fast=True,
    )
    return {"message": "Functional test completed", "result": result}


@router.post("/api")
def execute_single_api_test(request: ApiTestRequest) -> Dict[str, Any]:
    test_case = request.model_dump()
    result = execute_api_test(test_case, verify_tls=request.verify_tls)
    return {"message": "API test completed", "result": result}


@router.post("/full", status_code=status.HTTP_202_ACCEPTED, deprecated=True)
@router.post("/execute-tests", status_code=status.HTTP_202_ACCEPTED, deprecated=True)
def execute_tests(request: FullExecutionRequest, response: Response) -> Dict[str, Any]:
    """Deprecated (R-R14): enqueue an asynchronous run, exactly as `POST /runs` does.

    The whole pipeline (browsers, k6, ZAP) used to run inside this request.
    """
    from routes.runs import AsyncRunRequest, create_async_run

    try:
        async_request = AsyncRunRequest(**request.model_dump())
    except ValidationError as exc:
        # The legacy body is wider than the run request: say what is wrong
        # with it as a 422, as `POST /runs` would, instead of a 500.
        raise RequestValidationError(exc.errors(include_url=False, include_context=False)) from exc
    result = create_async_run(async_request, response)
    response.headers["Deprecation"] = "true"
    response.headers["Link"] = '</runs>; rel="successor-version"'
    return {
        **result,
        "deprecated": True,
        "message": FULL_EXECUTION_DEPRECATION.replace("{run_id}", str(result["run_id"])),
    }
