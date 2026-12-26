"""Deterministic tests for the Phase 1 Execution Feedback Loop (zero paid LLM calls)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.v1.feedback_loop import router as feedback_router
from app.api.v1.tests import get_testgen_service
from app.db import get_db
from app.models.enums import ProcessingRunStatus
from app.models.processing import ProcessingRun
from app.models.project import Project
from app.schemas.enums import SourceConfidence, SourceType
from app.schemas.flow import Flow, NavigationEdge, Screen
from app.schemas.source import SourceRef, SourceSegment
from app.testgen.feedback_loop import (
    FEEDBACK_STAGE,
    FeedbackBundleUpload,
    build_feedback_prompt_section,
    redact_sensitive,
)
from app.testgen.prompt import PromptContext, build_test_suite_prompt


def _minimal_flow_and_segments():
    ref = SourceRef(segment_id="seg_001", confidence=SourceConfidence.EXPLICIT)
    flow = Flow(
        name="Demo Flow",
        entry_screen_id="home",
        screens=[
            Screen(
                screen_id="home",
                name="Home",
                description="Landing page",
                source_refs=[ref],
            )
        ],
        navigation=[
            NavigationEdge(
                from_screen_id="home",
                to_screen_id="home",
                source_refs=[ref],
            )
        ],
        source_refs=[ref],
    )
    seg = SourceSegment(
        segment_id="seg_001",
        text="User lands on the Home screen and sees the greeting.",
        source_type=SourceType.TEXT,
        ordinal=0,
    )
    ctx = PromptContext(project_name="Demo App")
    return ctx, flow, [seg]


def test_redact_sensitive_strips_secrets_and_bearer():
    data = {
        "password": "secret",
        "nested": {"api_key": "abc", "storage_state": {"cookies": []}, "ok": "yes"},
        "error": "Authorization: Bearer super.secret.tok",
    }
    clean = redact_sensitive(data)
    assert "password" not in clean
    assert clean["nested"] == {"ok": "yes"}
    assert "Bearer [REDACTED]" in clean["error"]


def test_prompt_builder_selection_modes_and_truncation():
    base = {
        "source_run_id": "run_10",
        "iteration_no": 1,
        "next_iteration_no": 2,
        "engine_completion": {
            "playwright": {"enabled": True, "status": "completed", "engine_mode": "playwright", "finished": True},
            "k6": {"enabled": True, "status": "passed", "engine_mode": "k6_native", "finished": True},
            "security": {"enabled": True, "status": "completed", "engine_mode": "passive_http_audit", "finished": True},
        },
        "playwright_cases": [
            {
                "test_id": "TC-01",
                "name": "Submit order",
                "status": "failed",
                "failure_classification": "LOCATOR_FAILURE",
                "page_url": "https://example.org/orders",
                "error": "Button not visible",
                "steps": [
                    {"step": 1, "action": "navigate", "status": "passed"},
                    {"step": 2, "action": "click", "status": "failed", "error": "timeout"},
                ],
                "screenshots": ["/evidence/runs/run_10/tc01.png"],
                "original_case": {
                    "url": "https://example.org/orders",
                    "screen_id": "orders",
                    "preconditions": ["Signed in"],
                    "steps": [{"action": "click", "selector": "#submit-order"}],
                    "expected": [{"type": "text_contains", "value": "Confirmed"}],
                },
            }
        ],
        "api_cases": [
            {"test_id": "API-01", "method": "POST", "url": "https://example.org/orders", "status": "failed", "status_code": 500, "error": "err"}
        ],
        "k6_summary": {"status": "passed", "engine_mode": "k6_native", "total_requests": 10, "avg_response_time": 95.0, "p95_response_time": 140.0, "error_rate": 0.0},
        "security_summary": {"status": "completed", "engine_mode": "passive_http_audit", "findings": [{"risk_level": "Medium", "description": "Missing HSTS", "affected_url": "https://example.org/"}]},
    }
    failed_txt = build_feedback_prompt_section({**base, "selection_mode": "failed"})
    assert "FAILED cases" in failed_txt
    assert "TC-01" in failed_txt
    assert "/evidence/runs/run_10/tc01.png" in failed_txt
    assert "Missing HSTS" in failed_txt
    assert "Grounding rule:" in failed_txt

    passed_txt = build_feedback_prompt_section({**base, "selection_mode": "passed"})
    assert "PASSED cases" in passed_txt

    all_txt = build_feedback_prompt_section({**base, "selection_mode": "all"})
    assert "BOTH passed and failed" in all_txt

    truncated = build_feedback_prompt_section({**base, "selection_mode": "all"}, max_chars=180)
    assert len(truncated) <= 180
    assert "truncated" in truncated


def test_build_test_suite_prompt_byte_identical_without_feedback():
    ctx, flow, segments = _minimal_flow_and_segments()
    without = build_test_suite_prompt(ctx, flow, segments)
    with_none = build_test_suite_prompt(ctx, flow, segments, feedback_context=None)
    assert without.user == with_none.user
    assert without.system == with_none.system

    with_fb = build_test_suite_prompt(ctx, flow, segments, feedback_context="Source run: run_99")
    assert "EXECUTION FEEDBACK LOOP CONTEXT" in with_fb.user
    assert "Source run: run_99" in with_fb.user


def _build_test_app(fake_db, fake_service):
    app = FastAPI()
    app.include_router(feedback_router, prefix="/api/v1")

    def _override_db():
        yield fake_db

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_testgen_service] = lambda: fake_service
    return app


def test_upload_endpoint_blocks_incomplete_engines():
    project_id = uuid.uuid4()
    fake_db = MagicMock()
    fake_db.get.side_effect = lambda model, key: Project(id=project_id) if model is Project and key == project_id else None
    app = _build_test_app(fake_db, MagicMock())
    client = TestClient(app)

    res = client.post(
        f"/api/v1/projects/{project_id}/feedback-loop/upload",
        json={
            "source_run_id": "run_incomplete",
            "selection_mode": "failed",
            "all_engines_completed": False,
            "pending_engines": ["k6", "security"],
        },
    )
    assert res.status_code == 409
    assert "k6" in res.json()["detail"]


def test_upload_and_generate_endpoints_without_llm():
    project_id = uuid.uuid4()
    stored_rows: dict[uuid.UUID, ProcessingRun] = {}

    class FakeSession:
        def get(self, model, key):
            if model is Project and key == project_id:
                return SimpleNamespace(id=project_id)
            return None

        def add(self, obj):
            if getattr(obj, "id", None) is None:
                obj.id = uuid.uuid4()
            if getattr(obj, "created_at", None) is None:
                obj.created_at = datetime.now(UTC)
            stored_rows[obj.id] = obj

        def commit(self):
            return None

        def refresh(self, obj):
            return None

        def rollback(self):
            return None

        def execute(self, stmt):
            # Return the stored feedback row(s) matching project & stage.
            matching = [
                r
                for r in stored_rows.values()
                if r.project_id == project_id
                and (r.input_summary or {}).get("stage") == FEEDBACK_STAGE
            ]
            # Extract targeted UUID if query filters by ProcessingRun.id.
            params = stmt.compile().params
            target_id = params.get("id_1")
            if target_id is not None:
                matching = [r for r in matching if r.id == target_id]
            return SimpleNamespace(
                scalar_one_or_none=lambda: matching[0] if matching else None,
                scalars=lambda: SimpleNamespace(all=lambda: matching),
            )

    fake_db = FakeSession()
    captured: dict = {}

    class FakeGenService:
        def generate(self, session, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                processing_run_id=uuid.uuid4(),
                status="succeeded",
                test_suite_version=SimpleNamespace(
                    id=uuid.uuid4(),
                    version_no=2,
                    parent_version_id=None,
                    project_id=project_id,
                    origin="ai_generated",
                    is_current=True,
                    qa_count=1,
                    developer_count=1,
                    total_count=2,
                    created_at=datetime.now(UTC),
                    created_by="test",
                ),
            )

    # Note: response_model checks full GenerateTestsResponse, so validate schema upload path directly
    app = _build_test_app(fake_db, FakeGenService())
    client = TestClient(app)

    upload = FeedbackBundleUpload(
        source_run_id="run_42",
        app_url="https://example.org",
        selection_mode="failed",
        iteration_no=1,
        next_iteration_no=2,
        all_engines_completed=True,
        counts={"playwright_selected": 1, "security_findings_count": 0},
        playwright_cases=[
            {
                "test_id": "TC-01",
                "status": "failed",
                "error": "Timeout",
                "original_case": {"test_id": "TC-01", "password": "strip-me"},
            }
        ],
    )
    resp = client.post(
        f"/api/v1/projects/{project_id}/feedback-loop/upload",
        json=upload.model_dump(mode="json"),
    )
    assert resp.status_code == 201
    body = resp.json()
    assert body["source_run_id"] == "run_42"
    assert body["selection_mode"] == "failed"
    assert body["status"] == "uploaded"

    feedback_uuid = uuid.UUID(body["feedback_id"])
    stored = stored_rows[feedback_uuid]
    assert stored.status == ProcessingRunStatus.SUCCEEDED
    orig_case = stored.input_summary["bundle"]["playwright_cases"][0]["original_case"]
    assert "password" not in orig_case

    listed = client.get(f"/api/v1/projects/{project_id}/feedback-loop")
    assert listed.status_code == 200
    assert len(listed.json()) == 1
    assert listed.json()[0]["feedback_id"] == body["feedback_id"]
    assert captured == {}  # Confirm upload made ZERO generation/LLM call!

    # Now explicitly invoke /generate with a fake service returning a valid GenerateTestsResponse.
    from app.flow.schemas import LLMCallSummary, RunStatus, TraceabilityReport
    from app.testgen.schemas import GenerateTestsResponse, TestSuiteVersionSummary

    fake_ver_id = uuid.uuid4()
    fake_run_id = uuid.uuid4()

    class RealShapeFakeGenService:
        def record_failed_run(self):
            return None

        def generate(self, session, **kwargs):
            captured.update(kwargs)
            return GenerateTestsResponse(
                processing_run_id=fake_run_id,
                status=RunStatus.SUCCEEDED,
                test_suite_version=TestSuiteVersionSummary(
                    id=fake_ver_id,
                    version_no=2,
                    parent_version_id=None,
                    origin="ai_generated",
                    is_current=True,
                    created_at=datetime.now(UTC),
                    created_by="test",
                    qa_count=1,
                    developer_count=1,
                    cited_segment_count=1,
                ),
                traceability=TraceabilityReport(
                    ok=True,
                    origin="ai_generated",
                    problems=[],
                    cited_segment_ids=["seg_001"],
                    explicit_count=1,
                    inferred_count=0,
                    coverage={
                        "claim_count": 1,
                        "claims_with_refs": 1,
                        "claim_coverage": 1.0,
                        "allowed_segment_count": 1,
                        "cited_segment_count": 1,
                        "segment_coverage": 1.0,
                    },
                ),
                llm=LLMCallSummary(
                    provider="fake",
                    model="fake-model",
                    tokens={
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "cache_read_input_tokens": 0,
                        "cache_creation_input_tokens": 0,
                    },
                    latency_ms=1,
                ),
                flow_version_id=uuid.uuid4(),
                flow_version_no=1,
            )

    app.dependency_overrides[get_testgen_service] = lambda: RealShapeFakeGenService()
    import app.api.v1.feedback_loop as fl_mod

    orig_approved_flow = fl_mod.FlowApprovalService.approved_flow
    fl_mod.FlowApprovalService.approved_flow = lambda self, session, *, project_id: SimpleNamespace(id=uuid.uuid4())
    try:
        gen_resp = client.post(
            f"/api/v1/projects/{project_id}/feedback-loop/{body['feedback_id']}/generate",
            json={},
        )
    finally:
        fl_mod.FlowApprovalService.approved_flow = orig_approved_flow
    assert gen_resp.status_code == 201, gen_resp.text
    gen_body = gen_resp.json()
    assert gen_body["feedback_id"] == body["feedback_id"]
    assert gen_body["mode"] == "with_approved_flow"
    assert gen_body["generation"]["test_suite_version"]["id"] == str(fake_ver_id)
    assert "TC-01" in captured["feedback_context"]
    assert captured["feedback_metadata"]["source_run_id"] == "run_42"
    assert stored.input_summary["feedback_status"] == "generated"
    assert stored.input_summary["generated_version_no"] == 2
    assert stored.test_case_version_id == fake_ver_id


def test_direct_feedback_generation_without_approved_flow():
    from app.core.errors import NotFoundError
    from app.llm.base import LLMResult
    from app.schemas.testing import QATestCase, TestSuite
    import app.api.v1.feedback_loop as fl_mod

    project_id = uuid.uuid4()
    feedback_id = uuid.uuid4()
    stored_row = ProcessingRun(
        id=feedback_id,
        project_id=project_id,
        status=ProcessingRunStatus.SUCCEEDED,
        input_summary={
            "stage": FEEDBACK_STAGE,
            "feedback_status": "uploaded",
            "source_run_id": "run_no_flow",
            "selection_mode": "all",
            "iteration_no": 1,
            "next_iteration_no": 2,
            "baseline_run_id": "run_no_flow",
            "counts": {"playwright_selected": 1},
            "bundle": {
                "source_run_id": "run_no_flow",
                "selection_mode": "all",
                "playwright_cases": [
                    {
                        "test_id": "TC-10",
                        "name": "Open page",
                        "status": "failed",
                        "error": "Assertion failed",
                        "original_case": {"url": "https://example.org", "steps": [{"action": "goto"}]},
                    }
                ],
                "screenshots": [],
            },
        },
    )
    fake_db = MagicMock()
    fake_db.get.return_value = Project(id=project_id, website_id=uuid.uuid4(), name="Direct")
    scalar_res = MagicMock()
    scalar_res.scalar_one_or_none.return_value = stored_row
    rows_res = MagicMock()
    rows_res.all.return_value = []
    fake_db.execute.side_effect = [scalar_res, rows_res]

    def _assign_id(obj):
        if getattr(obj, "id", None) is None:
            obj.id = uuid.uuid4()

    fake_db.add.side_effect = _assign_id

    app = FastAPI()
    app.include_router(feedback_router, prefix="/api/v1")
    app.dependency_overrides[get_db] = lambda: fake_db

    seen_call = {}
    sample_suite = TestSuite(
        qa=[
            QATestCase(
                test_id="TC-10-R2",
                title="Open page safely",
                category="positive",
                priority="medium",
                screen_id="home",
                steps=[{"action": "Open home page"}],
                expected_result="Page loads cleanly",
                source_refs=[{"segment_id": "seg_fake_1", "confidence": "explicit"}],
            )
        ],
        developer=[],
    )

    class FakeProvider:
        def generate_structured(self, **kwargs):
            seen_call.update(kwargs)
            return LLMResult(parsed=sample_suite, provider="fake", model="fake-m")

    class FakeService:
        provider = FakeProvider()

    app.dependency_overrides[get_testgen_service] = lambda: FakeService()

    orig_approved_flow = fl_mod.FlowApprovalService.approved_flow
    orig_append = fl_mod.append_version
    orig_summary = fl_mod.version_summary

    def _no_flow(self, session, *, project_id):
        raise NotFoundError("no approved flow")

    captured_suite = {}
    fake_ver = SimpleNamespace(id=uuid.uuid4(), version_no=1, origin="ai_generated", is_current=True)
    fl_mod.FlowApprovalService.approved_flow = _no_flow

    def _fake_append(db, **kw):
        captured_suite["suite"] = kw["suite"]
        captured_suite["created_by"] = kw["created_by"]
        return fake_ver

    fl_mod.append_version = _fake_append
    fl_mod.version_summary = lambda v, s: {
        "id": v.id,
        "version_no": v.version_no,
        "parent_version_id": None,
        "origin": "ai_generated",
        "is_current": True,
        "created_at": datetime.now(UTC),
        "created_by": "test",
        "qa_count": len(s.qa),
        "developer_count": len(s.developer),
        "cited_segment_count": 0,
    }
    try:
        client = TestClient(app)
        resp = client.post(
            f"/api/v1/projects/{project_id}/feedback-loop/{feedback_id}/generate",
            json={},
        )
    finally:
        fl_mod.FlowApprovalService.approved_flow = orig_approved_flow
        fl_mod.append_version = orig_append
        fl_mod.version_summary = orig_summary

    assert resp.status_code == 201, resp.text
    out = resp.json()
    assert out["mode"] == "direct_feedback_no_flow"
    assert out["generation"] is None
    assert out["test_suite_version"]["version_no"] == 1
    assert "TC-10" in seen_call["prompt"]
    assert "Existing case:" in seen_call["prompt"]
    assert seen_call["purpose"] == "feedback_loop_generation"
    assert seen_call["schema"] is fl_mod.DirectFeedbackTestSuite
    assert isinstance(captured_suite["suite"], TestSuite)
    assert captured_suite["created_by"] == "ai:fake-m"
    assert captured_suite["suite"].qa[0].source_refs == []
    assert stored_row.input_summary["feedback_status"] == "generated"
    assert stored_row.input_summary["generation_mode"] == "direct_feedback_no_flow"


def test_direct_feedback_suite_normalizes_gemini_quirks():
    import json
    from app.testgen.feedback_loop import DirectFeedbackTestSuite

    raw = {
        "schema_version": 1,
        "qa": [
            {
                "test_id": "TC 01 / alpha",
                "title": "Submit form",
                "objective": "   ",
                "category": "negative",
                "test_type": ["boundary"],
                "screen_id": "login screen / main",
                "steps": [
                    {"step_number": 5, "action": "Open page", "target": "  ", "test_data": ""},
                    {"step_number": 9, "action": "Type spaces", "test_data": "   "},
                ],
                "expected_result": "Validation error appears",
                "expected_results": ["Button stays disabled", "Validation error appears"],
                "priority": "high",
                "risk": {"impact": "High", "likelihood": "", "rationale": "Only partial"},
                "status": "failed",
                "actual_result": "No error shown",
                "failure_classification": "assertion_failure",
                "source_refs": [],
            },
            {
                "test_id": "TC 01 / alpha",
                "title": "Duplicate ID case",
                "category": "positive",
                "screen_id": "home",
                "steps": [{"action": "Open home"}],
                "expected_result": "Home loads",
                "expected_results": ["Different first string", "Secondary note"],
                "priority": "medium",
                "source_refs": [],
            },
        ],
        "developer": [
            {
                "test_id": "TC 01 / alpha",
                "title": "Unit check",
                "assertions": ["assert ok"],
                "status": "failed",
                "source_refs": [],
            },
            {
                "test_id": "DEV-EMPTY",
                "title": "Dropped empty assertions",
                "assertions": ["   "],
                "source_refs": [],
            },
        ],
    }

    parsed = DirectFeedbackTestSuite.model_validate_json(json.dumps(raw))
    assert len(parsed.qa) == 2
    assert len(parsed.developer) == 1

    c0 = parsed.qa[0]
    assert c0.test_id == "TC_01_alpha"
    assert c0.screen_id == "login_screen_main"
    assert c0.objective is None
    assert c0.risk is None
    assert [t.value for t in c0.test_type] == ["negative", "edge"]
    assert c0.expected_results[0] == c0.expected_result == "Validation error appears"
    assert "Button stays disabled" in c0.expected_results
    assert [s.step_number for s in c0.steps] == [1, 2]
    assert c0.steps[0].target is None
    assert c0.steps[0].test_data is None
    assert c0.steps[1].test_data == "   "
    assert c0.status.value == "NOT_RUN"
    assert c0.actual_result is None
    assert c0.failure_classification is None

    c1 = parsed.qa[1]
    assert c1.test_id == "TC_01_alpha_2"
    assert c1.expected_results == ["Home loads", "Different first string", "Secondary note"]

    d0 = parsed.developer[0]
    assert d0.test_id == "TC_01_alpha_3"
    assert d0.status.value == "NOT_RUN"


def test_build_execution_export_preserves_exact_schema_and_params() -> None:
    from app.testgen.feedback_loop import (
        DirectFeedbackTestSuite,
        build_execution_export_from_feedback,
    )

    repaired_suite = DirectFeedbackTestSuite.model_validate(
        {
            "qa": [
                {
                    "test_id": "QA-HOME-002-R1",
                    "title": "Navigation to About Us",
                    "category": "positive",
                    "screen_id": "home",
                    "steps": [
                        {"step_number": 1, "action": "navigate", "target": "https://example.org/", "test_data": "https://example.org/"},
                        {"step_number": 2, "action": "click", "target": "role=link[name=\"About Us\"]", "test_data": None},
                    ],
                    "expected_result": "URL contains '/about'",
                    "expected_results": ["URL contains '/about'"],
                    "assertions": [
                        {"assertion": "URL contains '/about'", "verification_method": "UI"},
                    ],
                    "priority": "high",
                    "source_refs": [],
                }
            ],
            "developer": [],
        }
    )
    bundle = {
        "app_url": "https://example.org/",
        "source_suite_meta": {
            "input_format": "execution_export_v1",
            "export_schema_version": 1,
            "project_id": "11111111-2222-3333-4444-555555555555",
            "suite_version_no": 2,
            "flow_version_no": 1,
            "runner": "playwright-service",
            "engine": "service",
            "developer": [{"id": "DEV-001", "name": "Unit check"}],
        },
        "playwright_cases": [
            {
                "test_id": "QA-HOME-002",
                "status": "failed",
                "original_case": {
                    "id": "QA-HOME-002",
                    "name": "Navigation to About Us",
                    "url": "https://example.org/",
                    "url_origin": "evidence",
                    "screen_id": "home",
                    "preconditions": [],
                    "authentication": {"required": False, "satisfied": True, "profile": None, "scenario": "none", "decided_by": "none", "evidence": [], "detail": ""},
                    "test_data": {"case": None, "values": []},
                    "steps": [
                        {"action": "goto", "selector": None, "value": "https://example.org/", "screen_id": "home", "modality": "browser_observed", "locator_strategy": None, "source_refs": ["seg_1"]},
                        {"action": "click", "selector": "role=link[name=\"Old About\"]", "value": None, "screen_id": "home", "modality": "browser_observed", "locator_strategy": "role_name", "source_refs": ["seg_2"]},
                    ],
                    "expected": [
                        {"type": "url_contains", "value": "old_about", "selector": None, "screen_id": "home", "value_kind": "text", "requires_selector": False, "modality": "browser_observed", "locator_strategy": None, "source_refs": ["seg_2"]},
                    ],
                    "source_refs": ["seg_1", "seg_2"],
                    "execution_readiness": {"status": "READY", "reasons": [], "kinds": []},
                    "executable": True,
                    "runner": "playwright-service",
                    "engine": "service",
                    "metadata": {"objective": "Verify About Us nav", "priority": "high", "category": "positive"},
                    "missing_execution_fields": [],
                },
            }
        ],
    }

    exported = build_execution_export_from_feedback(
        repaired_suite,
        bundle,
        project_id="11111111-2222-3333-4444-555555555555",
        suite_version_no=3,
    )
    assert exported is not None
    assert exported["export_schema_version"] == 1
    assert exported["suite_version_no"] == 3
    assert exported["counts"]["qa_total"] == 1
    assert exported["counts"]["developer_total"] == 1
    assert len(exported["qa"]) == 1
    q0 = exported["qa"][0]
    assert q0["id"] == "QA-HOME-002"
    assert q0["steps"][1]["action"] == "click"
    assert q0["steps"][1]["selector"] == 'role=link[name="About Us"]'
    assert q0["expected"][0]["type"] == "url_contains"
    assert q0["expected"][0]["value"] == "/about"
    assert q0["metadata"]["objective"] == "Verify About Us nav"
    assert q0["authentication"]["satisfied"] is True
