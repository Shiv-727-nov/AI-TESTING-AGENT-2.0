"""Execution Feedback Loop endpoints (Phase 2 -> Phase 1 test generation bridge).

Routes under `/api/v1`:
- `POST /projects/{project_id}/feedback-loop/upload` — store a redacted execution
  feedback bundle (NO LLM call, zero spend).
- `GET  /projects/{project_id}/feedback-loop` — list uploaded feedback bundles for
  the project (newest first).
- `GET  /projects/{project_id}/feedback-loop/{feedback_id}` — read one uploaded
  feedback bundle.
- `POST /projects/{project_id}/feedback-loop/{feedback_id}/generate` — explicitly
  trigger Phase 1 test generation seeded with the stored feedback context
  (reusing `TestGenerationService` and `app.llm.base.LLMProvider`; never called
  automatically).
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Any, Literal
from uuid import UUID

from urllib.parse import urlparse

import sqlalchemy as sa
from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.api.failures import as_http_error, recording_failure
from app.api.v1.tests import TestGenService
from app.config import get_settings
from app.core.auth import acting_as
from app.core.authorship import ai_author
from app.core.errors import AppError, LLMError, NotFoundError
from app.db import get_db
from app.flow.approval_service import FlowApprovalService
from app.llm.base import REPAIRABLE_OUTPUT, LLMImagePart
from app.llm.context import budget_context
from app.models.artifact import TestCaseVersion
from app.models.document import Document, SourceSegment
from app.models.enums import ArtifactOrigin, ProcessingRunStatus
from app.models.processing import ProcessingRun
from app.models.project import Project
from app.schemas.testing import TestSuite
from app.testgen.feedback_loop import (
    FEEDBACK_STAGE,
    DirectFeedbackTestSuite,
    FeedbackBundleUpload,
    FeedbackGenerateRequest,
    FeedbackItemDetail,
    FeedbackUploadResponse,
    build_execution_export_from_feedback,
    build_feedback_prompt_section,
    load_feedback_images,
    redact_sensitive,
)
from app.testgen.schemas import GenerateTestsResponse, TestSuiteVersionSummary
from app.testgen.versioning import append_version, version_summary

router = APIRouter(tags=["feedback-loop"])

DbSession = Annotated[Session, Depends(get_db)]


class FeedbackGenerateResponse(BaseModel):
    feedback_id: str
    mode: Literal["with_approved_flow", "direct_feedback_no_flow"] = "with_approved_flow"
    generation: GenerateTestsResponse | None = None
    test_suite_version: TestSuiteVersionSummary | None = None
    processing_run_id: str | None = None
    attached_images_count: int = 0
    execution_export_suite: dict[str, Any] | None = None


def _origin_of_url(raw_url: Any) -> str:
    txt = str(raw_url or "").strip()
    if not txt:
        return ""
    try:
        parsed = urlparse(txt if "://" in txt else f"https://{txt}")
        if parsed.netloc:
            return f"{parsed.scheme.lower()}://{parsed.netloc.lower()}"
    except Exception:
        return ""
    return ""


def _bundle_targets_different_app(
    db: Session,
    project_id: UUID,
    bundle: dict[str, Any],
) -> bool:
    """Return True if the Phase 2 bundle targets a different site origin than the project's website."""
    bundle_origins: set[str] = set()
    app_origin = _origin_of_url(bundle.get("app_url"))
    if app_origin:
        bundle_origins.add(app_origin)
    for item in bundle.get("playwright_cases") or []:
        if isinstance(item, dict):
            u = item.get("page_url") or (
                (item.get("original_case") or {}).get("url")
                if isinstance(item.get("original_case"), dict)
                else ""
            )
            orig = _origin_of_url(u)
            if orig:
                bundle_origins.add(orig)
    if not bundle_origins:
        return False
    proj = db.get(Project, project_id)
    website_id = getattr(proj, "website_id", None) if proj is not None else None
    if not website_id:
        return False
    try:
        from app.models.website import Website

        site = db.get(Website, website_id)
        site_origin = _origin_of_url(getattr(site, "url", None) or getattr(site, "base_url", None))
        if site_origin and site_origin not in bundle_origins:
            return True
    except Exception:
        return False
    return False


def _load_project_segment_excerpt(
    db: Session, project_id: UUID, limit: int = 120
) -> tuple[str, set[str]]:
    rows = db.execute(
        sa.select(SourceSegment.segment_id, SourceSegment.text)
        .join(Document, SourceSegment.document_id == Document.id)
        .where(Document.project_id == project_id)
        .order_by(Document.created_at.asc(), SourceSegment.ordinal.asc())
        .limit(limit)
    ).all()
    if not rows:
        return "", set()
    lines = ["PROJECT SOURCE DOCUMENTS (cite only these exact segment_id values when relevant):"]
    allowed_ids: set[str] = set()
    total = 0
    for seg_id, text in rows:
        snippet = " ".join(str(text or "").split())[:350]
        line = f"- [{seg_id}] {snippet}"
        if total + len(line) > 16_000:
            lines.append("- ...[additional document segments omitted for prompt budget]")
            break
        lines.append(line)
        allowed_ids.add(str(seg_id))
        total += len(line)
    return "\n".join(lines), allowed_ids


def _generate_direct_from_feedback(
    db: Session,
    *,
    project_id: UUID,
    row: ProcessingRun,
    actor: str,
    service: Any,
    bundle: dict[str, Any],
    feedback_context: str,
    feedback_images: list[LLMImagePart],
    feedback_metadata: dict[str, Any],
) -> FeedbackGenerateResponse:
    """Generate the next TestSuite directly from Phase 2 feedback without requiring an approved flow."""
    settings = get_settings()
    now = datetime.now(UTC)
    gen_run = ProcessingRun(
        project_id=project_id,
        status=ProcessingRunStatus.RUNNING,
        started_at=now,
        input_summary={
            "stage": "feedback_loop_generation",
            "mode": "direct_feedback_no_flow",
            **feedback_metadata,
        },
    )
    db.add(gen_run)
    db.flush()

    same_app = not _bundle_targets_different_app(db, project_id, bundle)
    doc_excerpt, allowed_segment_ids = (
        _load_project_segment_excerpt(db, project_id) if same_app else ("", set())
    )
    has_docs = bool(doc_excerpt)
    has_orig_cases = any(
        isinstance(c, dict) and isinstance(c.get("original_case"), dict) and bool(c.get("original_case"))
        for c in (bundle.get("playwright_cases") or [])
    )
    citation_rule = (
        "When a test case derives from a document segment listed above, copy its exact segment_id "
        "into source_refs. Otherwise leave source_refs as []."
        if has_docs
        else "Leave source_refs as [] (or preserve valid segment IDs from the original case if present); do NOT invent segment IDs."
    )
    preservation_rule = (
        "CRITICAL REPAIR RULE: Preserve the exact existing test cases from PLAYWRIGHT CASES above "
        "(keep each test_id, screen_id, URL, structure, and any already-working steps unchanged). "
        "Analyze ONLY the failure reason, failed step trace, and attached screenshot image(s), and "
        "fix ONLY the broken step(s), locator(s), precondition(s), test_data, or assertion(s). "
        "Do NOT replace the suite with newly invented tests or reference unrelated apps/pages. "
        if has_orig_cases
        else ""
    )
    system_prompt = (
        "You are a senior QA & Test Automation Engineer updating an executable TestSuite "
        "directly from Phase 2 execution feedback (existing test cases, runtime step traces, failures, "
        "passes, API results, k6 metrics, security findings, and attached execution screenshots). "
        f"{preservation_rule}"
        "Return a valid JSON TestSuite matching the provided schema in the exact same structure and format. "
        "Honor the operator's selection mode (failed = repair ONLY broken parts of failed cases; "
        "passed = expand negative/boundary/resilience coverage on passing cases; all = keep passing cases intact and repair failed cases). "
        "Keep every QA case concrete and runnable: realistic target URLs, clear step actions/targets/test_data, "
        "and meaningful expected_result and assertions. "
        "Strict schema rules: if expected_results is provided, expected_results[0] MUST equal expected_result verbatim; "
        "every generated case MUST have status='NOT_RUN', actual_result=null, failure_classification=null; "
        "step_number MUST be sequential starting at 1 (1, 2, 3...) matching step order; "
        "use test_data=null (never empty string '') when a step types nothing. "
        f"{citation_rule}"
    )
    prompt_parts = [
        feedback_context,
        "",
        (
            doc_excerpt
            if has_docs
            else "PROJECT SOURCE DOCUMENTS: Omitted (using the uploaded test cases, errors, and screenshots directly)."
        ),
        "",
        "Produce the updated TestSuite JSON now, preserving the existing cases/format and fixing ONLY the issues diagnosed from the failure reasons and screenshots.",
    ]
    full_prompt = "\n".join(prompt_parts).strip()

    with budget_context(
        settings=settings,
        project_id=project_id,
        run_id=gen_run.id,
        stage="feedback_loop_generation",
    ):
        call_kwargs: dict[str, Any] = {
            "schema": DirectFeedbackTestSuite,
            "prompt": full_prompt,
            "system": system_prompt,
            "model": settings.tests_model(),
            "max_output_tokens": getattr(settings, "testgen_max_output_tokens", None)
            or settings.llm_max_output_tokens,
            "purpose": "feedback_loop_generation",
        }
        if feedback_images:
            call_kwargs["images"] = tuple(feedback_images)
        try:
            result = service.provider.generate_structured(**call_kwargs)
        except LLMError as exc:
            if not exc.details.get(REPAIRABLE_OUTPUT):
                raise
            problems = exc.details.get("output_problems") or []
            problem_lines = [
                f"- {p.get('path', '?')}: {p.get('message', '')}"
                for p in problems[:20]
                if isinstance(p, dict)
            ]
            repair_note = (
                "\n\nREPAIR REQUIRED — your previous output failed schema validation with these errors:\n"
                + ("\n".join(problem_lines) if problem_lines else f"- {exc.message}")
                + "\nFix every error above and return the complete valid TestSuite JSON."
            )
            repair_kwargs: dict[str, Any] = {
                "schema": DirectFeedbackTestSuite,
                "prompt": full_prompt + repair_note,
                "system": system_prompt,
                "model": settings.tests_model(),
                "max_output_tokens": getattr(settings, "testgen_max_output_tokens", None)
                or settings.llm_max_output_tokens,
                "purpose": "feedback_loop_generation_repair",
            }
            if feedback_images:
                repair_kwargs["images"] = tuple(feedback_images)
            result = service.provider.generate_structured(**repair_kwargs)

    raw_suite_dict = result.parsed.model_dump(mode="json")
    for list_key in ("qa", "developer"):
        for case_dict in raw_suite_dict.get(list_key) or []:
            if isinstance(case_dict, dict):
                case_dict["source_refs"] = [
                    ref
                    for ref in (case_dict.get("source_refs") or [])
                    if isinstance(ref, dict) and ref.get("segment_id") in allowed_segment_ids
                ]
    suite = TestSuite.model_validate(raw_suite_dict)
    version = append_version(
        db,
        project_id=project_id,
        suite=suite,
        origin=ArtifactOrigin.AI_GENERATED,
        created_by=ai_author(actor, result.model),
        generation_scope={
            "mode": "direct_feedback_no_flow",
            **feedback_metadata,
        },
    )
    summary_obj = version_summary(version, suite)
    exec_export = build_execution_export_from_feedback(
        suite,
        bundle,
        project_id=str(project_id),
        suite_version_no=version.version_no,
    )

    gen_run.status = ProcessingRunStatus.SUCCEEDED
    gen_run.completed_at = datetime.now(UTC)
    gen_run.test_case_version_id = version.id

    updated_summary = dict(row.input_summary or {})
    updated_summary["feedback_status"] = "generated"
    updated_summary["generation_mode"] = "direct_feedback_no_flow"
    updated_summary["generated_version_id"] = str(version.id)
    updated_summary["generated_version_no"] = version.version_no
    updated_summary["generation_run_id"] = str(gen_run.id)
    updated_summary["attached_images_count"] = len(feedback_images)
    if exec_export is not None:
        updated_summary["generated_execution_export"] = exec_export
    row.input_summary = updated_summary
    row.test_case_version_id = version.id
    db.commit()

    return FeedbackGenerateResponse(
        feedback_id=str(row.id),
        mode="direct_feedback_no_flow",
        generation=None,
        test_suite_version=summary_obj,
        processing_run_id=str(gen_run.id),
        attached_images_count=len(feedback_images),
        execution_export_suite=exec_export,
    )


def _get_project(db: Session, project_id: UUID) -> Project:
    project = db.get(Project, project_id)
    if project is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"project {project_id} not found")
    return project


def _get_feedback_row(db: Session, project_id: UUID, feedback_id: UUID) -> ProcessingRun:
    row = db.execute(
        sa.select(ProcessingRun).where(
            ProcessingRun.id == feedback_id,
            ProcessingRun.project_id == project_id,
            ProcessingRun.input_summary["stage"].astext == FEEDBACK_STAGE,
        )
    ).scalar_one_or_none()
    if row is None:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND,
            f"feedback loop entry {feedback_id} not found for project {project_id}",
        )
    return row


def _row_to_detail(row: ProcessingRun) -> FeedbackItemDetail:
    summary = row.input_summary or {}
    bundle = summary.get("bundle") if isinstance(summary.get("bundle"), dict) else {}
    return FeedbackItemDetail(
        feedback_id=str(row.id),
        project_id=str(row.project_id),
        source_run_id=str(summary.get("source_run_id") or bundle.get("source_run_id") or ""),
        selection_mode=summary.get("selection_mode") or bundle.get("selection_mode") or "failed",
        iteration_no=int(summary.get("iteration_no") or bundle.get("iteration_no") or 1),
        next_iteration_no=int(
            summary.get("next_iteration_no") or bundle.get("next_iteration_no") or 2
        ),
        baseline_run_id=summary.get("baseline_run_id") or bundle.get("baseline_run_id"),
        parent_run_id=summary.get("parent_run_id") or bundle.get("parent_run_id"),
        all_engines_completed=bool(summary.get("all_engines_completed", True)),
        counts=summary.get("counts") if isinstance(summary.get("counts"), dict) else {},
        status=str(summary.get("feedback_status") or "uploaded"),
        generated_version_id=summary.get("generated_version_id"),
        generated_version_no=summary.get("generated_version_no"),
        generation_run_id=summary.get("generation_run_id"),
        notes=summary.get("notes"),
        created_by=summary.get("created_by"),
        created_at=row.created_at.isoformat() if row.created_at else None,
        bundle=bundle,
        generated_execution_export=summary.get("generated_execution_export")
        if isinstance(summary.get("generated_execution_export"), dict)
        else None,
    )


@router.post(
    "/projects/{project_id}/feedback-loop/upload",
    response_model=FeedbackUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Store a redacted Phase 2 execution feedback bundle (no LLM call)",
)
def upload_feedback_loop(
    request: Request,
    project_id: UUID,
    payload: FeedbackBundleUpload,
    db: DbSession,
) -> FeedbackUploadResponse:
    """Persist a feedback bundle into `processing_runs` without spending any LLM tokens."""
    _get_project(db, project_id)
    if payload.require_all_engines and not payload.all_engines_completed:
        pending = ", ".join(payload.pending_engines) if payload.pending_engines else "unknown"
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            f"All enabled execution engines must finish before entering the feedback loop (pending: {pending}).",
        )

    actor = acting_as(request, payload.created_by)
    redacted_bundle = redact_sensitive(
        payload.model_dump(
            mode="json",
            exclude={"require_all_engines", "created_by"},
        )
    )
    now = datetime.now(UTC)
    row = ProcessingRun(
        project_id=project_id,
        status=ProcessingRunStatus.SUCCEEDED,
        started_at=now,
        completed_at=now,
        input_summary={
            "stage": FEEDBACK_STAGE,
            "feedback_status": "uploaded",
            "source_run_id": payload.source_run_id,
            "selection_mode": payload.selection_mode,
            "iteration_no": payload.iteration_no,
            "next_iteration_no": payload.next_iteration_no,
            "baseline_run_id": payload.baseline_run_id or payload.source_run_id,
            "parent_run_id": payload.parent_run_id,
            "all_engines_completed": payload.all_engines_completed,
            "counts": redacted_bundle.get("counts") or {},
            "notes": redacted_bundle.get("notes"),
            "created_by": actor,
            "bundle": redacted_bundle,
        },
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return FeedbackUploadResponse(
        feedback_id=str(row.id),
        project_id=str(project_id),
        source_run_id=payload.source_run_id,
        selection_mode=payload.selection_mode,
        iteration_no=payload.iteration_no,
        next_iteration_no=payload.next_iteration_no,
        baseline_run_id=payload.baseline_run_id or payload.source_run_id,
        all_engines_completed=payload.all_engines_completed,
        counts=redacted_bundle.get("counts") or {},
        status="uploaded",
        created_at=row.created_at.isoformat() if row.created_at else None,
    )


@router.get(
    "/projects/{project_id}/feedback-loop",
    response_model=list[FeedbackItemDetail],
    summary="List uploaded execution feedback loop entries for a project",
)
def list_feedback_loops(project_id: UUID, db: DbSession) -> list[FeedbackItemDetail]:
    _get_project(db, project_id)
    rows = db.execute(
        sa.select(ProcessingRun)
        .where(
            ProcessingRun.project_id == project_id,
            ProcessingRun.input_summary["stage"].astext == FEEDBACK_STAGE,
        )
        .order_by(ProcessingRun.created_at.desc())
    ).scalars().all()
    return [_row_to_detail(r) for r in rows]


@router.get(
    "/projects/{project_id}/feedback-loop/{feedback_id}",
    response_model=FeedbackItemDetail,
    summary="Get one uploaded execution feedback loop entry",
)
def get_feedback_loop(
    project_id: UUID,
    feedback_id: UUID,
    db: DbSession,
) -> FeedbackItemDetail:
    _get_project(db, project_id)
    row = _get_feedback_row(db, project_id, feedback_id)
    return _row_to_detail(row)


@router.post(
    "/projects/{project_id}/feedback-loop/{feedback_id}/generate",
    response_model=FeedbackGenerateResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Generate next-iteration test suite seeded with uploaded execution feedback",
)
def generate_from_feedback_loop(
    request: Request,
    project_id: UUID,
    feedback_id: UUID,
    payload: FeedbackGenerateRequest,
    db: DbSession,
    service: TestGenService,
) -> FeedbackGenerateResponse:
    """Explicitly run Phase 1 test generation using a stored feedback bundle.

    This calls the configured LLM provider (subject to budget and traceability
    gates) — it is never triggered automatically by uploading feedback.
    """
    _get_project(db, project_id)
    row = _get_feedback_row(db, project_id, feedback_id)
    actor = acting_as(request, payload.created_by)
    summary = dict(row.input_summary or {})
    bundle = summary.get("bundle") if isinstance(summary.get("bundle"), dict) else {}

    settings = get_settings()
    feedback_images, image_labels = load_feedback_images(
        bundle,
        execution_base_url=settings.execution_base_url or "",
    )
    feedback_context = build_feedback_prompt_section(
        bundle,
        attached_image_labels=image_labels,
    )
    feedback_metadata = {
        "feedback_id": str(row.id),
        "source_run_id": summary.get("source_run_id"),
        "selection_mode": summary.get("selection_mode"),
        "iteration_no": summary.get("iteration_no"),
        "next_iteration_no": summary.get("next_iteration_no"),
        "baseline_run_id": summary.get("baseline_run_id"),
        "counts": summary.get("counts") or {},
        "attached_images_count": len(feedback_images),
    }

    has_approved_flow = True
    try:
        FlowApprovalService().approved_flow(db, project_id=project_id)
    except NotFoundError:
        has_approved_flow = False

    use_direct_feedback = (not has_approved_flow) or _bundle_targets_different_app(
        db, project_id, bundle
    )
    if use_direct_feedback:
        try:
            return _generate_direct_from_feedback(
                db,
                project_id=project_id,
                row=row,
                actor=actor,
                service=service,
                bundle=bundle,
                feedback_context=feedback_context,
                feedback_images=feedback_images,
                feedback_metadata=feedback_metadata,
            )
        except AppError as exc:
            db.rollback()
            raise as_http_error(exc) from exc

    try:
        with recording_failure(db, service):
            generation = service.generate(
                db,
                project_id=project_id,
                created_by=actor,
                screen_ids=payload.screen_ids,
                feedback_context=feedback_context,
                feedback_metadata=feedback_metadata,
                feedback_images=feedback_images or None,
            )
            # Re-fetch after flush so we update the feedback record cleanly inside the same transaction.
            ver_row = db.get(TestCaseVersion, generation.test_suite_version.id)
            suite_obj = TestSuite.model_validate(ver_row.artifact) if ver_row else None
            exec_export = (
                build_execution_export_from_feedback(
                    suite_obj,
                    bundle,
                    project_id=str(project_id),
                    suite_version_no=generation.test_suite_version.version_no,
                )
                if suite_obj is not None
                else None
            )
            updated_summary = dict(row.input_summary or {})
            updated_summary["feedback_status"] = "generated"
            updated_summary["generation_mode"] = "with_approved_flow"
            updated_summary["generated_version_id"] = str(generation.test_suite_version.id)
            updated_summary["generated_version_no"] = generation.test_suite_version.version_no
            updated_summary["generation_run_id"] = str(generation.processing_run_id)
            updated_summary["attached_images_count"] = len(feedback_images)
            if exec_export is not None:
                updated_summary["generated_execution_export"] = exec_export
            row.input_summary = updated_summary
            row.test_case_version_id = generation.test_suite_version.id
            db.commit()
    except AppError as exc:
        raise as_http_error(exc) from exc

    return FeedbackGenerateResponse(
        feedback_id=str(feedback_id),
        mode="with_approved_flow",
        generation=generation,
        test_suite_version=generation.test_suite_version,
        processing_run_id=str(generation.processing_run_id),
        attached_images_count=len(feedback_images),
        execution_export_suite=exec_export,
    )
