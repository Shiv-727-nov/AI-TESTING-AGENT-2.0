"""Pure contracts, redaction, and prompt builder for the Execution Feedback Loop.

Receives redacted execution bundles produced by Phase 2 (`GET /runs/{run_id}/feedback-bundle`)
covering Playwright, REST API, k6 performance, Security/ZAP findings, and screenshot references.
Stays pure (no DB, no network, no LLM SDK, no LangChain dependency) so tests run
deterministically with zero paid API calls.
"""

from __future__ import annotations

import copy
import json
import re
import urllib.request
from typing import Any, ClassVar, Literal
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.llm.base import LLMImagePart
from app.schemas.testing import TestSuite

FEEDBACK_STAGE = "feedback_loop"
FEEDBACK_HEADING = "EXECUTION FEEDBACK LOOP CONTEXT"
MAX_FEEDBACK_PROMPT_CHARS = 36_000
MAX_FEEDBACK_IMAGES = 8
MAX_FEEDBACK_IMAGE_BYTES = 1_500_000
MAX_FEEDBACK_TOTAL_IMAGE_BYTES = 6_000_000

FeedbackSelectionMode = Literal["failed", "passed", "all"]

_SENSITIVE_KEY_RE = re.compile(
    r"(password|passwd|secret|token|cookie|authorization|api_key|apikey|storage_state|otp|totp)",
    re.IGNORECASE,
)
_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-+/=]+", re.IGNORECASE)


def redact_sensitive(value: Any) -> Any:
    """Recursively remove sensitive credential fields and bearer tokens."""
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for k, v in value.items():
            if _SENSITIVE_KEY_RE.search(str(k)):
                continue
            cleaned[str(k)] = redact_sensitive(v)
        return cleaned
    if isinstance(value, list):
        return [redact_sensitive(item) for item in value]
    if isinstance(value, str):
        return _BEARER_RE.sub(r"\1[REDACTED]", value)
    return value


class FeedbackScreenshotRef(BaseModel):
    model_config = ConfigDict(extra="ignore")

    test_id: str = ""
    url: str
    label: str | None = None
    step: int | str | None = None


class FeedbackEngineCompletion(BaseModel):
    model_config = ConfigDict(extra="ignore")

    enabled: bool = True
    status: str = "unknown"
    engine_mode: str = "unknown"
    finished: bool = False


class FeedbackTestOutcome(BaseModel):
    model_config = ConfigDict(extra="ignore")

    test_id: str
    name: str | None = None
    status: str
    browser: str = "chromium"
    page_url: str | None = None
    error: str | None = None
    failure_classification: str = "none"
    duration_ms: float | None = None
    steps: list[dict[str, Any]] = Field(default_factory=list)
    screenshots: list[str] = Field(default_factory=list)
    original_case: dict[str, Any] | None = None


class FeedbackApiOutcome(BaseModel):
    model_config = ConfigDict(extra="ignore")

    test_id: str = ""
    name: str | None = None
    method: str = "GET"
    url: str = ""
    status: str = "unknown"
    status_code: int | None = None
    response_time_ms: float | None = None
    error: str | None = None


class FeedbackK6Summary(BaseModel):
    model_config = ConfigDict(extra="ignore")

    status: str = "not_run"
    engine_mode: str = "unknown"
    total_requests: int | None = None
    avg_response_time: float | None = None
    p50_response_time: float | None = None
    p90_response_time: float | None = None
    p95_response_time: float | None = None
    max_response_time: float | None = None
    error_rate: float | None = None
    requests_per_sec: float | None = None
    threshold_checks: list[dict[str, Any]] = Field(default_factory=list)
    targets_tested: list[str] = Field(default_factory=list)
    error: str | None = None


class FeedbackSecurityFinding(BaseModel):
    model_config = ConfigDict(extra="ignore")

    risk_level: str = "Low"
    confidence: str | None = None
    description: str
    affected_url: str = ""
    cwe_id: str | None = None
    owasp_category: str | None = None
    owasp_ref: str | None = None
    scope: str | None = None
    remediation: str | None = None


class FeedbackSecuritySummary(BaseModel):
    model_config = ConfigDict(extra="ignore")

    status: str = "not_run"
    engine_mode: str = "unknown"
    active_scan_executed: bool = False
    findings_count: int = 0
    findings: list[FeedbackSecurityFinding] = Field(default_factory=list)
    scan_limitations: list[str] = Field(default_factory=list)
    error: str | None = None


class FeedbackBundleUpload(BaseModel):
    """Inbound payload from Phase 2 `GET /runs/{run_id}/feedback-bundle`."""

    model_config = ConfigDict(extra="ignore")

    source_run_id: str = Field(min_length=1, max_length=128)
    app_url: str = ""
    run_status: str = ""
    completeness_status: str = "complete"
    selection_mode: FeedbackSelectionMode
    iteration_no: int = Field(default=1, ge=1, le=1000)
    next_iteration_no: int = Field(default=2, ge=2, le=1001)
    baseline_run_id: str | None = None
    parent_run_id: str | None = None
    suite_version_no: int | None = None
    all_engines_completed: bool = True
    pending_engines: list[str] = Field(default_factory=list)
    engine_completion: dict[str, FeedbackEngineCompletion] = Field(default_factory=dict)
    counts: dict[str, Any] = Field(default_factory=dict)
    playwright_cases: list[FeedbackTestOutcome] = Field(default_factory=list)
    api_cases: list[FeedbackApiOutcome] = Field(default_factory=list)
    k6_summary: FeedbackK6Summary = Field(default_factory=FeedbackK6Summary)
    security_summary: FeedbackSecuritySummary = Field(default_factory=FeedbackSecuritySummary)
    screenshots: list[FeedbackScreenshotRef] = Field(default_factory=list)
    source_suite_meta: dict[str, Any] | None = None
    notes: str | None = Field(default=None, max_length=2000)
    created_by: str | None = Field(default=None, max_length=255)
    require_all_engines: bool = True


class FeedbackUploadResponse(BaseModel):
    feedback_id: str
    project_id: str
    source_run_id: str
    selection_mode: FeedbackSelectionMode
    iteration_no: int
    next_iteration_no: int
    baseline_run_id: str | None = None
    all_engines_completed: bool
    counts: dict[str, Any]
    status: str
    created_at: str | None = None


class FeedbackItemDetail(BaseModel):
    feedback_id: str
    project_id: str
    source_run_id: str
    selection_mode: FeedbackSelectionMode
    iteration_no: int
    next_iteration_no: int
    baseline_run_id: str | None = None
    parent_run_id: str | None = None
    all_engines_completed: bool
    counts: dict[str, Any]
    status: str
    generated_version_id: str | None = None
    generated_version_no: int | None = None
    generation_run_id: str | None = None
    notes: str | None = None
    created_by: str | None = None
    created_at: str | None = None
    bundle: dict[str, Any]
    generated_execution_export: dict[str, Any] | None = None


class FeedbackGenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    created_by: str | None = Field(default=None, max_length=255)
    screen_ids: list[str] | None = None


def _truncate_text(text: str, limit: int = 240) -> str:
    clean = " ".join(str(text or "").split())
    if len(clean) <= limit:
        return clean
    return f"{clean[: limit - 3]}..."


def _prioritize_screenshot_refs(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    """Order failure/error screenshots first so they stay within the multimodal cap."""
    raw = bundle.get("screenshots") or []
    refs: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or "").strip()
        if not url or url in seen:
            continue
        seen.add(url)
        refs.append(item)

    def _priority(ref: dict[str, Any]) -> tuple[int, str]:
        url_low = str(ref.get("url") or "").lower()
        if "failure.png" in url_low or "_error." in url_low or "error.png" in url_low:
            return (0, url_low)
        if "_after." in url_low:
            return (1, url_low)
        return (2, url_low)

    refs.sort(key=_priority)
    return refs


def load_feedback_images(
    bundle: dict[str, Any],
    *,
    execution_base_url: str,
    max_images: int = MAX_FEEDBACK_IMAGES,
    max_bytes_per_image: int = MAX_FEEDBACK_IMAGE_BYTES,
    max_total_bytes: int = MAX_FEEDBACK_TOTAL_IMAGE_BYTES,
    timeout_seconds: float = 5.0,
) -> tuple[list[LLMImagePart], list[str]]:
    """Fetch bounded PNG/JPEG screenshots strictly from the configured execution service.

    Never reads arbitrary hosts or traverses outside `/evidence/runs/`.
    """
    base = str(execution_base_url or "").strip().rstrip("/")
    if not base:
        return [], []
    parsed_base = urlparse(base)
    if parsed_base.scheme not in ("http", "https") or not parsed_base.netloc:
        return [], []

    images: list[LLMImagePart] = []
    labels: list[str] = []
    total_bytes = 0

    for ref in _prioritize_screenshot_refs(bundle):
        if len(images) >= max_images or total_bytes >= max_total_bytes:
            break
        raw_url = str(ref.get("url") or "").strip()
        parsed_ref = urlparse(raw_url)
        if parsed_ref.scheme or parsed_ref.netloc:
            continue
        if not raw_url.startswith("/evidence/runs/"):
            continue
        path_parts = parsed_ref.path.split("/")
        if any(part in ("", ".", "..") for part in path_parts[1:]):
            continue

        fetch_url = f"{base}{parsed_ref.path}"
        try:
            req = urllib.request.Request(fetch_url, method="GET")
            with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
                ct = (resp.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
                if ct not in ("image/png", "image/jpeg", "image/jpg"):
                    if parsed_ref.path.lower().endswith(".png"):
                        ct = "image/png"
                    elif parsed_ref.path.lower().endswith((".jpg", ".jpeg")):
                        ct = "image/jpeg"
                    else:
                        continue
                if ct == "image/jpg":
                    ct = "image/jpeg"
                data = resp.read(max_bytes_per_image + 1)
        except Exception:
            continue

        if not data or len(data) > max_bytes_per_image:
            continue
        if total_bytes + len(data) > max_total_bytes:
            break

        test_id = str(ref.get("test_id") or "").strip()
        fname = path_parts[-1]
        label = f"{test_id}:{fname}" if test_id else fname
        images.append(LLMImagePart(data=data, mime_type=ct, label=label))
        labels.append(f"{label} ({parsed_ref.path})")
        total_bytes += len(data)

    return images, labels


def build_feedback_prompt_section(
    bundle: dict[str, Any],
    *,
    max_chars: int = MAX_FEEDBACK_PROMPT_CHARS,
    attached_image_labels: list[str] | None = None,
) -> str:
    """Format a bounded, redacted execution-feedback section for test generation."""
    safe = redact_sensitive(bundle)
    selection = str(safe.get("selection_mode") or "failed").lower()
    source_run_id = str(safe.get("source_run_id") or "")
    iteration_no = safe.get("iteration_no") or 1
    next_iteration = safe.get("next_iteration_no") or (int(iteration_no) + 1)

    if selection == "failed":
        focus_instruction = (
            "Focus strictly on repairing the FAILED cases below using ONLY each existing test case "
            "(its steps, selectors, preconditions, and expected outcomes), its runtime error / failed step trace, "
            "and the attached screenshot(s). Keep already-correct cases, IDs, titles, steps, and format intact, and "
            "fix ONLY what the failure reason and screenshot show is broken — never weaken assertions or invent unrelated apps."
        )
    elif selection == "passed":
        focus_instruction = (
            "Focus on hardening and expanding coverage around the PASSED cases below: "
            "add boundary, negative, validation, and resilience checks consistent with the existing cases and screenshots."
        )
    else:
        focus_instruction = (
            "Review BOTH passed and failed cases below: keep working steps/cases intact in the same format, "
            "fix ONLY broken parts diagnosed from failures and screenshots, and keep coverage faithful to the existing suite."
        )

    has_original_cases = any(
        isinstance(c, dict) and isinstance(c.get("original_case"), dict) and bool(c.get("original_case"))
        for c in (safe.get("playwright_cases") or [])
    )
    grounding_line = (
        "Grounding rule: Analyze each existing test case, its execution error, and the attached screenshot(s). "
        "Keep the exact same test cases, IDs, URLs, and template structure; repair ONLY broken locators, preconditions, test data, or assertions."
        if has_original_cases
        else (
            "Grounding rule: Execution feedback is runtime evidence only. "
            "Every test case you generate MUST still cite only segment IDs from SOURCE SEGMENTS "
            "and screens from APPROVED FLOW; do not invent undocumented screens or features."
        )
    )

    lines: list[str] = [
        f"Source run: {source_run_id} (iteration {iteration_no} -> generating iteration {next_iteration})",
        f"Selection mode: {selection}",
        f"Goal: {focus_instruction}",
        grounding_line,
    ]

    notes = safe.get("notes")
    if isinstance(notes, str) and notes.strip():
        lines.append(f"Operator notes: {_truncate_text(notes, 400)}")

    engine_completion = safe.get("engine_completion")
    if isinstance(engine_completion, dict) and engine_completion:
        summary_bits = []
        for eng, state in engine_completion.items():
            if isinstance(state, dict):
                summary_bits.append(
                    f"{eng}={state.get('status', 'unknown')} ({state.get('engine_mode', 'unknown')})"
                )
        if summary_bits:
            lines.append("Engines completed: " + ", ".join(summary_bits))

    if not has_original_cases:
        lines.append(
            "Document grounding: ALL uploaded project documents (SOURCE SEGMENTS) and the APPROVED FLOW "
            "above remain the authority. Combine those documents with the existing test cases, runtime "
            "failures/passes, and attached screenshot images below when generating the next suite version."
        )
    else:
        lines.append(
            "Surgical repair rule: Do NOT rewrite working cases or switch to a different website/feature. "
            "Keep the EXACT existing test_id values (NEVER append -R1 or rename IDs), exact URLs, and "
            "JSON template structure, fixing ONLY the failing step/assertion/precondition identified in the error and screenshot. "
            "Inspect the attached screenshots closely: use ONLY exact visible button/link/card labels printed on screen "
            "(NEVER append extra words like 'option', 'button', 'card', or 'field' unless printed verbatim on screen). "
            "If a Back/history navigation test failed after deep-linking directly into a sub-page on step 1, "
            "prepend visiting the entry/home page first and clicking into the sub-page before clicking Back."
        )
    if attached_image_labels:
        lines.append(
            f"Attached multimodal screenshots ({len(attached_image_labels)} image(s) included alongside this prompt): "
            + ", ".join(attached_image_labels)
        )

    pw_cases = safe.get("playwright_cases") or []
    lines.append("")
    lines.append(f"PLAYWRIGHT CASES ({len(pw_cases)} selected):")
    if not pw_cases:
        lines.append("- None selected.")
    else:
        for case in pw_cases[:50]:
            if not isinstance(case, dict):
                continue
            tid = case.get("test_id") or "?"
            name = _truncate_text(case.get("name") or tid, 120)
            status = case.get("status") or "unknown"
            classification = case.get("failure_classification") or "none"
            page_url = case.get("page_url") or ""
            dur = case.get("duration_ms")
            meta_bits = [status, classification]
            if page_url:
                meta_bits.append(f"url={_truncate_text(page_url, 120)}")
            if dur is not None:
                meta_bits.append(f"{dur}ms")
            lines.append(f"- [{tid}] ({', '.join(meta_bits)}) {name}")
            orig = case.get("original_case")
            if isinstance(orig, dict) and orig:
                orig_steps = orig.get("steps") or []
                orig_exp = orig.get("expected") or orig.get("assertions") or []
                orig_url = orig.get("url") or orig.get("target_url") or ""
                lines.append(
                    f"  Existing case: title={_truncate_text(orig.get('title') or orig.get('name') or name, 120)} "
                    f"url={_truncate_text(orig_url, 160) or 'n/a'} "
                    f"screen={orig.get('screen_id') or 'n/a'} "
                    f"category={orig.get('category') or 'n/a'} "
                    f"preconditions={_truncate_text(json.dumps(orig.get('preconditions') or [], default=str), 220)}"
                )
                if orig_steps:
                    lines.append(
                        "  Existing steps: "
                        + _truncate_text(json.dumps(orig_steps[:16], default=str), 1000)
                    )
                if orig_exp:
                    lines.append(
                        "  Existing expected/assertions: "
                        + _truncate_text(json.dumps(orig_exp[:12], default=str), 700)
                    )
            err = case.get("error")
            if err:
                lines.append(f"  Error: {_truncate_text(err, 320)}")
            steps_list = [s for s in (case.get("steps") or []) if isinstance(s, dict)]
            if steps_list:
                step_summaries = []
                for s in steps_list[:12]:
                    st_stat = str(s.get("status") or "unknown")
                    st_err = f" err={_truncate_text(s['error'], 120)}" if s.get("error") else ""
                    step_summaries.append(
                        f"#{s.get('step', '?')} {s.get('action', 'step')}={st_stat}{st_err}"
                    )
                lines.append("  Step execution trace: " + " | ".join(step_summaries))
            shots = case.get("screenshots") or []
            if shots:
                lines.append(
                    f"  Evidence screenshots ({len(shots)}): "
                    + ", ".join(str(u) for u in shots[:6])
                )

    api_cases = safe.get("api_cases") or []
    if api_cases:
        lines.append("")
        lines.append(f"REST API CASES ({len(api_cases)} selected):")
        for item in api_cases[:25]:
            if not isinstance(item, dict):
                continue
            lines.append(
                f"- [{item.get('test_id') or '?'}] {item.get('method', 'GET')} "
                f"{_truncate_text(item.get('url') or '', 100)} -> "
                f"status={item.get('status')} http={item.get('status_code')}"
            )
            if item.get("error"):
                lines.append(f"  Error: {_truncate_text(item['error'], 180)}")

    k6 = safe.get("k6_summary")
    if isinstance(k6, dict):
        lines.append("")
        lines.append(
            "PERFORMANCE (k6): "
            f"status={k6.get('status')} mode={k6.get('engine_mode')} "
            f"reqs={k6.get('total_requests')} avg_ms={k6.get('avg_response_time')} "
            f"p95_ms={k6.get('p95_response_time')} error_rate={k6.get('error_rate')}"
        )
        if k6.get("error"):
            lines.append(f"  k6 error: {_truncate_text(k6['error'], 200)}")

    sec = safe.get("security_summary")
    if isinstance(sec, dict):
        findings = sec.get("findings") or []
        lines.append("")
        lines.append(
            f"SECURITY (ZAP / HTTP Audit): status={sec.get('status')} "
            f"mode={sec.get('engine_mode')} findings={len(findings)}"
        )
        for finding in findings[:15]:
            if not isinstance(finding, dict):
                continue
            lines.append(
                f"- [{finding.get('risk_level', 'Low')}] "
                f"{_truncate_text(finding.get('description') or 'Finding', 150)} "
                f"({_truncate_text(finding.get('affected_url') or '', 100)})"
            )
        if sec.get("error"):
            lines.append(f"  Security error: {_truncate_text(sec['error'], 200)}")

    text = "\n".join(lines).strip()
    if len(text) > max_chars:
        suffix = "\n...[feedback truncated for budget]"
        return f"{text[: max(0, max_chars - len(suffix))]}{suffix}"
    return text


_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:\-]*$")
_INVALID_ID_CHARS_RE = re.compile(r"[^A-Za-z0-9_.:\-]+")


def _sanitize_identifier(value: Any, fallback: str) -> str:
    raw = str(value or "").strip()
    cleaned = _INVALID_ID_CHARS_RE.sub("_", raw)
    cleaned = re.sub(r"^[^A-Za-z0-9]+", "", cleaned)
    cleaned = cleaned[:64]
    if cleaned and _IDENTIFIER_RE.fullmatch(cleaned):
        return cleaned
    return fallback[:64]


def _blank_to_none(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    return value


def _clean_str_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    out: list[str] = []
    for item in value:
        if isinstance(item, str):
            stripped = item.strip()
            if stripped:
                out.append(stripped)
    return out


def _normalize_source_refs(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    out: list[dict[str, Any]] = []
    for ref in value:
        if not isinstance(ref, dict):
            continue
        seg_id = str(ref.get("segment_id") or "").strip()
        if seg_id and len(seg_id) <= 64 and _IDENTIFIER_RE.fullmatch(seg_id):
            cleaned_ref = dict(ref)
            cleaned_ref["segment_id"] = seg_id
            out.append(cleaned_ref)
    return out


def _unique_test_id(candidate: str, seen: set[str]) -> str:
    if candidate not in seen:
        seen.add(candidate)
        return candidate
    suffix_num = 2
    while True:
        suffix = f"_{suffix_num}"
        base = candidate[: max(1, 64 - len(suffix))]
        alt = f"{base}{suffix}"
        if alt not in seen:
            seen.add(alt)
            return alt
        suffix_num += 1


def normalize_direct_feedback_suite_payload(raw: Any) -> Any:
    """Repair deterministic cross-field quirks from LLM-generated direct feedback suites."""
    if not isinstance(raw, dict):
        return raw

    data = copy.deepcopy(raw)
    seen_ids: set[str] = set()

    raw_qa = data.get("qa")
    qa_out: list[Any] = []
    if isinstance(raw_qa, list):
        for idx, item in enumerate(raw_qa):
            if not isinstance(item, dict):
                qa_out.append(item)
                continue
            case = dict(item)
            case["test_id"] = _unique_test_id(
                _sanitize_identifier(case.get("test_id"), f"TC_{idx + 1}"), seen_ids
            )
            case["screen_id"] = _sanitize_identifier(case.get("screen_id"), "home")

            # Keep expected_result and expected_results[0] in exact agreement.
            exp_res_clean = _clean_str_list(case.get("expected_results"))
            raw_exp = case.get("expected_result")
            exp_str = raw_exp.strip() if isinstance(raw_exp, str) else ""
            if not exp_str and exp_res_clean:
                exp_str = exp_res_clean[0]
            if exp_str:
                case["expected_result"] = exp_str
                if exp_res_clean:
                    case["expected_results"] = [
                        exp_str,
                        *[r for r in exp_res_clean if r != exp_str],
                    ]
                else:
                    case["expected_results"] = [exp_str]
            elif exp_res_clean:
                case["expected_results"] = exp_res_clean

            # Ensure primary category is present in test_type when test_type is non-empty.
            category = case.get("category")
            test_type = case.get("test_type")
            if isinstance(test_type, list) and test_type:
                cat_str = category.value if hasattr(category, "value") else category
                if isinstance(cat_str, str) and cat_str.strip():
                    cat_val = cat_str.strip()
                    tt_vals = [
                        (t.value if hasattr(t, "value") else t) for t in test_type
                    ]
                    if cat_val not in tt_vals:
                        case["test_type"] = [cat_val, *[t for t in tt_vals if t != cat_val]]

            # Newly generated cases have not been executed yet.
            case["status"] = "NOT_RUN"
            case["actual_result"] = None
            case["failure_classification"] = None

            for opt_key in ("objective", "requirement_reference", "application_area", "test_level"):
                if opt_key in case:
                    case[opt_key] = _blank_to_none(case[opt_key])

            # Normalize steps: sequential 1-based step_number, blank target -> None, "" data -> None.
            steps = case.get("steps")
            if isinstance(steps, list):
                norm_steps: list[Any] = []
                for s_idx, step in enumerate(steps):
                    if not isinstance(step, dict):
                        norm_steps.append(step)
                        continue
                    s_copy = dict(step)
                    s_copy["step_number"] = s_idx + 1
                    if "target" in s_copy:
                        s_copy["target"] = _blank_to_none(s_copy["target"])
                    if s_copy.get("test_data") == "":
                        s_copy["test_data"] = None
                    if s_copy.get("input") == "":
                        s_copy["input"] = None
                    norm_steps.append(s_copy)
                case["steps"] = norm_steps

            for list_key in ("preconditions", "evidence_required", "cleanup", "tags", "notes"):
                if list_key in case:
                    case[list_key] = _clean_str_list(case[list_key])

            # Normalize assertions.
            assertions = case.get("assertions")
            if isinstance(assertions, list):
                norm_assertions: list[dict[str, Any]] = []
                for ast in assertions:
                    if not isinstance(ast, dict):
                        continue
                    text_val = _blank_to_none(ast.get("assertion"))
                    if not text_val:
                        continue
                    method = _blank_to_none(ast.get("verification_method")) or "UI"
                    norm_assertions.append(
                        {"assertion": text_val, "verification_method": method}
                    )
                case["assertions"] = norm_assertions

            # Normalize optional risk assessment.
            risk = case.get("risk")
            if isinstance(risk, dict):
                impact = _blank_to_none(risk.get("impact"))
                likelihood = _blank_to_none(risk.get("likelihood"))
                rationale = _blank_to_none(risk.get("rationale"))
                if impact and likelihood and rationale:
                    case["risk"] = {
                        "impact": impact,
                        "likelihood": likelihood,
                        "rationale": rationale,
                    }
                else:
                    case["risk"] = None

            # Normalize optional automation assessment.
            automation = case.get("automation")
            if isinstance(automation, dict):
                auto_copy = dict(automation)
                if "suggested_tool" in auto_copy:
                    auto_copy["suggested_tool"] = _blank_to_none(auto_copy["suggested_tool"])
                if "automation_notes" in auto_copy:
                    auto_copy["automation_notes"] = _blank_to_none(
                        auto_copy["automation_notes"]
                    )
                case["automation"] = auto_copy

            # Normalize optional case-level test_data.
            case_td = case.get("test_data")
            if isinstance(case_td, dict):
                desc = _blank_to_none(case_td.get("description"))
                values = case_td.get("values") if isinstance(case_td.get("values"), dict) else {}
                secret_refs = _clean_str_list(case_td.get("secret_references"))
                if desc:
                    case["test_data"] = {
                        "description": desc,
                        "values": values,
                        "secret_references": secret_refs,
                    }
                elif values or secret_refs:
                    case["test_data"] = {
                        "description": "Case test data",
                        "values": values,
                        "secret_references": secret_refs,
                    }
                else:
                    case["test_data"] = None

            case["source_refs"] = _normalize_source_refs(case.get("source_refs"))
            qa_out.append(case)
        data["qa"] = qa_out

    raw_dev = data.get("developer")
    dev_out: list[Any] = []
    if isinstance(raw_dev, list):
        has_qa = bool(qa_out)
        for idx, item in enumerate(raw_dev):
            if not isinstance(item, dict):
                dev_out.append(item)
                continue
            dev = dict(item)
            dev["test_id"] = _unique_test_id(
                _sanitize_identifier(dev.get("test_id"), f"DEV_{idx + 1}"), seen_ids
            )
            if "screen_id" in dev:
                cleaned_sid = _blank_to_none(dev.get("screen_id"))
                dev["screen_id"] = (
                    _sanitize_identifier(cleaned_sid, "home") if cleaned_sid else None
                )
            for opt_key in ("component", "function_under_test", "framework", "file_path_hint"):
                if opt_key in dev:
                    dev[opt_key] = _blank_to_none(dev[opt_key])
            dev["status"] = "NOT_RUN"
            for list_key in ("setup", "assertions", "mocks_needed"):
                if list_key in dev:
                    dev[list_key] = _clean_str_list(dev[list_key])
            if not dev.get("assertions"):
                if has_qa:
                    continue
                dev["assertions"] = ["Verify expected behavior"]
            dev["source_refs"] = _normalize_source_refs(dev.get("source_refs"))
            dev_out.append(dev)
        data["developer"] = dev_out

    return data


class DirectFeedbackTestSuite(TestSuite):
    """TestSuite variant for direct feedback-loop generation that normalizes LLM cross-field quirks."""

    __test__: ClassVar[bool] = False

    @model_validator(mode="before")
    @classmethod
    def _normalize_llm_payload(cls, data: Any) -> Any:
        return normalize_direct_feedback_suite_payload(data)


_STEP_ACTION_MAP = {
    "navigate": "goto",
    "open": "goto",
    "visit": "goto",
    "type": "fill",
    "enter": "fill",
    "input": "fill",
}


def _infer_locator_strategy(selector: str | None) -> str | None:
    if not selector:
        return None
    s = selector.strip()
    if s.startswith("role="):
        return "role_name"
    if s.startswith(("#", "[data-testid", "text=", "xpath=")):
        return s.split("=", 1)[0].lstrip("[")
    return "css"


def _assertion_to_execution_expected(
    assertion_text: str,
    verification_method: str,
    screen_id: str,
    fallback_url: str,
) -> dict[str, Any]:
    """Convert an authoring assertion string into a typed execution-export expectation."""
    txt = str(assertion_text or "").strip()
    low = txt.lower()
    quoted = re.search(r"['\"]([^'\"]+)['\"]", txt)
    val = quoted.group(1) if quoted else txt

    exp_type = "text_contains"
    selector: str | None = None
    requires_selector = False
    locator_strategy: str | None = None

    if "url equals" in low or "exact url" in low:
        exp_type = "url_equals"
        if not quoted and fallback_url:
            val = fallback_url
    elif "url contains" in low or "url includes" in low or "url matches" in low or "navigates to" in low or "/" in val and "url" in low:
        exp_type = "url_contains"
    elif "role=" in txt or "selector=" in low or "[data-" in txt:
        sel_match = re.search(r"(role=[^\s]+(?:\[[^\]]+\])?|\[[^\]]+\]|#[A-Za-z0-9_-]+)", txt)
        if sel_match:
            exp_type = "element_visible"
            selector = sel_match.group(1)
            requires_selector = True
            locator_strategy = _infer_locator_strategy(selector)
    elif "is visible" in low or "button" in low and quoted:
        exp_type = "text_contains"

    return {
        "type": exp_type,
        "value": val,
        "selector": selector,
        "screen_id": screen_id,
        "value_kind": "text",
        "requires_selector": requires_selector,
        "modality": "repaired_from_feedback",
        "locator_strategy": locator_strategy,
        "source_refs": [],
    }


def _match_original_case(
    test_id: str,
    orig_by_id: dict[str, dict[str, Any]],
    fallback_pool: list[dict[str, Any]],
    used_ids: set[str],
) -> dict[str, Any]:
    norm = str(test_id or "").strip().upper()
    if norm in orig_by_id:
        return orig_by_id[norm]
    base = re.sub(r"-R\d+$", "", norm, flags=re.IGNORECASE)
    if base in orig_by_id:
        return orig_by_id[base]
    # Also try stripping trailing -R1/-V2 suffixes on original keys or prefix matching
    for k, v in orig_by_id.items():
        if k == norm or re.sub(r"-R\d+$", "", k, flags=re.IGNORECASE) == base:
            return v
    for item in fallback_pool:
        iid = str(item.get("id") or item.get("test_id") or "").strip().upper()
        if iid and iid not in used_ids:
            return item
    return {}


def build_execution_export_from_feedback(
    suite: TestSuite,
    bundle: dict[str, Any],
    *,
    project_id: str,
    suite_version_no: int,
) -> dict[str, Any] | None:
    """Reconstruct an `execution-export` v1 JSON preserving exact input structure & parameters."""
    meta = bundle.get("source_suite_meta") if isinstance(bundle.get("source_suite_meta"), dict) else {}
    pw_cases = [c for c in (bundle.get("playwright_cases") or []) if isinstance(c, dict)]
    orig_cases: list[dict[str, Any]] = [
        c["original_case"]
        for c in pw_cases
        if isinstance(c.get("original_case"), dict) and c["original_case"]
    ]

    is_exec_export = bool(
        meta.get("input_format") == "execution_export_v1"
        or meta.get("export_schema_version") is not None
        or any(
            isinstance(o.get("expected"), list)
            or "execution_readiness" in o
            or any(isinstance(s, dict) and "selector" in s for s in (o.get("steps") or []))
            for o in orig_cases
        )
    )
    if not is_exec_export:
        return None

    orig_by_id: dict[str, dict[str, Any]] = {}
    for orig in orig_cases:
        oid = str(orig.get("id") or orig.get("test_id") or "").strip()
        if oid:
            orig_by_id[oid.upper()] = orig

    used_orig_ids: set[str] = set()
    readiness_counts: dict[str, int] = {}
    qa_out: list[dict[str, Any]] = []
    app_url_fallback = str(bundle.get("app_url") or "").strip()

    for qa_case in suite.qa:
        orig = _match_original_case(qa_case.test_id, orig_by_id, orig_cases, used_orig_ids)
        oid = str(orig.get("id") or orig.get("test_id") or qa_case.test_id).strip()
        if oid and oid.upper() not in used_orig_ids:
            final_id = oid
            used_orig_ids.add(oid.upper())
        else:
            final_id = qa_case.test_id

        orig_steps = [s for s in (orig.get("steps") or []) if isinstance(s, dict)]
        case_url = str(orig.get("url") or app_url_fallback).strip()
        exec_steps: list[dict[str, Any]] = []
        test_data_values: list[dict[str, Any]] = []

        for idx, st in enumerate(qa_case.steps):
            raw_act = str(st.action or "click").strip().lower()
            act = _STEP_ACTION_MAP.get(raw_act, raw_act)
            orig_st = orig_steps[idx] if idx < len(orig_steps) else {}
            target_val = _blank_to_none(st.target)
            data_val = st.test_data if st.test_data is not None else _blank_to_none(getattr(st, "input", None))

            if act == "goto":
                nav_url = data_val or target_val or orig_st.get("value") or case_url
                if idx == 0 and nav_url and str(nav_url).startswith(("http://", "https://")):
                    case_url = str(nav_url)
                step_obj = {
                    "action": "goto",
                    "selector": None,
                    "value": nav_url,
                    "screen_id": orig_st.get("screen_id") or qa_case.screen_id or orig.get("screen_id") or "home",
                    "modality": orig_st.get("modality") if (orig_st.get("action") == "goto" and orig_st.get("value") == nav_url) else "repaired_from_feedback",
                    "locator_strategy": None,
                    "source_refs": list(orig_st.get("source_refs") or []),
                }
            else:
                sel = target_val or orig_st.get("selector")
                same_step = orig_st and orig_st.get("selector") == sel and orig_st.get("action") == act
                step_obj = {
                    "action": act,
                    "selector": sel,
                    "value": data_val,
                    "screen_id": orig_st.get("screen_id") or qa_case.screen_id or orig.get("screen_id") or "home",
                    "modality": orig_st.get("modality") if same_step else "repaired_from_feedback",
                    "locator_strategy": (orig_st.get("locator_strategy") if same_step else None) or _infer_locator_strategy(sel),
                    "source_refs": list(orig_st.get("source_refs") or []) if same_step else [],
                }
            exec_steps.append(step_obj)
            if step_obj["value"] is not None:
                test_data_values.append(
                    {
                        "step": idx + 1,
                        "action": step_obj["action"],
                        "value": step_obj["value"],
                    }
                )

        orig_expected = [e for e in (orig.get("expected") or []) if isinstance(e, dict)]
        exec_expected: list[dict[str, Any]] = []
        screen_val = str(orig.get("screen_id") or qa_case.screen_id or "home")
        if qa_case.assertions:
            for a_idx, ast in enumerate(qa_case.assertions):
                orig_e = orig_expected[a_idx] if a_idx < len(orig_expected) else None
                conv = _assertion_to_execution_expected(
                    ast.assertion,
                    ast.verification_method,
                    screen_val,
                    case_url,
                )
                if orig_e and str(orig_e.get("value") or "").lower() in ast.assertion.lower():
                    merged_e = dict(orig_e)
                    merged_e["screen_id"] = orig_e.get("screen_id") or screen_val
                    exec_expected.append(merged_e)
                else:
                    exec_expected.append(conv)
        elif orig_expected:
            exec_expected = [copy.deepcopy(e) for e in orig_expected]

        orig_readiness = copy.deepcopy(orig.get("execution_readiness")) if isinstance(orig.get("execution_readiness"), dict) else {
            "status": "READY",
            "reasons": [],
            "kinds": [],
            "readiness": "execution_ready",
            "auth": {"required": False, "satisfied": True, "profile": None, "detail": ""},
        }
        has_missing_sel = any(
            st.get("action") not in ("goto", "wait_for", "go_back", "go_forward", "reload", "scroll", "press")
            and not st.get("selector")
            for st in exec_steps
        )
        if not has_missing_sel and orig_readiness.get("status") != "READY":
            orig_readiness = {
                "status": "READY",
                "reasons": [],
                "kinds": [],
                "readiness": "execution_ready",
                "auth": orig_readiness.get("auth") or {"required": False, "satisfied": True, "profile": None, "detail": ""},
            }

        readiness_status = str(orig_readiness.get("status") or "READY")
        readiness_counts[readiness_status] = readiness_counts.get(readiness_status, 0) + 1

        orig_meta = copy.deepcopy(orig.get("metadata")) if isinstance(orig.get("metadata"), dict) else {}
        orig_meta.setdefault("objective", qa_case.objective or qa_case.title)
        orig_meta.setdefault("priority", str(qa_case.priority.value if hasattr(qa_case.priority, "value") else qa_case.priority))
        orig_meta.setdefault("category", str(qa_case.category.value if hasattr(qa_case.category, "value") else qa_case.category))

        src_refs = orig.get("source_refs")
        if not isinstance(src_refs, list):
            src_refs = [r.segment_id for r in (qa_case.source_refs or [])]

        orig_auth = copy.deepcopy(orig.get("authentication")) if isinstance(orig.get("authentication"), dict) else {
            "required": False,
            "satisfied": True,
            "profile": None,
            "scenario": "none",
            "decided_by": "none",
            "evidence": [],
            "detail": "",
        }
        orig_td = orig.get("test_data") if isinstance(orig.get("test_data"), dict) else {}

        qa_out.append(
            {
                "id": final_id,
                "name": str(orig.get("name") or qa_case.title or final_id),
                "url": case_url or app_url_fallback,
                "url_origin": orig.get("url_origin") or "evidence",
                "screen_id": screen_val,
                "preconditions": list(orig.get("preconditions") or qa_case.preconditions or []),
                "authentication": orig_auth,
                "test_data": {
                    "case": orig_td.get("case"),
                    "values": test_data_values,
                },
                "steps": exec_steps,
                "expected": exec_expected,
                "source_refs": src_refs,
                "execution_readiness": orig_readiness,
                "executable": not has_missing_sel,
                "runner": orig.get("runner") or meta.get("runner") or "playwright-service",
                "engine": orig.get("engine") or meta.get("engine") or "service",
                "metadata": orig_meta,
                "missing_execution_fields": [] if not has_missing_sel else list(orig.get("missing_execution_fields") or []),
            }
        )

    dev_out = list(meta.get("developer") or [])
    if not dev_out and suite.developer:
        dev_out = [d.model_dump(mode="json") for d in suite.developer]

    return {
        "export_schema_version": meta.get("export_schema_version") or 1,
        "project_id": meta.get("project_id") or project_id,
        "suite_version_no": suite_version_no,
        "flow_version_no": meta.get("flow_version_no") or 1,
        "runner": meta.get("runner") or "playwright-service",
        "engine": meta.get("engine") or "service",
        "counts": {
            "qa_total": len(qa_out),
            "executable": sum(1 for item in qa_out if item.get("executable")),
            "developer_total": len(dev_out),
            "readiness": readiness_counts,
        },
        "qa": qa_out,
        "developer": dev_out,
    }
