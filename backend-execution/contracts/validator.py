"""Pre-Execution Validators & Target Scope Safety Guards.

Validates Functional UI, Performance (k6), and Security specifications BEFORE
launching any engine, returning structured BrainFeedback instead of silently
skipping steps or letting broken tests falsely pass.
"""

import ipaddress
import os
import re
from typing import List, Optional, Tuple

from contracts.schemas import (
    AssertionType,
    BrainFeedback,
    FailureClassification,
    FunctionalUITestSpec,
    PerformanceTestSpec,
    SafetyConstraints,
    SecurityTestSpec,
    UIActionType,
    ValidationIssue,
    ValidationResult,
)

_VALID_UI_ACTIONS = {a.value for a in UIActionType}
_VALID_ASSERTIONS = {a.value for a in AssertionType}
_ACTIONS_REQUIRING_LOCATOR = {
    UIActionType.CLICK.value,
    UIActionType.FILL.value,
    UIActionType.SELECT.value,
    UIActionType.CHECK.value,
    UIActionType.UNCHECK.value,
    UIActionType.HOVER.value,
    UIActionType.FOCUS.value,
}
_ACTIONS_REQUIRING_VALUE = {
    UIActionType.FILL.value,
    UIActionType.SELECT.value,
}
from core.security import validate_target_url


def parse_duration_seconds(duration: str) -> Optional[float]:
    """Parse k6 duration strings like '5s', '500ms', '2m', '1h' into seconds."""
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(ms|s|m|h)\s*", str(duration or ""), re.I)
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2).lower()
    multiplier = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}[unit]
    return val * multiplier


def is_local_host(host: str) -> bool:
    clean = host.strip().lower().strip("[]")
    if clean in {"localhost", "127.0.0.1", "::1"}:
        return True
    try:
        ip = ipaddress.ip_address(clean)
        return ip.is_loopback
    except ValueError:
        return False


def validate_target_safety(
    target_url: str,
    safety: Optional[SafetyConstraints] = None,
) -> Tuple[bool, str]:
    """Check URL validity, SSRF rules, and scope/authorization for active engines."""
    cfg = safety or SafetyConstraints()
    return validate_target_url(
        target_url,
        allowed_hosts=cfg.allowed_hosts,
        authorized=cfg.authorized,
        allow_external=cfg.allow_external,
        require_explicit_scope=True,
        resolve_dns=False,
    )


def validate_ui_test(spec: FunctionalUITestSpec) -> ValidationResult:
    """Validate a FunctionalUITestSpec before passing it to Playwright."""
    errors: List[ValidationIssue] = []
    warnings: List[ValidationIssue] = []
    missing_fields: List[str] = []
    unsupported_actions: List[str] = []
    ambiguous_assertions: List[str] = []

    if spec.manual_only:
        errors.append(ValidationIssue(
            code="MANUAL_TEST_ONLY",
            field="assertions",
            message="Test contains manual-only verification steps and cannot be reliably automated.",
        ))

    for reason in spec.unsupported_reasons:
        code = "AMBIGUOUS_ASSERTION" if "assertion" in reason.lower() else "UNSUPPORTED_STEP"
        errors.append(ValidationIssue(code=code, field="steps", message=reason))
        if code == "AMBIGUOUS_ASSERTION":
            ambiguous_assertions.append(reason)
        else:
            unsupported_actions.append(reason)

    if not spec.steps:
        errors.append(ValidationIssue(
            code="EMPTY_STEPS",
            field="steps",
            message="Test case has zero executable steps.",
        ))
        missing_fields.append("steps")

    has_navigate = any(s.action == UIActionType.NAVIGATE.value for s in spec.steps)
    if not spec.target_url and not has_navigate:
        errors.append(ValidationIssue(
            code="MISSING_TARGET_URL",
            field="target_url",
            message="Test case has no target_url and no navigate step.",
        ))
        missing_fields.append("target_url")

    for step in spec.steps:
        if step.action not in _VALID_UI_ACTIONS:
            msg = f"Step {step.step_number} uses unsupported action {step.action!r}."
            errors.append(ValidationIssue(code="UNSUPPORTED_ACTION", field=f"steps[{step.step_number - 1}].action", message=msg))
            unsupported_actions.append(step.raw_action or step.action)
            continue

        if step.action == UIActionType.NAVIGATE.value:
            nav_val = str(step.value or spec.target_url or "").strip()
            if not nav_val:
                errors.append(ValidationIssue(
                    code="MISSING_NAV_URL",
                    field=f"steps[{step.step_number - 1}].value",
                    message=f"Navigate step {step.step_number} is missing a URL.",
                ))
                missing_fields.append(f"steps[{step.step_number - 1}].value")

        if step.action in _ACTIONS_REQUIRING_LOCATOR:
            if not step.locator or not step.locator.has_any_signal():
                errors.append(ValidationIssue(
                    code="MISSING_LOCATOR",
                    field=f"steps[{step.step_number - 1}].locator",
                    message=f"Step {step.step_number} ({step.action}) requires a target/locator.",
                ))
                missing_fields.append(f"steps[{step.step_number - 1}].locator")

        if step.action in _ACTIONS_REQUIRING_VALUE:
            if step.value is None or str(step.value) == "":
                errors.append(ValidationIssue(
                    code="MISSING_TEST_DATA",
                    field=f"steps[{step.step_number - 1}].value",
                    message=f"Step {step.step_number} ({step.action}) requires an input value/test_data.",
                ))
                missing_fields.append(f"steps[{step.step_number - 1}].value")

    has_assert_step = any(s.action == UIActionType.ASSERT.value for s in spec.steps)
    if not spec.assertions and not has_assert_step:
        errors.append(ValidationIssue(
            code="MISSING_ASSERTIONS",
            field="assertions",
            message="Test case has no verifiable assertions or expected outcomes.",
        ))
        missing_fields.append("assertions")

    for idx, ast in enumerate(spec.assertions):
        if ast.type not in _VALID_ASSERTIONS:
            errors.append(ValidationIssue(
                code="UNSUPPORTED_ASSERTION",
                field=f"assertions[{idx}].type",
                message=f"Assertion {idx + 1} uses unsupported type {ast.type!r}.",
            ))
            ambiguous_assertions.append(ast.raw_assertion or ast.type)

    if spec.auth.required and spec.auth.mode == "none":
        errors.append(ValidationIssue(
            code="MISSING_AUTH_CONFIG",
            field="auth",
            message="Test requires authentication but auth.mode is 'none'.",
        ))
        missing_fields.append("auth")

    if spec.application_context.screen_id and not spec.application_context.route and not spec.preconditions:
        if len(spec.steps) > 0 and spec.steps[0].action == UIActionType.NAVIGATE.value:
            warnings.append(ValidationIssue(
                code="MISSING_SCREEN_ROUTE",
                field="application_context.route",
                message=(
                    f"Screen {spec.application_context.screen_id!r} has no explicit route or "
                    "navigation preconditions; execution will start from base target_url."
                ),
                severity="warning",
            ))

    valid = len(errors) == 0
    classification = FailureClassification.NONE
    if not valid:
        has_unsupported = any(e.code in ("MANUAL_TEST_ONLY", "UNSUPPORTED_ACTION", "UNSUPPORTED_STEP", "UNSUPPORTED_ASSERTION") for e in errors)
        classification = FailureClassification.UNSUPPORTED_TEST if has_unsupported else FailureClassification.TEST_CASE_ERROR

    suggested = ""
    if not valid:
        parts = [e.message for e in errors[:3]]
        suggested = "Fix test specification before execution: " + " | ".join(parts)

    feedback = BrainFeedback(
        test_id=spec.test_id,
        status="valid" if valid else "rejected",
        failure_classification=classification,
        repairable=not spec.manual_only,
        reason="; ".join(e.message for e in errors),
        missing_fields=sorted(set(missing_fields)),
        unsupported_actions=unsupported_actions,
        ambiguous_assertions=ambiguous_assertions,
        suggested_fix=suggested,
    )
    return ValidationResult(valid=valid, executable=valid, errors=errors, warnings=warnings, feedback=feedback)


def validate_performance_test(spec: PerformanceTestSpec) -> ValidationResult:
    """Validate a PerformanceTestSpec before running k6 / native load runner."""
    errors: List[ValidationIssue] = []
    warnings: List[ValidationIssue] = []
    missing_fields: List[str] = []

    allowed, reason = validate_target_safety(spec.target_url, spec.safety)
    if not allowed:
        errors.append(ValidationIssue(code="SAFETY_BLOCKED", field="target_url", message=reason))

    # The request's caps can only lower the server's, never raise them.
    from core.settings import get_settings

    server = get_settings()
    max_vus = min(spec.safety.max_vus, server.load_test_max_vus)
    max_duration = min(spec.safety.max_duration_seconds, server.load_test_max_duration_seconds)

    if spec.vus < 1 or spec.vus > max_vus:
        errors.append(ValidationIssue(
            code="INVALID_VUS",
            field="vus",
            message=f"Virtual users ({spec.vus}) must be between 1 and {max_vus}.",
        ))

    dur_sec = parse_duration_seconds(spec.duration)
    if dur_sec is None or dur_sec <= 0:
        errors.append(ValidationIssue(
            code="INVALID_DURATION",
            field="duration",
            message=f"Invalid duration format {spec.duration!r}; expected e.g. '10s', '1m', '500ms'.",
        ))
    elif dur_sec > max_duration:
        errors.append(ValidationIssue(
            code="DURATION_EXCEEDS_CAP",
            field="duration",
            message=f"Duration ({dur_sec}s) exceeds safety cap ({max_duration}s).",
        ))

    for i, st in enumerate(spec.stages):
        st_sec = parse_duration_seconds(st.duration)
        if st_sec is None or st_sec <= 0:
            errors.append(ValidationIssue(
                code="INVALID_STAGE_DURATION",
                field=f"stages[{i}].duration",
                message=f"Invalid stage duration {st.duration!r}.",
            ))
        if st.target > max_vus:
            errors.append(ValidationIssue(
                code="STAGE_VUS_EXCEEDS_CAP",
                field=f"stages[{i}].target",
                message=f"Stage target VUs ({st.target}) exceeds cap ({max_vus}).",
            ))

    valid = len(errors) == 0
    classification = FailureClassification.NONE
    if not valid:
        classification = (
            FailureClassification.SAFETY_BLOCKED
            if any(e.code == "SAFETY_BLOCKED" for e in errors)
            else FailureClassification.TEST_CASE_ERROR
        )

    feedback = BrainFeedback(
        test_id=spec.test_id,
        status="valid" if valid else "rejected",
        failure_classification=classification,
        repairable=True,
        reason="; ".join(e.message for e in errors),
        missing_fields=missing_fields,
        suggested_fix="; ".join(e.message for e in errors[:3]) if not valid else "",
    )
    return ValidationResult(valid=valid, executable=valid, errors=errors, warnings=warnings, feedback=feedback)


def validate_security_test(spec: SecurityTestSpec) -> ValidationResult:
    """Validate a SecurityTestSpec before running passive audit or ZAP baseline."""
    errors: List[ValidationIssue] = []
    warnings: List[ValidationIssue] = []

    allowed, reason = validate_target_safety(spec.target_url, spec.safety)
    if not allowed:
        errors.append(ValidationIssue(code="SAFETY_BLOCKED", field="target_url", message=reason))

    if spec.scan_mode == "zap_baseline" and not (spec.zap_api_url or os.getenv("ZAP_API_URL")):
        warnings.append(ValidationIssue(
            code="ZAP_API_UNCONFIGURED",
            field="zap_api_url",
            message="zap_baseline requested without ZAP_API_URL; will fail if ZAP daemon is unreachable.",
            severity="warning",
        ))

    valid = len(errors) == 0
    classification = FailureClassification.NONE
    if not valid:
        classification = (
            FailureClassification.SAFETY_BLOCKED
            if any(e.code == "SAFETY_BLOCKED" for e in errors)
            else FailureClassification.TEST_CASE_ERROR
        )

    feedback = BrainFeedback(
        test_id=spec.test_id,
        status="valid" if valid else "rejected",
        failure_classification=classification,
        repairable=True,
        reason="; ".join(e.message for e in errors),
        suggested_fix="; ".join(e.message for e in errors[:3]) if not valid else "",
    )
    return ValidationResult(valid=valid, executable=valid, errors=errors, warnings=warnings, feedback=feedback)
