"""Playwright Functional UI Execution Engine.

Executes validated Contract v2 FunctionalUITestSpec cases (and adapts raw/legacy
cases through contracts.adapter + contracts.validator) with:
- Pre-execution validation (no silent no-op passes on empty/NL/unsupported steps)
- Multi-signal prioritized LocatorResolver (CSS/XPath, test_id, ARIA role/name, label, placeholder, text)
- Per-worker browser reuse with isolated BrowserContext per test
- Auth/session isolation (storage_state, headers, cookies, login_flow)
- Strict assertion verification (no body fallback, no raw HTML source matching)
- Failure classification + actionable BrainFeedback + trace-on-failure evidence
"""

import os
import re
import tempfile
import time
import uuid
import concurrent.futures
import threading
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from playwright.sync_api import Browser, BrowserContext, Locator, Page, Request, Response, sync_playwright

from contracts.adapter import adapt_payload, looks_like_dom_selector
from contracts.runner_contract import (
    RUNNER_CONTRACT_VERSION,
    assertion_step_label,
    build_failure,
    declared_selector,
    failure_code_for,
    failure_kind_for,
)
from contracts.schemas import (
    AssertionSpec,
    AssertionType,
    AuthConfig,
    BrainFeedback,
    FailureClassification,
    FunctionalUITestSpec,
    LocatorStrategy,
    UIActionType,
    UIStepSpec,
    canonical_assertion_type,
)
from contracts.validator import validate_ui_test
from core.logging_config import get_logger, redact_sensitive_dict, redact_sensitive_text
from core.security import SSRFBlockedError, assert_url_safe_to_connect, safe_join_within_base, safe_path_segment
from core.settings import get_settings
from db import repository
from hitl.detector import _AUTH_PATH_RE, _CHALLENGE_URL_QUERY_RE, check_verification_succeeded, inspect_auth_challenge
from hitl.manager import HitlCommand, HitlSession, get_hitl_manager
from storage.evidence_store import EvidenceStore, StoredArtifact, get_evidence_store

logger = get_logger("playwright_runner")


def _remaining_steps_handle_auth(steps: List[UIStepSpec]) -> bool:
    """Return True if upcoming test steps intentionally fill password/OTP/auth fields."""
    for st in steps:
        if st.action == UIActionType.FILL.value:
            hints = " ".join(
                str(x or "")
                for x in (
                    st.raw_action,
                    st.raw_target,
                    st.locator.primary if st.locator else None,
                    st.locator.name if st.locator else None,
                    st.locator.placeholder if st.locator else None,
                    st.locator.label if st.locator else None,
                    st.locator.test_id if st.locator else None,
                    st.locator.semantic_id if st.locator else None,
                )
            ).lower()
            if any(k in hints for k in ("password", "passcode", "otp", "2fa", "mfa", "pin", "login", "email")):
                return True
    return False


_AUTH_UI_CLICK_RE = re.compile(
    r"\b(sign\s*in|log\s*in|login|sign\s*up|signup|register|create\s+account)\b",
    re.IGNORECASE,
)


def _step_locator_hint_text(step: UIStepSpec) -> str:
    loc = getattr(step, "locator", None)
    return " ".join(
        str(x or "")
        for x in (
            getattr(step, "raw_action", None),
            getattr(step, "raw_target", None),
            loc.primary if loc else None,
            loc.name if loc else None,
            loc.placeholder if loc else None,
            loc.label if loc else None,
            loc.text if loc else None,
            loc.test_id if loc else None,
            loc.semantic_id if loc else None,
        )
    )


_TRAILING_UI_DESC_RE = re.compile(
    r"\s+(?:option|card|button|btn|link|radio|checkbox|tab|field|input|menu|item|tile|dropdown|nav|dir)$",
    re.I,
)


def _strip_ui_descriptor(label: str) -> str:
    stripped = _TRAILING_UI_DESC_RE.sub("", (label or "").strip()).strip()
    return stripped if len(stripped) >= 2 and stripped.lower() != (label or "").strip().lower() else ""


def _is_expected_auth_screen(
    spec: FunctionalUITestSpec,
    step: Optional[UIStepSpec],
    step_intended_url: str,
    page_url: str,
    challenge_kind: str,
    recent_auth_events: Optional[List[Dict[str, Any]]] = None,
) -> bool:
    """Return True when landing on a login/signup screen is the test's own target, not an auth gate."""
    if challenge_kind == "captcha":
        return False
    auth_mode = str(getattr(spec.auth, "mode", "none") or "none").lower()
    if auth_mode != "none":
        return False
    # True HTTP 401/403 from a main-frame protected API/route indicates an unexpected auth failure.
    for ev in (recent_auth_events or []):
        if int(ev.get("status") or 0) in (401, 403) and ev.get("is_main_frame", True):
            return False
    intended = str(step_intended_url or spec.target_url or "").strip()
    intended_path = urlparse(intended).path or "/" if intended else "/"
    curr_path = urlparse(page_url or "").path or "/"
    # Explicit navigation to a login/signup/register screen in an unauthenticated UI test
    # is testing that public flow directly unless it hits an unexpected OTP gate.
    if _AUTH_PATH_RE.search(intended_path):
        if challenge_kind == "otp_mfa" and "otp" not in intended_path.lower() and "mfa" not in intended_path.lower():
            return False
        return True
    # Public signup/registration validation tests reached via a role-selection/onboarding step
    # (e.g. clicking 'Continue' into /user_signup_step1) test the signup form directly.
    if (
        challenge_kind == "password_login"
        and re.search(r"(?:signup|sign[-_]?up|register|create[-_]?account)", f"{curr_path} {spec.test_id} {spec.title}", re.I)
    ):
        return True
    # Clicking a Sign In / Sign Up button during an unauthenticated navigation test
    # intentionally lands on the login/signup screen.
    if step is not None and step.action == UIActionType.CLICK.value and challenge_kind != "otp_mfa":
        if _AUTH_UI_CLICK_RE.search(_step_locator_hint_text(step)):
            return True
    return False


def _dom_has_nonempty_secret_input(page: Page) -> bool:
    """Return True if any visible/present password input currently holds non-empty text."""
    try:
        return bool(
            page.evaluate(
                """() => Array.from(document.querySelectorAll('input[type="password"]'))
                .some(el => (el.value || '').length > 0)"""
            )
        )
    except Exception:
        return True


def _execute_hitl_command(page: Page, cmd: HitlCommand) -> None:
    """Execute one human tester interaction directly on the owning Playwright thread."""
    if cmd.kind == "click":
        page.mouse.move(cmd.x, cmd.y)
        page.mouse.click(cmd.x, cmd.y)
    elif cmd.kind == "dblclick":
        page.mouse.move(cmd.x, cmd.y)
        page.mouse.dblclick(cmd.x, cmd.y)
    elif cmd.kind == "focus_click":
        page.mouse.move(cmd.x, cmd.y)
        page.mouse.click(cmd.x, cmd.y)
        if cmd.text:
            page.keyboard.type(cmd.text)
    elif cmd.kind == "type":
        if cmd.text:
            page.keyboard.type(cmd.text)
    elif cmd.kind == "press":
        if cmd.key:
            page.keyboard.press(cmd.key)
    elif cmd.kind == "wheel":
        page.mouse.wheel(0, cmd.delta_y)
    elif cmd.kind == "fill_selector":
        if cmd.selector:
            loc = page.locator(cmd.selector).first
            loc.scroll_into_view_if_needed(timeout=2000)
            loc.fill(cmd.text)
    elif cmd.kind == "click_selector":
        if cmd.selector:
            loc = page.locator(cmd.selector).first
            loc.scroll_into_view_if_needed(timeout=2000)
            loc.click()


def _confirm_hitl_resumed(
    pending_sessions: List[Tuple[HitlSession, Dict[str, Any]]],
    *,
    page: Page,
    persist_db: bool,
) -> None:
    """Mark verified HITL sessions as actually resumed ONLY after Playwright continues execution."""
    if not pending_sessions:
        return
    settings = get_settings()
    for sess, ev_dict in pending_sessions:
        if sess.resumed or sess.status != "verified_resuming":
            continue
        sess.status = "resumed"
        sess.resumed = True
        sess.page_url = page.url or sess.page_url if not page.is_closed() else sess.page_url
        sess.resolved_at = time.time()
        sess.sync_state()
        ev_dict.clear()
        ev_dict.update(sess.to_public_dict())
        if persist_db:
            repository.upsert_hitl_session(
                session_id=sess.session_id,
                run_id=sess.run_id,
                test_id=sess.test_id,
                browser_engine=sess.browser_type,
                page_url=sess.page_url,
                intended_url=sess.intended_url,
                challenge_kind=sess.challenge_kind,
                status="resumed",
                verification_succeeded=True,
                resumed=True,
                challenge_transitions=sess.challenge_transitions,
                verification_signals=sess.verification_signals,
                resolved=True,
            )
            repository.update_run_stage(
                sess.run_id,
                status="running",
                stage="resumed_after_hitl",
                lease_seconds=settings.job_lease_seconds,
            )
    pending_sessions.clear()


def _mark_hitl_resume_failed(
    pending_sessions: List[Tuple[HitlSession, Dict[str, Any]]],
    *,
    reason: str,
    persist_db: bool,
) -> None:
    """Mark verified HITL sessions as resume_failed if post-HITL continuation crashed or aborted."""
    if not pending_sessions:
        return
    safe_reason = redact_sensitive_text(reason or "Execution failed immediately after manual verification.")
    for sess, ev_dict in pending_sessions:
        if sess.resumed:
            continue
        sess.status = "resume_failed"
        sess.resumed = False
        sess.last_error_notice = safe_reason
        sess.resolved_at = time.time()
        sess.sync_state()
        ev_dict.clear()
        ev_dict.update(sess.to_public_dict())
        if persist_db:
            repository.upsert_hitl_session(
                session_id=sess.session_id,
                run_id=sess.run_id,
                test_id=sess.test_id,
                browser_engine=sess.browser_type,
                page_url=sess.page_url,
                intended_url=sess.intended_url,
                challenge_kind=sess.challenge_kind,
                status="resume_failed",
                verification_succeeded=sess.verification_succeeded,
                resumed=False,
                challenge_transitions=sess.challenge_transitions,
                verification_signals=sess.verification_signals,
                error_message=safe_reason,
                resolved=True,
            )
    pending_sessions.clear()


def _pause_for_human_verification(
    page: Page,
    *,
    run_id: str,
    test_id: str,
    browser_type: str,
    intended_url: str,
    recent_auth_events: List[Dict[str, Any]],
    hitl_timeout_seconds: int,
    persist_db: bool,
    fail_fast: bool = False,
    headless: bool = True,
) -> Tuple[HitlSession, Dict[str, Any]]:
    """Pause the exact running Playwright page until human verification automatically succeeds.

    With `fail_fast` (no persisted run and no HITL token, so nobody could ever
    answer the pause) it raises an auth failure at once instead of waiting
    out the HITL timeout (R-22).
    """
    if fail_fast:
        raise ClassifiedExecutionError(HITL_UNAVAILABLE_MESSAGE, FailureClassification.AUTH_FAILURE)
    settings = get_settings()
    mgr = get_hitl_manager()
    cap_hash = repository.get_run_hitl_capability_hash(run_id) or "" if persist_db else ""
    initial_state = inspect_auth_challenge(page, recent_http_statuses=recent_auth_events)
    initial_signals = list(initial_state.signals or [])
    latest_signals = list(initial_signals)
    session = mgr.create_session(
        run_id=run_id,
        test_id=test_id,
        browser_type=browser_type,
        page_url=initial_state.url,
        intended_url=intended_url,
        challenge_kind=initial_state.challenge_kind,
        prompt_message=initial_state.prompt_message,
        access_token_hash=cap_hash or "",
    )
    if not headless and not page.is_closed():
        try:
            page.bring_to_front()
        except Exception:
            pass
    vp = page.viewport_size
    if vp:
        session.viewport_width = int(vp.get("width") or 1440)
        session.viewport_height = int(vp.get("height") or 900)
        session.sync_state()

    if persist_db:
        repository.upsert_hitl_session(
            session_id=session.session_id,
            run_id=run_id,
            test_id=test_id,
            browser_engine=browser_type,
            page_url=session.page_url,
            intended_url=session.intended_url,
            challenge_kind=session.challenge_kind,
            status="awaiting_human",
            access_token_hash=cap_hash or None,
        )
        repository.update_run_stage(
            run_id,
            status="awaiting_human",
            stage=f"hitl:{session.challenge_kind}",
            lease_seconds=max(settings.job_lease_seconds, hitl_timeout_seconds + 60),
        )

    deadline = time.time() + max(5, hitl_timeout_seconds)
    last_db_ping = time.time()
    last_frame_at = 0.0

    def _diag_suffix() -> str:
        parts: List[str] = []
        if session.challenge_kind:
            parts.append(f"kind={session.challenge_kind}")
        if session.page_url:
            parts.append(f"url={redact_sensitive_text(session.page_url[:200])}")
        sigs = latest_signals or initial_signals
        if sigs:
            parts.append(f"signals={','.join(str(s) for s in sigs[:8])}")
        return f" ({'; '.join(parts)})" if parts else ""

    try:
        while time.time() < deadline:
            if session.is_cancelled():
                session.status = "cancelled"
                session.resumed = False
                session.last_error_notice = f"Cancelled while awaiting human verification{_diag_suffix()}."
                session.resolved_at = time.time()
                session.sync_state()
                if persist_db:
                    repository.upsert_hitl_session(
                        session_id=session.session_id,
                        run_id=run_id,
                        test_id=test_id,
                        browser_engine=browser_type,
                        page_url=session.page_url,
                        intended_url=session.intended_url,
                        challenge_kind=session.challenge_kind,
                        status="cancelled",
                        error_message=session.last_error_notice,
                        resolved=True,
                    )
                raise ClassifiedExecutionError(
                    session.last_error_notice,
                    FailureClassification.SITE_BLOCKED if session.challenge_kind == "captcha" else FailureClassification.AUTH_FAILURE,
                    blocked_reason="bot_protection_blocked" if session.challenge_kind == "captcha" else "",
                )

            if page.is_closed():
                session.status = "failed"
                session.resumed = False
                session.last_error_notice = "Browser page closed unexpectedly during HITL verification."
                session.resolved_at = time.time()
                session.sync_state()
                if persist_db:
                    repository.upsert_hitl_session(
                        session_id=session.session_id,
                        run_id=run_id,
                        test_id=test_id,
                        browser_engine=browser_type,
                        page_url=session.page_url,
                        intended_url=session.intended_url,
                        challenge_kind=session.challenge_kind,
                        status="failed",
                        error_message=session.last_error_notice,
                        resolved=True,
                    )
                raise ClassifiedExecutionError(session.last_error_notice, FailureClassification.INFRASTRUCTURE_ERROR)

            # Periodic DB lease renewal + DB cancellation check
            if persist_db and (time.time() - last_db_ping) >= 1.0:
                last_db_ping = time.time()
                still_active = repository.update_run_stage(
                    run_id,
                    status="awaiting_human",
                    stage=f"hitl:{session.challenge_kind}",
                    lease_seconds=max(settings.job_lease_seconds, hitl_timeout_seconds + 60),
                )
                if not still_active:
                    session.request_cancel()
                    continue

            # Refresh ephemeral live viewport frame strictly in RAM / Redis.
            # Throttle heavily so screenshot capture never stalls typing in a real browser window.
            frame_interval = 2.0 if not headless else 0.75
            if (time.time() - last_frame_at) >= frame_interval:
                last_frame_at = time.time()
                try:
                    session.update_frame(page.screenshot(type="png"))
                except Exception as frame_exc:
                    if page.is_closed():
                        continue
                    logger.warning("HITL viewport frame error", extra={"extra_data": {"error": type(frame_exc).__name__}})

            # Execute queued deduplicated tester inputs directly on the owning Playwright thread
            cmds = session.pop_commands()
            if cmds:
                for cmd in cmds:
                    try:
                        _execute_hitl_command(page, cmd)
                    except Exception as cmd_exc:
                        session.last_error_notice = f"Interaction warning: {redact_sensitive_text(cmd_exc)}"
                        session.sync_state()
                try:
                    page.wait_for_timeout(75)
                    page.wait_for_load_state("domcontentloaded", timeout=1500)
                except Exception:
                    pass

            check = check_verification_succeeded(page, initial_state, recent_http_statuses=recent_auth_events)
            if check.verified:
                try:
                    state_dict = page.context.storage_state()
                    mgr.store_ephemeral_browser_state(run_id, browser_type, state_dict)
                except Exception:
                    pass
                session.status = "verified_resuming"
                session.page_url = page.url or session.page_url
                session.verification_succeeded = True
                session.resumed = False
                session.verification_signals = check.signals
                session.last_error_notice = ""
                session.sync_state()
                if persist_db:
                    repository.upsert_hitl_session(
                        session_id=session.session_id,
                        run_id=run_id,
                        test_id=test_id,
                        browser_engine=browser_type,
                        page_url=session.page_url,
                        intended_url=session.intended_url,
                        challenge_kind=session.challenge_kind,
                        status="verified_resuming",
                        verification_succeeded=True,
                        resumed=False,
                        challenge_transitions=session.challenge_transitions,
                        verification_signals=check.signals,
                        resolved=False,
                    )
                    repository.update_run_stage(
                        run_id,
                        status="running",
                        stage="verified_resuming_after_hitl",
                        lease_seconds=settings.job_lease_seconds,
                    )
                logger.info(
                    "HITL verification succeeded; confirming execution continuation before marking resumed",
                    extra={"run_id": run_id, "test_id": test_id, "extra_data": {"signals": check.signals, "browser": browser_type}},
                )
                return session, session.to_public_dict()

            # Still paused on an auth/OTP screen or verification failed -> update challenge state cleanly
            changed = False
            curr_url = page.url or session.page_url
            if curr_url != session.page_url:
                session.page_url = curr_url
                changed = True
            if check.challenge_state.is_challenge:
                latest_signals = list(check.challenge_state.signals or latest_signals)
            if check.challenge_state.is_challenge and check.challenge_state.challenge_kind != session.challenge_kind:
                session.challenge_kind = check.challenge_state.challenge_kind
                session.prompt_message = check.challenge_state.prompt_message or session.prompt_message
                session.challenge_transitions += 1
                changed = True
            if check.error_message and check.error_message != session.last_error_notice:
                session.last_error_notice = check.error_message
                changed = True

            if changed:
                session.sync_state()
                if persist_db:
                    repository.upsert_hitl_session(
                        session_id=session.session_id,
                        run_id=run_id,
                        test_id=test_id,
                        browser_engine=browser_type,
                        page_url=session.page_url,
                        intended_url=session.intended_url,
                        challenge_kind=session.challenge_kind,
                        status="awaiting_human",
                        challenge_transitions=session.challenge_transitions,
                        error_message=session.last_error_notice,
                    )

            try:
                page.wait_for_timeout(120)
            except Exception:
                continue

        # Timeout expired without verification
        session.status = "timed_out"
        session.resumed = False
        session.last_error_notice = (
            f"Manual authentication/verification timed out after {hitl_timeout_seconds}s{_diag_suffix()}."
        )
        session.resolved_at = time.time()
        session.sync_state()
        if persist_db:
            repository.upsert_hitl_session(
                session_id=session.session_id,
                run_id=run_id,
                test_id=test_id,
                browser_engine=browser_type,
                page_url=session.page_url,
                intended_url=session.intended_url,
                challenge_kind=session.challenge_kind,
                status="timed_out",
                challenge_transitions=session.challenge_transitions,
                error_message=session.last_error_notice,
                resolved=True,
            )
            repository.update_run_stage(run_id, status="running", stage="hitl_timed_out", lease_seconds=settings.job_lease_seconds)
        raise ClassifiedExecutionError(
            session.last_error_notice,
            FailureClassification.SITE_BLOCKED if session.challenge_kind == "captcha" else FailureClassification.AUTH_FAILURE,
            blocked_reason="bot_protection_blocked" if session.challenge_kind == "captcha" else "",
        )
    finally:
        session.clear_frame()


HITL_UNAVAILABLE_MESSAGE = (
    "Blocked: the target asked for a login, OTP or CAPTCHA and this request has no "
    "human-in-the-loop channel to answer it (synchronous call, no persisted run). "
    "Supply credentials (auth.login_flow / storage_state) or submit the test through "
    "POST /runs, whose HITL token lets a person complete the challenge."
)


class ClassifiedExecutionError(Exception):
    """Execution error carrying an explicit FailureClassification."""

    def __init__(
        self,
        message: str,
        classification: FailureClassification,
        candidates: Optional[int] = None,
        blocked_reason: str = "",
    ):
        super().__init__(message)
        self.classification = classification
        #: How many elements the locator matched when it failed, when that
        #: was actually observed (R-R4). Reported as `failure.candidates`.
        self.candidates = candidates
        #: Explicit non-defect block marker (e.g. `auth_required`, `bot_protection_blocked`).
        self.blocked_reason = blocked_reason


def normalize_url(url: str) -> str:
    """Ensure a URL string has an explicit scheme."""
    if not url or not str(url).strip():
        raise ClassifiedExecutionError(
            "Target URL is required for navigation.",
            FailureClassification.TEST_CASE_ERROR,
        )
    url_str = str(url).strip()
    if not url_str.startswith(("http://", "https://", "about:", "data:", "file://")):
        if "localhost" in url_str or "127.0.0.1" in url_str:
            return f"http://{url_str}"
        return f"https://{url_str}"
    return url_str


_ROLE_SELECTOR_RE = re.compile(
    r"""^\s*role\s*=\s*([a-zA-Z]+)\s*\[\s*name\s*=\s*(?:"([^"]+)"|'([^']+)')\s*\]\s*$""",
    re.I,
)
_COUNT_CONTEXT_RE = re.compile(
    r"(?:\b(?:thousand|million|billion)\b|"
    r"\b\d+(?:\.\d+)?\s*[kmb]\b|"
    r"\b\d{1,3}(?:,\d{3})+\b|"
    r"\b\d+\s+(?:comments?|likes?|views?|replies?|votes?|results?|items?|people|"
    r"others?|notifications?|messages?|followers?|subscribers?|shares?|stars?|issues?|forks?)\b)",
    re.I,
)
_COUNT_TOKEN_RE = re.compile(
    r"\d[\d.,]*(?:\s*(?:thousand|million|billion|[kmb]))?",
    re.I,
)
_CROSS_ROLE_FALLBACKS: Dict[str, Tuple[str, ...]] = {
    "button": ("link", "menuitem", "tab"),
    "link": ("button", "menuitem", "tab"),
    "tab": ("button", "link"),
    "menuitem": ("button", "link"),
}
_CURRENCY_OR_PRICE_OP_RE = re.compile(
    r"([$€£¥₹₩₽]|[+−\-](?=\s*(?:[$€£¥₹₩₽]|\d)))"
)
_INTERACTIVE_CLICKABLE_SELECTOR = (
    "a, button, [role='button'], [role='link'], [role='menuitem'], "
    "[role='tab'], [role='option'], [onclick], [tabindex]"
)
_WAF_DEFINITE_BLOCK_RE = re.compile(
    r"(?:Attention\s+Required!\s*\|\s*Cloudflare|"
    r"Access\s+Denied[\s\S]{0,160}(?:Reference\s*#[\da-f.]+|edgesuite\.net|akamai)|"
    r"Request\s+unsuccessful\.\s*Incapsula\s+incident\s+ID|"
    r"The\s+request\s+could\s+not\s+be\s+satisfied[\s\S]{0,160}CloudFront|"
    r"Pardon\s+Our\s+Interruption|"
    r"Press\s*&\s*Hold\s+to\s+confirm\s+you\s+are\s+a\s+human|"
    r"datadome\.co|captcha-delivery\.com)",
    re.I,
)
_HTTP_BLOCK_PAGE_TEXT_RE = re.compile(
    r"\b(?:access\s+denied|403\s+forbidden|request\s+blocked|"
    r"automated\s+access|bot\s+detected|too\s+many\s+requests|"
    r"rate\s+limit\s+exceeded|verify\s+you\s+are\s+human|"
    r"you\s+don['’]?t\s+have\s+permission\s+to\s+access)\b",
    re.I,
)


def _flexible_symbol_whitespace_regex(
    label: str, *, anchored: bool = False
) -> Optional[re.Pattern[str]]:
    """Build a case-insensitive regex tolerant of whitespace around currency/price symbols.

    Matches differences like 'Cheese Burst ₹585' vs 'Cheese Burst ₹ 585' or
    '+ ₹75.00' vs '+ ₹ 75.00' generically across any website or currency.
    """
    norm = re.sub(r"[\s\u00a0\u202f\u2009]+", " ", (label or "")).strip()
    if len(norm) < 2:
        return None
    # Insert sentinel markers around currency/price operators before escaping
    tokens = _CURRENCY_OR_PRICE_OP_RE.split(norm)
    rebuilt: List[str] = []
    for idx, tok in enumerate(tokens):
        if not tok:
            continue
        if idx % 2 == 1:
            # Currency symbol or leading price operator: allow optional whitespace on both sides
            rebuilt.append(r"[\s\u00a0\u202f]*" + re.escape(tok.strip()) + r"[\s\u00a0\u202f]*")
        else:
            words = [re.escape(w) for w in tok.split(" ") if w]
            if not words:
                continue
            chunk = r"[\s\u00a0\u202f]+".join(words)
            if tok.startswith(" ") and rebuilt and not rebuilt[-1].endswith("*"):
                rebuilt.append(r"[\s\u00a0\u202f]+")
            rebuilt.append(chunk)
            if tok.endswith(" ") and idx + 1 < len(tokens) and (idx + 1) % 2 == 0:
                rebuilt.append(r"[\s\u00a0\u202f]+")
    body = "".join(rebuilt)
    if not body:
        return None
    pattern = rf"^\s*(?:{body})\s*$" if anchored else body
    try:
        return re.compile(pattern, re.I)
    except re.error:
        return None


def _wait_for_spa_hydration(page: Page, timeout_ms: int = 5500) -> None:
    """Wait briefly for client-rendered SPAs to mount visible DOM content.

    Exits immediately (<5ms) on already-rendered static or server-rendered pages,
    while preventing blank-DOM assertions on React/Next/Vue/Angular apps whose
    root container is still empty at `domcontentloaded`.
    """
    if page.is_closed() or timeout_ms <= 0:
        return
    deadline = time.time() + (timeout_ms / 1000.0)
    while True:
        try:
            hydrated = page.evaluate(
                """() => {
                    if (!document || !document.body) return false;
                    const ready = document.readyState === 'interactive' || document.readyState === 'complete';
                    if (!ready) return false;
                    const txt = (document.body.innerText || '').trim();
                    const controls = document.querySelectorAll(
                        'a, button, input, select, textarea, h1, h2, h3, main, [role="main"], table, form'
                    ).length;
                    if (txt.length >= 20 || controls >= 2) return true;
                    if (document.readyState === 'complete' && (txt.length > 0 || controls >= 1)) return true;
                    return false;
                }"""
            )
            if hydrated:
                return
        except Exception:
            pass
        if time.time() >= deadline:
            return
        try:
            page.wait_for_timeout(110)
        except Exception:
            return


def _wait_for_visual_ready(page: Page, timeout_ms: int = 2200) -> None:
    """Wait briefly until visible DOM elements, fonts, and images have painted before taking a screenshot."""
    if page.is_closed() or timeout_ms <= 0:
        return
    is_local = any(h in (page.url or "") for h in ("127.0.0.1", "localhost"))
    eff_timeout = min(timeout_ms, 500) if is_local else timeout_ms
    try:
        page.wait_for_load_state("load", timeout=min(eff_timeout, 1200))
    except Exception:
        pass
    try:
        page.evaluate(
            """async (maxWaitMs) => {
                const start = performance.now();
                const sleep = (ms) => new Promise(r => setTimeout(r, ms));
                if (document.fonts && document.fonts.ready) {
                    await Promise.race([document.fonts.ready, sleep(400)]);
                }
                while (performance.now() - start < maxWaitMs) {
                    const imgs = Array.from(document.querySelectorAll('img')).filter(img => {
                        if (!img.getAttribute('src')) return false;
                        const r = img.getBoundingClientRect();
                        return r.width > 0 && r.height > 0 && r.top < window.innerHeight;
                    });
                    const pendingImgs = imgs.some(img => !img.complete);
                    const rootTxt = document.body ? (document.body.innerText || '').trim().length : 0;
                    const visibleCtrls = document.querySelectorAll('main, [role="main"], nav, header, form, button, a, input, h1, h2').length;
                    if (!pendingImgs && (rootTxt > 0 || visibleCtrls > 0)) break;
                    await sleep(100);
                }
                await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
            }""",
            min(eff_timeout, 1200),
        )
    except Exception:
        pass


def _detect_site_block(page: Page, http_status: Optional[int] = None) -> Optional[str]:
    """Detect WAF / CDN / anti-bot access blocks without attempting any bypass."""
    if page.is_closed():
        return None
    try:
        snap = page.evaluate(
            """() => {
                const title = (document.title || '').trim();
                const bodyText = (document.body ? (document.body.innerText || '') : '').slice(0, 2500);
                const hasAuthInputs = Boolean(
                    document.querySelector(
                        'input[type="password"], input[autocomplete="one-time-code"], input[type="email"], input[type="tel"]'
                    )
                );
                const navLinks = document.querySelectorAll('nav a, header a, [role="navigation"] a').length;
                const wafDom = Boolean(
                    document.querySelector(
                        '#cf-wrapper, #challenge-running, #px-captcha, iframe[src*="captcha-delivery.com"], iframe[src*="_Incapsula_Resource"]'
                    )
                );
                return { title, bodyText, hasAuthInputs, navLinks, wafDom };
            }"""
        )
    except Exception:
        return None

    if not isinstance(snap, dict) or snap.get("hasAuthInputs"):
        return None
    title = str(snap.get("title") or "")
    body = str(snap.get("bodyText") or "")
    combined = f"{title}\n{body}"
    nav_links = int(snap.get("navLinks") or 0)
    waf_dom = bool(snap.get("wafDom"))

    if waf_dom or (nav_links < 3 and _WAF_DEFINITE_BLOCK_RE.search(combined)):
        code_note = f"HTTP {http_status}" if http_status else "WAF/Anti-Bot Gate"
        snippet = (title or body.splitlines()[0] if body else "Access blocked").strip()[:120]
        return f"Target website blocked automated access ({code_note}: '{snippet}') on '{page.url}'."

    if http_status in (403, 429, 503) and nav_links < 3 and _HTTP_BLOCK_PAGE_TEXT_RE.search(combined):
        snippet = (title or body.splitlines()[0] if body else f"HTTP {http_status}").strip()[:120]
        return f"Target website refused access (HTTP {http_status}: '{snippet}') on '{page.url}'."

    return None


def _css_escape_attr(value: str) -> str:
    return value.replace("\\", "\\\\").replace("'", "\\'")


def _parse_role_selector(selector: str) -> Optional[Tuple[str, str]]:
    m = _ROLE_SELECTOR_RE.match(selector or "")
    if not m:
        return None
    role = m.group(1).lower()
    name = (m.group(2) if m.group(2) is not None else m.group(3) or "").strip()
    if not role or not name:
        return None
    return role, name


def _dynamic_count_regex(label: str) -> Optional[re.Pattern[str]]:
    clean = label.strip()
    if len(clean.split()) < 3 or not _COUNT_CONTEXT_RE.search(clean):
        return None
    parts: List[str] = []
    pos = 0
    for m in _COUNT_TOKEN_RE.finditer(clean):
        parts.append(re.escape(clean[pos:m.start()]))
        parts.append(r"\d[\d.,]*(?:\s*(?:thousand|million|billion|[kmb]))?")
        pos = m.end()
    if pos == 0:
        return None
    parts.append(re.escape(clean[pos:]))
    pattern = r"\s+".join(re.split(r"(?:\\\s)+", "".join(parts)))
    try:
        return re.compile(pattern, re.I)
    except re.error:
        return None


def _build_candidate_locators(page: Page, loc: LocatorStrategy) -> List[Tuple[str, Locator]]:
    """Build ordered (strategy_label, Playwright Locator) pairs for a LocatorStrategy."""
    candidates: List[Tuple[str, Locator]] = []
    parsed_primary_role: Optional[Tuple[str, str]] = None

    if loc.primary and looks_like_dom_selector(loc.primary):
        candidates.append((f"primary({loc.primary})", page.locator(loc.primary)))
        parsed_primary_role = _parse_role_selector(loc.primary)

    for fb in loc.fallbacks:
        if fb and looks_like_dom_selector(fb):
            candidates.append((f"fallback({fb})", page.locator(fb)))

    if parsed_primary_role is not None:
        p_role, p_name = parsed_primary_role
        p_esc = _css_escape_attr(p_name)
        flex_re = _flexible_symbol_whitespace_regex(p_name, anchored=False)
        exact_flex_re = _flexible_symbol_whitespace_regex(p_name, anchored=True)
        try:
            candidates.append((
                f"role_ci({p_role}, name={p_name})",
                page.get_by_role(p_role, name=re.compile(re.escape(p_name), re.I)),  # type: ignore[arg-type]
            ))
        except Exception:
            pass
        if flex_re is not None:
            try:
                candidates.append((
                    f"role_flex_ci({p_role}, name~={p_name})",
                    page.get_by_role(p_role, name=flex_re),  # type: ignore[arg-type]
                ))
            except Exception:
                pass
        for alt_role in _CROSS_ROLE_FALLBACKS.get(p_role, ()):
            try:
                candidates.append((
                    f"cross_role({alt_role}, name={p_name})",
                    page.get_by_role(alt_role, name=re.compile(re.escape(p_name), re.I)),  # type: ignore[arg-type]
                ))
            except Exception:
                pass
            if flex_re is not None:
                try:
                    candidates.append((
                        f"cross_role_flex({alt_role}, name~={p_name})",
                        page.get_by_role(alt_role, name=flex_re),  # type: ignore[arg-type]
                    ))
                except Exception:
                    pass
        if p_role in ("textbox", "searchbox", "combobox"):
            candidates.append((f"label({p_name})", page.get_by_label(p_name, exact=False)))
            candidates.append((f"placeholder({p_name})", page.get_by_placeholder(p_name, exact=False)))
        candidates.append((f"aria_label({p_name})", page.locator(f"[aria-label*='{p_esc}' i]")))
        candidates.append((f"title({p_name})", page.locator(f"[title*='{p_esc}' i]")))
        if p_role not in ("textbox", "searchbox", "combobox"):
            if exact_flex_re is not None:
                candidates.append((
                    f"clickable_text_exact({p_name})",
                    page.locator(_INTERACTIVE_CLICKABLE_SELECTOR).filter(has_text=exact_flex_re),
                ))
                candidates.append((f"text_exact_ci({p_name})", page.get_by_text(exact_flex_re)))
            else:
                candidates.append((f"text_exact({p_name})", page.get_by_text(p_name, exact=True)))
            candidates.append((f"text({p_name})", page.get_by_text(p_name, exact=False)))
            if flex_re is not None:
                candidates.append((f"text_flex_ci({p_name})", page.get_by_text(flex_re)))
        count_re = _dynamic_count_regex(p_name)
        if count_re is not None:
            try:
                candidates.append((
                    f"role_count_ci({p_role}, name~={p_name})",
                    page.get_by_role(p_role, name=count_re),  # type: ignore[arg-type]
                ))
            except Exception:
                pass
            candidates.append((
                f"text_count_ci({p_name})",
                page.get_by_text(count_re),
            ))

    for attr_id in (loc.test_id, loc.semantic_id):
        if not attr_id:
            continue
        clean = attr_id.strip()
        if not clean:
            continue
        if looks_like_dom_selector(clean):
            candidates.append((f"selector({clean})", page.locator(clean)))
            continue
        escaped = _css_escape_attr(clean)
        candidates.append((
            f"test_attr({clean})",
            page.locator(
                f"[data-testid='{escaped}'], [data-test='{escaped}'], "
                f"[data-cy='{escaped}'], [data-qa='{escaped}']"
            ),
        ))
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]*", clean):
            candidates.append((f"id_or_name({clean})", page.locator(f"#{clean}, [name='{escaped}']")))
        candidates.append((f"aria_label({clean})", page.locator(f"[aria-label*='{escaped}' i]")))

    if loc.role and loc.name:
        try:
            candidates.append((
                f"role({loc.role}, name={loc.name})",
                page.get_by_role(loc.role, name=re.compile(re.escape(loc.name), re.I)),  # type: ignore[arg-type]
            ))
        except Exception:
            pass
        role_flex = _flexible_symbol_whitespace_regex(loc.name, anchored=False)
        if role_flex is not None:
            try:
                candidates.append((
                    f"role_flex({loc.role}, name~={loc.name})",
                    page.get_by_role(loc.role, name=role_flex),  # type: ignore[arg-type]
                ))
            except Exception:
                pass

    if loc.label:
        candidates.append((f"label({loc.label})", page.get_by_label(loc.label, exact=False)))

    if loc.placeholder:
        candidates.append((f"placeholder({loc.placeholder})", page.get_by_placeholder(loc.placeholder, exact=False)))

    if loc.text:
        exact_txt_re = _flexible_symbol_whitespace_regex(loc.text, anchored=True)
        flex_txt_re = _flexible_symbol_whitespace_regex(loc.text, anchored=False)
        if exact_txt_re is not None:
            candidates.append((f"text_exact_ci({loc.text})", page.get_by_text(exact_txt_re)))
        candidates.append((f"text({loc.text})", page.get_by_text(loc.text, exact=False)))
        if flex_txt_re is not None:
            candidates.append((f"text_flex_ci({loc.text})", page.get_by_text(flex_txt_re)))
        stripped_txt = _strip_ui_descriptor(loc.text)
        if stripped_txt:
            candidates.append((f"clickable_text_stripped({stripped_txt})", page.locator(_INTERACTIVE_CLICKABLE_SELECTOR).filter(has_text=re.compile(re.escape(stripped_txt), re.I))))
            candidates.append((f"text_stripped({stripped_txt})", page.get_by_text(stripped_txt, exact=False)))
    elif loc.name and not loc.role:
        exact_nm_re = _flexible_symbol_whitespace_regex(loc.name, anchored=True)
        flex_nm_re = _flexible_symbol_whitespace_regex(loc.name, anchored=False)
        if exact_nm_re is not None:
            candidates.append((f"text_exact_ci({loc.name})", page.get_by_text(exact_nm_re)))
        candidates.append((f"text({loc.name})", page.get_by_text(loc.name, exact=False)))
        if flex_nm_re is not None:
            candidates.append((f"text_flex_ci({loc.name})", page.get_by_text(flex_nm_re)))
        stripped_nm = _strip_ui_descriptor(loc.name)
        if stripped_nm:
            candidates.append((f"clickable_text_stripped({stripped_nm})", page.locator(_INTERACTIVE_CLICKABLE_SELECTOR).filter(has_text=re.compile(re.escape(stripped_nm), re.I))))
            candidates.append((f"text_stripped({stripped_nm})", page.get_by_text(stripped_nm, exact=False)))

    if loc.semantic_id and not looks_like_dom_selector(loc.semantic_id):
        human = re.sub(r"[-_]+", " ", loc.semantic_id).strip()
        short_human = _strip_ui_descriptor(human)
        for label_candidate in dict.fromkeys([human, short_human]):
            if label_candidate and len(label_candidate) >= 2:
                if loc.role:
                    try:
                        candidates.append((
                            f"semantic_role({loc.role}, {label_candidate})",
                            page.get_by_role(loc.role, name=re.compile(re.escape(label_candidate), re.I)),  # type: ignore[arg-type]
                        ))
                    except Exception:
                        pass
                candidates.append((f"semantic_clickable({label_candidate})", page.locator(_INTERACTIVE_CLICKABLE_SELECTOR).filter(has_text=re.compile(re.escape(label_candidate), re.I))))
                candidates.append((f"semantic_text({label_candidate})", page.get_by_text(label_candidate, exact=False)))

    return candidates


def resolve_locator(
    page: Page,
    loc: LocatorStrategy,
    timeout_ms: int = 8000,
    require_visible: bool = True,
) -> Tuple[Locator, str, int]:
    """Resolve the first matching Playwright Locator using prioritized strategies.

    Returns (resolved_single_locator, strategy_used, total_matches).
    """
    candidates = _build_candidate_locators(page, loc)
    if not candidates:
        raise ClassifiedExecutionError(
            "No valid locator strategies could be constructed.",
            FailureClassification.TEST_CASE_ERROR,
        )

    deadline = time.time() + (timeout_ms / 1000.0)
    last_tried: List[str] = []
    counted = False
    hidden_only = False

    while True:
        last_tried = []
        for label, candidate in candidates:
            last_tried.append(label)
            try:
                count = candidate.count()
            except Exception:
                continue
            counted = True
            if count <= 0:
                continue
            if require_visible:
                # Pick first visible match if multiple exist (handles responsive/collapsed DOM duplicates)
                for idx in range(min(count, 25)):
                    nth = candidate.nth(idx)
                    try:
                        if nth.is_visible():
                            return nth, label, count
                    except Exception:
                        continue
                hidden_only = True
            else:
                return candidate.first, label, count

        if time.time() >= deadline:
            break
        page.wait_for_timeout(75)

    avail: List[str] = []
    try:
        avail = page.evaluate("""() => {
            const els = Array.from(document.querySelectorAll('a, button, input, select, [role="button"], [role="link"]'));
            return els.map(e => (e.innerText || e.getAttribute('aria-label') || e.getAttribute('placeholder') || e.name || '').trim())
                      .filter(t => t.length > 0 && t.length < 40).slice(0, 8);
        }""")
    except Exception:
        pass
    hint = f" Available elements: {avail}" if avail else ""
    raise ClassifiedExecutionError(
        f"Locator not found (require_visible={require_visible}) on '{page.url}'. Tried: {last_tried[:6]}.{hint}",
        FailureClassification.LOCATOR_FAILURE,
        # Zero is evidence only when a count was actually taken and nothing
        # matched: hidden matches are not "no element matches".
        candidates=0 if counted and not hidden_only else None,
    )


def _classify_exception(exc: Exception) -> FailureClassification:
    if isinstance(exc, ClassifiedExecutionError):
        return exc.classification
    msg = str(exc)
    if any(tok in msg for tok in (
        "ERR_INTERNET_DISCONNECTED",
        "ERR_NAME_NOT_RESOLVED",
        "ERR_CONNECTION_REFUSED",
        "ERR_CONNECTION_RESET",
        "ERR_NETWORK_CHANGED",
        "Page.goto: Timeout",
        "BrowserType.launch",
    )):
        return FailureClassification.INFRASTRUCTURE_ERROR
    if "401" in msg or "403" in msg or "login" in msg.lower() and "auth" in msg.lower():
        return FailureClassification.AUTH_FAILURE
    if "Locator" in msg or "waiting for locator" in msg or "not found" in msg.lower():
        return FailureClassification.LOCATOR_FAILURE
    if "Assertion failed" in msg:
        return FailureClassification.ASSERTION_FAILURE
    return FailureClassification.APPLICATION_FAILURE


def resolve_storage_state(auth: AuthConfig) -> Tuple[Optional[Any], str]:
    """Return (storage_state for new_context, error). Never echoes or probes client paths.

    Content in `auth.storage_state` is used as is. `auth.storage_state_path` is
    only a file name under the server's STORAGE_STATE_DIR; with no such
    directory configured, any path is refused before touching the disk.
    """
    if auth.storage_state:
        return dict(auth.storage_state), ""
    if not auth.storage_state_path:
        return None, "storage_state authentication requires auth.storage_state content."
    base_dir = get_settings().storage_state_dir
    if not base_dir:
        return None, (
            "auth.storage_state_path is not accepted by this server; "
            "send the storage state content in auth.storage_state instead."
        )
    try:
        candidate = safe_join_within_base(base_dir, auth.storage_state_path)
    except ValueError:
        return None, "auth.storage_state_path must be a file name inside the server's storage-state directory."
    if not os.path.isfile(candidate):
        return None, "auth.storage_state_path names no file in the server's storage-state directory."
    return candidate, ""


def _apply_auth_before_steps(page: Page, auth: AuthConfig, safety_kwargs: Optional[Dict[str, Any]] = None) -> None:
    if not auth.required and auth.mode == "none":
        return
    if auth.mode == "storage_state":
        # Already resolved, and refused if unusable, when the context was built.
        return
    if auth.mode == "login_flow":
        if not auth.login_url or not auth.username or not auth.password:
            raise ClassifiedExecutionError(
                "login_flow authentication requires login_url, username, and password.",
                FailureClassification.AUTH_FAILURE,
            )
        norm_login = normalize_url(auth.login_url)
        if safety_kwargs is not None:
            assert_url_safe_to_connect(norm_login, **safety_kwargs)
        resp = page.goto(norm_login, wait_until="domcontentloaded", timeout=_resolve_nav_timeout_ms(20000))
        if resp is not None and resp.status in (401, 403):
            raise ClassifiedExecutionError(
                f"Login page returned HTTP {resp.status}.",
                FailureClassification.AUTH_FAILURE,
            )
        user_loc = LocatorStrategy(
            primary=auth.username_selector,
            placeholder="email",
            label="email",
            fallbacks=["input[type='email']", "input[name*='user' i]", "input[name*='email' i]"],
        )
        pass_loc = LocatorStrategy(
            primary=auth.password_selector,
            placeholder="password",
            label="password",
            fallbacks=["input[type='password']", "input[name*='pass' i]"],
        )
        submit_loc = LocatorStrategy(
            primary=auth.submit_selector,
            role="button",
            name="Login",
            fallbacks=["button[type='submit']", "input[type='submit']"],
        )
        u_el, _, _ = resolve_locator(page, user_loc, timeout_ms=5000)
        u_el.fill(auth.username)
        p_el, _, _ = resolve_locator(page, pass_loc, timeout_ms=5000)
        p_el.fill(auth.password)
        s_el, _, _ = resolve_locator(page, submit_loc, timeout_ms=5000)
        s_el.click()
        try:
            page.wait_for_load_state("networkidle", timeout=5000)
        except Exception:
            pass
        # Verify post-login didn't immediately show an auth rejection banner
        try:
            body_low = (page.locator("body").inner_text(timeout=1500) or "").lower()
            if any(tok in body_low for tok in ("invalid credentials", "authentication failed", "invalid username or password")):
                raise ClassifiedExecutionError(
                    "login_flow failed: authentication rejected by target application.",
                    FailureClassification.AUTH_FAILURE,
                )
        except ClassifiedExecutionError:
            raise
        except Exception:
            pass


def _resolve_nav_timeout_ms(step_timeout_ms: int = 30000) -> int:
    """Resolve adaptive navigation timeout without short hardcoded cutoffs.

    Reads optional PLAYWRIGHT_NAV_TIMEOUT_MS (0 = unlimited, >0 = ceiling in ms).
    Defaults to max(step_timeout_ms, 60000) so heavy SPAs finish loading naturally
    and advance to the next step immediately once ready, without hanging forever.
    """
    raw = os.getenv("PLAYWRIGHT_NAV_TIMEOUT_MS")
    if raw is not None and raw.strip() != "":
        val = int(raw.strip())
        if val == 0:
            return 0
        return max(step_timeout_ms, val)
    return max(step_timeout_ms, 60000)


def _execute_step(page: Page, step: UIStepSpec, spec: FunctionalUITestSpec) -> Tuple[Dict[str, Any], Page]:
    action = step.action.lower()
    timeout_ms = step.timeout_ms or spec.timeout_ms
    meta: Dict[str, Any] = {"step": step.step_number, "action": action, "status": "passed"}

    if action == UIActionType.NAVIGATE.value:
        target_url = normalize_url(str(step.value or spec.target_url or ""))
        nav_timeout = _resolve_nav_timeout_ms(timeout_ms)
        resp = None
        try:
            resp = page.goto(
                target_url,
                wait_until="domcontentloaded",
                timeout=nav_timeout,
            )
        except Exception as nav_err:
            if "Timeout" in str(nav_err) and not page.is_closed():
                # Heavy SPAs with persistent analytics/ServiceWorkers can stall domcontentloaded
                # even after the document committed; recover via commit + hydration poll once.
                curr_after_timeout = page.url or ""
                if curr_after_timeout.startswith(("http://", "https://")):
                    _wait_for_spa_hydration(page, timeout_ms=5000)
                    meta["nav_recovered"] = "committed_before_timeout"
                else:
                    try:
                        resp = page.goto(
                            target_url,
                            wait_until="commit",
                            timeout=min(nav_timeout, 30000) if nav_timeout > 0 else 30000,
                        )
                        meta["nav_recovered"] = "commit_retry"
                    except Exception as retry_err:
                        raise ClassifiedExecutionError(
                            f"Navigation to '{target_url}' failed: {retry_err}",
                            FailureClassification.INFRASTRUCTURE_ERROR,
                        ) from retry_err
            else:
                raise ClassifiedExecutionError(
                    f"Navigation to '{target_url}' failed: {nav_err}",
                    FailureClassification.INFRASTRUCTURE_ERROR,
                ) from nav_err
        http_code = resp.status if resp is not None else None
        if http_code and http_code >= 500 and spec.category != "negative":
            meta["http_status"] = http_code
        idle_raw = os.getenv("PLAYWRIGHT_NETWORKIDLE_TIMEOUT_MS", "150").strip()
        idle_ms = int(idle_raw) if idle_raw.isdigit() else 150
        if idle_ms > 0:
            try:
                page.wait_for_load_state("networkidle", timeout=idle_ms)
            except Exception:
                pass
        _wait_for_spa_hydration(page, timeout_ms=5500)
        block_msg = _detect_site_block(page, http_status=http_code)
        if block_msg:
            raise ClassifiedExecutionError(
                block_msg,
                FailureClassification.SITE_BLOCKED,
                blocked_reason="site_blocked",
            )
        actual_url = page.url or ""
        req_path = (urlparse(target_url).path or "/").rstrip("/") or "/"
        act_path = (urlparse(actual_url).path or "/").rstrip("/") or "/"
        if actual_url and req_path.lower() != act_path.lower() and (
            req_path != "/" or _AUTH_PATH_RE.search(act_path)
        ):
            meta["requested_url"] = target_url
            meta["actual_url"] = actual_url
            meta["redirected"] = True
        return meta, page

    if action in (
        UIActionType.GO_BACK.value,
        UIActionType.GO_FORWARD.value,
        UIActionType.RELOAD.value,
    ):
        nav_timeout = _resolve_nav_timeout_ms(timeout_ms)
        before_url = page.url or ""
        try:
            if action == UIActionType.GO_BACK.value:
                resp = page.go_back(wait_until="domcontentloaded", timeout=nav_timeout)
            elif action == UIActionType.GO_FORWARD.value:
                resp = page.go_forward(wait_until="domcontentloaded", timeout=nav_timeout)
            else:
                resp = page.reload(wait_until="domcontentloaded", timeout=nav_timeout)
        except Exception as nav_err:
            raise ClassifiedExecutionError(
                f"Browser history action '{action}' failed: {nav_err}",
                FailureClassification.INFRASTRUCTURE_ERROR,
            ) from nav_err
        if resp is None and action != UIActionType.RELOAD.value:
            # Allow client-side SPA routers (popstate / pushState) a short beat to update URL
            try:
                page.wait_for_timeout(150)
            except Exception:
                pass
            if (page.url or "") == before_url:
                meta["note"] = f"No browser history entry returned for {action}."
        elif resp and resp.status >= 500 and spec.category != "negative":
            meta["http_status"] = resp.status
        _wait_for_spa_hydration(page, timeout_ms=4000)
        after_url = page.url or ""
        meta["from_url"] = before_url
        meta["to_url"] = after_url
        meta["page_url"] = after_url
        meta["history_moved"] = before_url != after_url
        return meta, page

    if action == UIActionType.WAIT_FOR.value:
        if isinstance(step.value, (int, float)) or (isinstance(step.value, str) and step.value.isdigit()):
            ms = int(step.value)
            page.wait_for_timeout(ms if ms > 100 else ms * 1000)
            return meta, page
        if step.locator and step.locator.has_any_signal():
            _, strat, count = resolve_locator(page, step.locator, timeout_ms=timeout_ms, require_visible=True)
            meta["locator_strategy"] = strat
            meta["match_count"] = count
            return meta, page
        raise ClassifiedExecutionError(
            f"Step {step.step_number} (wait_for) requires a duration or locator.",
            FailureClassification.TEST_CASE_ERROR,
        )

    if action == UIActionType.SCROLL.value:
        if step.locator and step.locator.has_any_signal():
            el, strat, _ = resolve_locator(page, step.locator, timeout_ms=timeout_ms, require_visible=False)
            el.scroll_into_view_if_needed(timeout=timeout_ms)
            meta["locator_strategy"] = strat
        else:
            page.evaluate("window.scrollBy(0, 500)")
        return meta, page

    if action == UIActionType.PRESS.value:
        key = str(step.value or "Enter")
        if step.locator and step.locator.has_any_signal():
            el, strat, _ = resolve_locator(page, step.locator, timeout_ms=timeout_ms)
            el.press(key, timeout=timeout_ms)
            meta["locator_strategy"] = strat
        else:
            page.keyboard.press(key)
        return meta, page

    # All remaining actions require a locator
    if not step.locator or not step.locator.has_any_signal():
        raise ClassifiedExecutionError(
            f"Step {step.step_number} ({action}) requires a valid locator.",
            FailureClassification.TEST_CASE_ERROR,
        )

    el, strat, count = resolve_locator(page, step.locator, timeout_ms=timeout_ms, require_visible=True)
    meta["locator_strategy"] = strat
    meta["match_count"] = count
    try:
        return _perform_located(page, step, spec, el, meta, timeout_ms, action)
    except Exception as exc:
        # The element was found but the action failed: say how many matched,
        # since an ambiguous locator is the usual cause (R-R4).
        # Only a raw error from acting on the element: a classified error
        # (an assertion, a navigation) is not about how many elements matched.
        if not isinstance(exc, ClassifiedExecutionError) and getattr(exc, "candidates", None) is None:
            try:
                exc.candidates = count  # type: ignore[attr-defined]
            except Exception:
                pass
        raise


def _perform_located(page, step, spec, el, meta, timeout_ms, action):  # noqa: ANN001, ANN202
    """The action half of `_execute_step`, for a step whose element was found."""

    if action == UIActionType.CLICK.value:
        prev_count = len(page.context.pages)
        prev_url = page.url or ""
        click_timeout = min(max(timeout_ms, 3000), 10000)
        try:
            el.scroll_into_view_if_needed(timeout=min(timeout_ms, 5000))
        except Exception:
            pass
        try:
            el.click(timeout=click_timeout)
        except Exception as click_err:
            err_low = str(click_err).lower()
            if any(
                tok in err_low
                for tok in (
                    "intercepts pointer events",
                    "not stable",
                    "outside of the viewport",
                    "timeout",
                    "detached from dom",
                )
            ):
                try:
                    el.evaluate("e => e.scrollIntoView({block: 'center', inline: 'center'})")
                except Exception:
                    pass
                try:
                    page.wait_for_timeout(150)
                except Exception:
                    pass
                el.click(timeout=click_timeout)
            else:
                raise
        active_page = page
        if len(page.context.pages) > prev_count:
            active_page = page.context.pages[-1]
        try:
            active_page.wait_for_load_state("domcontentloaded", timeout=3000)
        except Exception:
            pass
        if (active_page.url or "") != prev_url:
            _wait_for_spa_hydration(active_page, timeout_ms=4000)
        return meta, active_page

    if action == UIActionType.FILL.value:
        if step.value is None:
            raise ClassifiedExecutionError(
                f"Step {step.step_number} (fill) has no input value.",
                FailureClassification.TEST_DATA_FAILURE,
            )
        el.fill(str(step.value), timeout=timeout_ms)
        return meta, page

    if action == UIActionType.SELECT.value:
        el_info = ""
        try:
            el_info = str(
                el.evaluate(
                    "e => `${(e.tagName || '').toLowerCase()}:${(e.getAttribute('type') || '').toLowerCase()}:${(e.getAttribute('role') || '').toLowerCase()}`"
                )
                or ""
            )
        except Exception:
            el_info = ""
        tag, el_type, el_role = (el_info.split(":") + ["", "", ""])[:3]
        if tag != "select" and (el_type in ("radio", "checkbox") or el_role in ("radio", "checkbox")):
            try:
                el.check(timeout=timeout_ms)
            except Exception:
                el.click(timeout=timeout_ms)
        else:
            el.select_option(str(step.value or ""), timeout=timeout_ms)
        return meta, page

    if action == UIActionType.CHECK.value:
        el.check(timeout=timeout_ms)
        return meta, page

    if action == UIActionType.UNCHECK.value:
        el.uncheck(timeout=timeout_ms)
        return meta, page

    if action == UIActionType.HOVER.value:
        el.hover(timeout=timeout_ms)
        return meta, page

    if action == UIActionType.FOCUS.value:
        el.focus(timeout=timeout_ms)
        return meta, page

    if action == UIActionType.ASSERT.value:
        expected_text = str(step.value) if step.value is not None else ""
        actual_text = el.inner_text(timeout=timeout_ms)
        if expected_text and expected_text.lower() not in actual_text.lower():
            raise ClassifiedExecutionError(
                f"Assertion failed: expected '{expected_text}' in element text '{actual_text[:200]}'",
                FailureClassification.ASSERTION_FAILURE,
            )
        return meta, page

    raise ClassifiedExecutionError(
        f"Unsupported UI action '{action}' at step {step.step_number}.",
        FailureClassification.UNSUPPORTED_TEST,
    )


#: Assertions answered by reading one property of a resolved element. Grouped
#: so the resolve-and-report half is written once: every one of them needs the
#: element, and an assertion that silently skipped resolving it would be
#: asserting about the whole document.
_STATE_ASSERTIONS = frozenset({
    AssertionType.ELEMENT_ENABLED.value,
    AssertionType.ELEMENT_DISABLED.value,
    AssertionType.ELEMENT_ATTACHED.value,
    AssertionType.ELEMENT_DETACHED.value,
    AssertionType.ELEMENT_CHECKED.value,
    AssertionType.ELEMENT_UNCHECKED.value,
    AssertionType.ELEMENT_FOCUSED.value,
    AssertionType.INPUT_VALUE.value,
    AssertionType.SELECTED_OPTION.value,
})


def _element_state(el: Any, atype: str, val_str: str) -> Tuple[Any, Any]:
    """`(actual, expected)` for one element-state assertion.

    Returned as a pair rather than a boolean so the failure message can say
    what the page held, which is the difference between "this failed" and a
    diagnosis somebody can act on.
    """
    if atype == AssertionType.ELEMENT_ENABLED.value:
        return el.is_enabled(), True
    if atype == AssertionType.ELEMENT_DISABLED.value:
        return el.is_enabled(), False
    if atype == AssertionType.ELEMENT_CHECKED.value:
        return el.is_checked(), True
    if atype == AssertionType.ELEMENT_UNCHECKED.value:
        return el.is_checked(), False
    if atype == AssertionType.ELEMENT_FOCUSED.value:
        return bool(el.evaluate("node => node === document.activeElement")), True
    if atype == AssertionType.INPUT_VALUE.value:
        return (el.input_value() or "").strip(), val_str.strip()
    if atype == AssertionType.SELECTED_OPTION.value:
        # Either the option's value or its visible label: a case says "India"
        # and the markup may carry `value="IN"`, and refusing one of the two
        # would make the assertion depend on markup the evidence never saw.
        value = (el.input_value() or "").strip()
        if value == val_str.strip():
            return value, val_str.strip()
        label = (
            el.evaluate("node => node.selectedOptions ? (node.selectedOptions[0] || {}).label : ''")
            or ""
        ).strip()
        return (label or value), val_str.strip()
    # `element_attached` is answered by resolving at all, so it never reaches
    # here; anything else is a programming error rather than a test failure.
    raise ClassifiedExecutionError(
        f"Unsupported assertion type '{atype}'.",
        FailureClassification.UNSUPPORTED_TEST,
    )


def _execute_assertion(
    page: Page,
    idx: int,
    ast: AssertionSpec,
    dialog_logs: List[str],
    timeout_ms: int = 8000,
) -> Dict[str, Any]:
    atype = canonical_assertion_type(ast.type)
    val_str = str(ast.value) if ast.value is not None else ""
    # Labelled `Expected N` rather than `Assertion N`: an orchestrator reads
    # the results of a case's `expected[]` list by this prefix to tell a check
    # that held from a step that merely ran. `action` stays the assertion type,
    # so the semantics are unchanged.
    res: Dict[str, Any] = {"step": assertion_step_label(idx), "action": atype, "status": "passed"}

    if atype == AssertionType.URL_CONTAINS.value:
        curr = page.url
        if val_str.lower() not in curr.lower():
            raise ClassifiedExecutionError(
                f"Assertion failed [url_contains]: expected URL to contain '{val_str}', actual '{curr}'",
                FailureClassification.ASSERTION_FAILURE,
            )
        return res

    if atype == AssertionType.URL_EQUALS.value:
        curr = page.url
        if curr.rstrip("/").lower() != val_str.rstrip("/").lower():
            raise ClassifiedExecutionError(
                f"Assertion failed [url_equals]: expected '{val_str}', actual '{curr}'",
                FailureClassification.ASSERTION_FAILURE,
            )
        return res

    if atype == AssertionType.URL_NOT_CONTAINS.value:
        curr = page.url
        if val_str.lower() in curr.lower():
            raise ClassifiedExecutionError(
                f"Assertion failed [url_not_contains]: URL '{curr}' unexpectedly contains '{val_str}'",
                FailureClassification.ASSERTION_FAILURE,
            )
        return res

    if atype in (AssertionType.URL_MATCHES.value, "url_match"):
        curr = page.url
        if not re.search(val_str, curr):
            raise ClassifiedExecutionError(
                f"Assertion failed [url_matches]: URL '{curr}' does not match '{val_str}'",
                FailureClassification.ASSERTION_FAILURE,
            )
        return res

    if atype in (AssertionType.TITLE_CONTAINS.value, "page_title_contains"):
        curr_title = page.title() or ""
        if val_str.lower() not in curr_title.lower():
            raise ClassifiedExecutionError(
                f"Assertion failed [title_contains]: expected '{val_str}' in title '{curr_title}'",
                FailureClassification.ASSERTION_FAILURE,
            )
        return res

    if atype in (AssertionType.ELEMENT_VISIBLE.value, "visible", "assert_visible"):
        if not ast.target or not ast.target.has_any_signal():
            raise ClassifiedExecutionError(
                f"Assertion failed [element_visible]: missing target locator.",
                FailureClassification.TEST_CASE_ERROR,
            )
        _, strat, _ = resolve_locator(page, ast.target, timeout_ms=timeout_ms, require_visible=True)
        res["locator_strategy"] = strat
        return res

    if atype in (AssertionType.ELEMENT_NOT_VISIBLE.value, "not_visible"):
        if not ast.target or not ast.target.has_any_signal():
            raise ClassifiedExecutionError(
                "Assertion failed [element_not_visible]: missing target locator.",
                FailureClassification.TEST_CASE_ERROR,
            )
        try:
            el, _, _ = resolve_locator(page, ast.target, timeout_ms=1500, require_visible=True)
            if el.is_visible():
                raise ClassifiedExecutionError(
                    "Assertion failed [element_not_visible]: element is unexpectedly visible.",
                    FailureClassification.ASSERTION_FAILURE,
                )
        except ClassifiedExecutionError as exc:
            if exc.classification == FailureClassification.LOCATOR_FAILURE:
                return res
            raise
        return res

    if atype == AssertionType.ELEMENT_ENABLED.value:
        if not ast.target or not ast.target.has_any_signal():
            raise ClassifiedExecutionError(
                "Assertion failed [element_enabled]: missing target locator.",
                FailureClassification.TEST_CASE_ERROR,
            )
        el, strat, _ = resolve_locator(page, ast.target, timeout_ms=timeout_ms, require_visible=True)
        if not el.is_enabled():
            raise ClassifiedExecutionError(
                "Assertion failed [element_enabled]: element is disabled.",
                FailureClassification.ASSERTION_FAILURE,
            )
        res["locator_strategy"] = strat
        return res

    if atype in (AssertionType.TEXT_CONTAINS.value, "contains_text"):
        def _matches_text(raw_haystack: str) -> bool:
            hay = raw_haystack if ast.case_sensitive else raw_haystack.lower()
            ndl = val_str if ast.case_sensitive else val_str.lower()
            if ndl in hay:
                return True
            if not ast.case_sensitive:
                norm_hay = re.sub(r"[\s\u00a0\u202f]+", " ", hay)
                norm_ndl = re.sub(r"[\s\u00a0\u202f]+", " ", ndl).strip()
                if norm_ndl and norm_ndl in norm_hay:
                    return True
                flex_re = _flexible_symbol_whitespace_regex(val_str, anchored=False)
                if flex_re is not None and flex_re.search(raw_haystack):
                    return True
            return False

        el_target: Optional[Locator] = None
        if ast.target and ast.target.has_any_signal():
            el_target, strat, _ = resolve_locator(page, ast.target, timeout_ms=timeout_ms, require_visible=False)
            res["locator_strategy"] = strat
            target_text = el_target.inner_text()
        else:
            target_text = page.locator("body").inner_text()

        if not _matches_text(target_text):
            # If body/element is still hydrating (empty) or updating asynchronously, poll briefly.
            is_local = any(h in (page.url or "") for h in ("127.0.0.1", "localhost"))
            poll_ms = min(timeout_ms, 4500) if not target_text.strip() else (250 if is_local else min(timeout_ms, 1800))
            deadline = time.time() + (poll_ms / 1000.0)
            while time.time() < deadline:
                if not target_text.strip():
                    _wait_for_spa_hydration(page, timeout_ms=min(1200, poll_ms))
                else:
                    try:
                        page.wait_for_timeout(120)
                    except Exception:
                        break
                try:
                    target_text = el_target.inner_text() if el_target is not None else page.locator("body").inner_text()
                except Exception:
                    break
                if _matches_text(target_text):
                    return res

        if not _matches_text(target_text):
            raise ClassifiedExecutionError(
                f"Assertion failed [text_contains]: expected '{val_str}' in visible text '{target_text[:200]}'",
                FailureClassification.ASSERTION_FAILURE,
            )
        return res

    if atype in (AssertionType.NOT_TEXT_CONTAINS.value, "not_contains_text"):
        if ast.target and ast.target.has_any_signal():
            el, _, _ = resolve_locator(page, ast.target, timeout_ms=timeout_ms, require_visible=False)
            target_text = el.inner_text()
        else:
            target_text = page.locator("body").inner_text()
        haystack = target_text if ast.case_sensitive else target_text.lower()
        needle = val_str if ast.case_sensitive else val_str.lower()
        if needle in haystack:
            raise ClassifiedExecutionError(
                f"Assertion failed [not_text_contains]: text '{val_str}' unexpectedly present.",
                FailureClassification.ASSERTION_FAILURE,
            )
        return res

    if atype == AssertionType.TEXT_EQUALS.value:
        if ast.target and ast.target.has_any_signal():
            el, _, _ = resolve_locator(page, ast.target, timeout_ms=timeout_ms, require_visible=False)
            target_text = el.inner_text().strip()
        else:
            target_text = page.locator("body").inner_text().strip()
        if (target_text != val_str.strip()) if ast.case_sensitive else (target_text.lower() != val_str.strip().lower()):
            raise ClassifiedExecutionError(
                f"Assertion failed [text_equals]: expected '{val_str}', actual '{target_text[:200]}'",
                FailureClassification.ASSERTION_FAILURE,
            )
        return res

    if atype == AssertionType.ATTRIBUTE_EQUALS.value:
        attr_name = ast.attribute.strip() if isinstance(ast.attribute, str) and ast.attribute.strip() else ""
        expected_attr_val = val_str
        if not attr_name and "=" in val_str:
            lhs, rhs = val_str.split("=", 1)
            if lhs.strip():
                attr_name = lhs.strip()
                expected_attr_val = rhs
        if not ast.target or not ast.target.has_any_signal() or not attr_name:
            raise ClassifiedExecutionError(
                "Assertion failed [attribute_equals]: requires target locator and attribute name.",
                FailureClassification.TEST_CASE_ERROR,
            )
        el, _, _ = resolve_locator(page, ast.target, timeout_ms=timeout_ms, require_visible=False)
        actual_attr = el.get_attribute(attr_name)
        if str(actual_attr) != expected_attr_val:
            raise ClassifiedExecutionError(
                f"Assertion failed [attribute_equals]: {attr_name}='{actual_attr}' != '{expected_attr_val}'",
                FailureClassification.ASSERTION_FAILURE,
            )
        return res

    if atype == AssertionType.TITLE_EQUALS.value:
        curr_title = (page.title() or "").strip()
        if curr_title != val_str.strip():
            raise ClassifiedExecutionError(
                f"Assertion failed [title_equals]: expected '{val_str}', actual '{curr_title}'",
                FailureClassification.ASSERTION_FAILURE,
            )
        return res

    # --- element state ------------------------------------------------------
    #
    # Each of these resolves the element the same way `element_visible` does
    # and then reads one property of it. They exist because the alternative
    # was expressing a state claim as the nearest assertion that *was*
    # available: a case stating "the checkbox is checked" became
    # `element_visible` on the checkbox, which holds whether or not it is
    # checked. See `app/contracts/assertions.py` in the Phase 1 backend.
    if atype in _STATE_ASSERTIONS:
        if not ast.target or not ast.target.has_any_signal():
            raise ClassifiedExecutionError(
                f"Assertion failed [{atype}]: missing target locator.",
                FailureClassification.TEST_CASE_ERROR,
            )
        want_attached = atype != AssertionType.ELEMENT_DETACHED.value
        if atype == AssertionType.ELEMENT_DETACHED.value:
            try:
                resolve_locator(page, ast.target, timeout_ms=1500, require_visible=False)
            except ClassifiedExecutionError as exc:
                if exc.classification == FailureClassification.LOCATOR_FAILURE:
                    return res
                raise
            raise ClassifiedExecutionError(
                "Assertion failed [element_detached]: the element is still in the DOM.",
                FailureClassification.ASSERTION_FAILURE,
            )
        el, strat, _ = resolve_locator(
            page, ast.target, timeout_ms=timeout_ms, require_visible=False
        )
        res["locator_strategy"] = strat
        if atype == AssertionType.ELEMENT_ATTACHED.value and want_attached:
            return res
        actual, expected = _element_state(el, atype, val_str)
        if actual != expected:
            raise ClassifiedExecutionError(
                f"Assertion failed [{atype}]: expected {expected!r}, actual {actual!r}",
                FailureClassification.ASSERTION_FAILURE,
            )
        return res

    if atype == AssertionType.ELEMENT_COUNT.value:
        if not ast.target or not ast.target.primary:
            raise ClassifiedExecutionError(
                "Assertion failed [element_count]: needs a primary selector to count.",
                FailureClassification.TEST_CASE_ERROR,
            )
        try:
            wanted = int(str(val_str).strip())
        except ValueError:
            raise ClassifiedExecutionError(
                f"Assertion failed [element_count]: '{val_str}' is not a whole number.",
                FailureClassification.TEST_CASE_ERROR,
            ) from None
        actual_count = page.locator(ast.target.primary).count()
        if actual_count != wanted:
            raise ClassifiedExecutionError(
                f"Assertion failed [element_count]: expected {wanted}, found {actual_count} "
                f"matching '{ast.target.primary}'",
                FailureClassification.ASSERTION_FAILURE,
            )
        return res

    if atype == AssertionType.NO_DIALOG.value:
        if dialog_logs:
            raise ClassifiedExecutionError(
                f"Assertion failed [no_dialog]: unexpected browser dialog occurred: {dialog_logs}",
                FailureClassification.APPLICATION_FAILURE,
            )
        return res

    raise ClassifiedExecutionError(
        f"Unsupported assertion type '{atype}'.",
        FailureClassification.UNSUPPORTED_TEST,
    )


def _coerce_spec(test_case: Any, base_url: str = "") -> FunctionalUITestSpec:
    if isinstance(test_case, FunctionalUITestSpec):
        return test_case
    if isinstance(test_case, dict):
        if test_case.get("schema_version") == "2.0" and "steps" in test_case:
            return FunctionalUITestSpec.model_validate(test_case)
        adapted = adapt_payload(test_case, base_url=base_url)
        if adapted.ui_tests:
            return adapted.ui_tests[0]
        if adapted.excluded_tests:
            ex = adapted.excluded_tests[0]
            return FunctionalUITestSpec(
                test_id=ex.test_id,
                title=ex.title,
                manual_only=True,
                unsupported_reasons=[ex.reason],
            )
    return FunctionalUITestSpec(
        test_id=str(getattr(test_case, "test_id", "UNKNOWN")),
        title="Invalid test case",
        unsupported_reasons=["Input test case could not be adapted to FunctionalUITestSpec."],
    )


def _run_spec_in_browser(
    spec: FunctionalUITestSpec,
    browser: Browser,
    *,
    run_id: str,
    browser_type: str = "chromium",
    evidence_store: Optional[EvidenceStore] = None,
    take_screenshots: bool = True,
    verify_tls: Optional[bool] = None,
    safety_kwargs: Optional[Dict[str, Any]] = None,
    hitl_enabled: Optional[bool] = None,
    hitl_timeout_seconds: Optional[int] = None,
    persist_db: bool = False,
    hitl_fail_fast: bool = False,
    headless: bool = True,
    shared_context: Optional[BrowserContext] = None,
    shared_page: Optional[Page] = None,
) -> Dict[str, Any]:
    """Execute one validated FunctionalUITestSpec inside an isolated BrowserContext."""
    settings = get_settings()
    store = evidence_store or get_evidence_store()
    tls_verify = settings.default_verify_tls if verify_tls is None else bool(verify_tls)
    eff_hitl_enabled = settings.hitl_enabled if hitl_enabled is None else bool(hitl_enabled)
    eff_hitl_timeout = hitl_timeout_seconds or settings.hitl_timeout_seconds
    eff_safety: Dict[str, Any] = dict(safety_kwargs or {"require_explicit_scope": False})

    started = time.time()
    test_id = spec.test_id
    run_tag = f"{int(started)}_{uuid.uuid4().hex[:6]}"
    safe_tid = safe_path_segment(test_id)
    folder_rel = f"pw/{safe_path_segment(browser_type)}_{safe_tid}_{run_tag}"

    network_logs: List[Dict[str, Any]] = []
    recent_auth_events: List[Dict[str, Any]] = []
    failed_requests: List[Dict[str, Any]] = []
    console_errors: List[str] = []
    screenshots: List[str] = []
    steps_results: List[Dict[str, Any]] = []
    #: The step record that failed, when one did. Carried so the result's
    #: `failure` object can say where it happened, and so an unsupported
    #: action can be told from an unsupported assertion.
    failed_step: Optional[Dict[str, Any]] = None
    dialog_logs: List[str] = []
    artifacts: List[StoredArtifact] = []
    hitl_events: List[Dict[str, Any]] = []
    trace_url = ""
    browser_timing: Dict[str, Any] = {}
    final_page_url = spec.target_url or ""
    suppress_sensitive_logging = [False]

    # Pre-check initial navigation targets for SSRF before creating browser context
    nav_urls: List[str] = []
    if spec.target_url:
        nav_urls.append(spec.target_url)
    for st in spec.steps:
        if st.action == UIActionType.NAVIGATE.value and st.value:
            nav_urls.append(str(st.value))
    try:
        for nav_u in nav_urls:
            norm_u = normalize_url(nav_u)
            if norm_u.startswith(("http://", "https://")):
                assert_url_safe_to_connect(norm_u, **eff_safety)
    except SSRFBlockedError as ssrf_exc:
        fb = BrainFeedback(
            test_id=test_id,
            status="blocked",
            failure_classification=FailureClassification.SAFETY_BLOCKED,
            repairable=True,
            reason=str(ssrf_exc),
            suggested_fix="Provide an authorized non-private, non-metadata HTTP/HTTPS target URL.",
        )
        return {
            "test_id": test_id,
            "name": spec.title,
            "browser": browser_type,
            "page_url": final_page_url,
            "status": "blocked",
            "blocked_reason": "safety_blocked",
            "validation_status": "rejected",
            "runner_contract_version": RUNNER_CONTRACT_VERSION,
            "failure_classification": FailureClassification.SAFETY_BLOCKED.value,
            "failure": build_failure(
                FailureClassification.SAFETY_BLOCKED,
                status="blocked",
                detail=str(ssrf_exc),
            ),
            "duration_ms": 0.0,
            "evidence_dir": "",
            "error": str(ssrf_exc),
            "steps": [],
            "screenshots": [],
            "console_errors": [],
            "failed_requests": [],
            "browser_timing": {},
            "trace_url": "",
            "network_logs_url": "",
            "console_errors_url": "",
            "video_url": "",
            "artifacts": [],
            "feedback": fb.model_dump(mode="json"),
        }

    context_kwargs: Dict[str, Any] = {
        "ignore_https_errors": not tls_verify,
    }
    if headless:
        context_kwargs["viewport"] = {"width": 1440, "height": 900}
        context_kwargs["device_scale_factor"] = 1
    else:
        context_kwargs["no_viewport"] = True
    if spec.auth.mode == "storage_state":
        resolved_state, err_auth = resolve_storage_state(spec.auth)
        if err_auth:
            fb = BrainFeedback(
                test_id=test_id,
                status="failed",
                failure_classification=FailureClassification.AUTH_FAILURE,
                repairable=False,
                reason=err_auth,
                suggested_fix="Send the Playwright storage state content in auth.storage_state.",
            )
            return {
                "test_id": test_id,
                "name": spec.title,
                "browser": browser_type,
                "page_url": final_page_url,
                "status": "failed",
                "runner_contract_version": RUNNER_CONTRACT_VERSION,
                "failure_classification": FailureClassification.AUTH_FAILURE.value,
                "failure": build_failure(
                    FailureClassification.AUTH_FAILURE,
                    status="failed",
                    detail=err_auth,
                ),
                "duration_ms": 0.0,
                "evidence_dir": "",
                "error": err_auth,
                "steps": [],
                "screenshots": [],
                "console_errors": [],
                "failed_requests": [],
                "browser_timing": {},
                "trace_url": "",
                "network_logs_url": "",
                "console_errors_url": "",
                "video_url": "",
                "artifacts": [],
                "feedback": fb.model_dump(mode="json"),
            }
        context_kwargs["storage_state"] = resolved_state
    else:
        ephemeral_state = get_hitl_manager().get_ephemeral_browser_state(run_id, browser_type)
        if ephemeral_state is not None:
            context_kwargs["storage_state"] = ephemeral_state
    if spec.auth.mode == "headers" and spec.auth.headers:
        context_kwargs["extra_http_headers"] = spec.auth.headers

    context: Optional[BrowserContext] = None
    page: Optional[Page] = None
    listener_page: Optional[Page] = None
    reusing_context = shared_context is not None
    failure_screenshot_taken = False
    failure_class = FailureClassification.NONE
    error_msg = ""
    blocked_reason = ""
    status = "passed"
    network_logs_url = ""
    console_errors_url = ""
    pending_hitl_resumes: List[Tuple[HitlSession, Dict[str, Any]]] = []

    last_live_frame_at = [0.0]

    def _emit_live_frame(active_page: Page, step_label: str) -> None:
        if suppress_sensitive_logging[0] or active_page.is_closed():
            return
        now_ts = time.time()
        # In headed mode, throttle JPEG streaming (~1.0s) so the live viewer works without stalling the desktop window.
        if not headless and (now_ts - last_live_frame_at[0]) < 1.0:
            return
        try:
            if inspect_auth_challenge(active_page, recent_http_statuses=recent_auth_events).is_challenge:
                return
            frame_bytes = active_page.screenshot(type="jpeg", quality=70)
            last_live_frame_at[0] = now_ts
            get_hitl_manager().publish_live_run_frame(
                run_id,
                frame_bytes,
                test_id=test_id,
                step=step_label,
                page_url=active_page.url or final_page_url,
                browser=browser_type,
                content_type="image/jpeg",
            )
        except Exception:
            pass

    with tempfile.TemporaryDirectory(prefix="perigee_pw_") as tmp_dir:
        try:
            if shared_context is not None:
                context = shared_context
                if spec.auth.mode == "cookies" and spec.auth.cookies:
                    context.add_cookies(spec.auth.cookies)  # type: ignore[arg-type]
                if spec.auth.mode == "headers" and spec.auth.headers:
                    try:
                        context.set_extra_http_headers(spec.auth.headers)
                    except Exception:
                        pass
            else:
                context = browser.new_context(**context_kwargs)
                if spec.auth.mode == "cookies" and spec.auth.cookies:
                    context.add_cookies(spec.auth.cookies)  # type: ignore[arg-type]

                def _route_ssrf_guard(route: Any) -> None:
                    req_url = route.request.url
                    if req_url.startswith(("http://", "https://")):
                        try:
                            assert_url_safe_to_connect(
                                req_url,
                                allowed_hosts=[
                                    *(eff_safety.get("allowed_hosts") or []),
                                    urlparse(req_url).hostname or "",
                                ],
                                authorized=True,
                                allow_external=True,
                                require_explicit_scope=False,
                            )
                        except SSRFBlockedError:
                            route.abort("blockedbyclient")
                            return
                    route.continue_()

                context.route("**/*", _route_ssrf_guard)

            if spec.evidence_requirements.trace_on_failure:
                try:
                    context.tracing.start(screenshots=True, snapshots=True, sources=False)
                except Exception:
                    pass

            if shared_page is not None and not shared_page.is_closed():
                page = shared_page
            else:
                page = context.new_page()
            listener_page = page

            def log_request(request: Request) -> None:
                try:
                    if suppress_sensitive_logging[0]:
                        return
                    post_data = request.post_data
                    if post_data and len(post_data) > 2000:
                        post_data = post_data[:2000] + "... (truncated)"
                    if _AUTH_PATH_RE.search(urlparse(request.url).path or "/"):
                        post_data = "[REDACTED_AUTH_FLOW]"
                    clean_url = request.url.split("?")[0][:500] if _AUTH_PATH_RE.search(urlparse(request.url).path or "/") else redact_sensitive_text(request.url[:500])
                    network_logs.append({
                        "type": "request",
                        "method": request.method,
                        "url": clean_url,
                        "headers": redact_sensitive_dict(dict(list(request.headers.items())[:12])),
                        "post_data": redact_sensitive_text(post_data) if post_data else None,
                    })
                except Exception:
                    pass

            def log_response(response: Response) -> None:
                try:
                    if response.request.method in ("POST", "PUT", "GET") and (
                        response.status in (401, 403, 422)
                        or _AUTH_PATH_RE.search(urlparse(response.url).path or "/")
                        or response.request.method == "POST"
                    ):
                        is_main_frame = False
                        try:
                            is_main_frame = response.frame == page.main_frame and bool(response.request.is_navigation_request())
                        except Exception:
                            is_main_frame = False
                        page_host = (urlparse(page.url or "").hostname or "").lower()
                        resp_host = (urlparse(response.url or "").hostname or "").lower()
                        recent_auth_events.append({
                            "method": response.request.method,
                            "status": response.status,
                            "resource_type": response.request.resource_type,
                            "is_main_frame": is_main_frame,
                            "is_same_origin": bool(page_host and resp_host and page_host == resp_host),
                            "url": response.url.split("?")[0][:200],
                        })
                        if len(recent_auth_events) > 25:
                            del recent_auth_events[:-25]
                    if suppress_sensitive_logging[0]:
                        return
                    is_auth_url = bool(_AUTH_PATH_RE.search(urlparse(response.url).path or "/"))
                    clean_url = response.url.split("?")[0][:500] if is_auth_url else redact_sensitive_text(response.url[:500])
                    entry = {
                        "type": "response",
                        "status": response.status,
                        "url": clean_url,
                        "headers": {} if is_auth_url else redact_sensitive_dict(dict(list(response.headers.items())[:12])),
                    }
                    network_logs.append(entry)
                    if response.status >= 400:
                        failed_requests.append({"status": response.status, "url": clean_url})
                except Exception:
                    pass

            def log_pageerror(err: Any) -> None:
                console_errors.append(f"pageerror: {redact_sensitive_text(err)}")

            def log_console(msg: Any) -> None:
                if msg.type == "error":
                    console_errors.append(f"console.{msg.type}: {redact_sensitive_text(msg.text)}")

            def handle_dialog(d: Any) -> None:
                dialog_logs.append(f"{d.type}: {d.message}")
                d.dismiss()

            page.on("request", log_request)
            page.on("response", log_response)
            page.on("pageerror", log_pageerror)
            page.on("console", log_console)
            page.on("dialog", handle_dialog)

            _apply_auth_before_steps(page, spec.auth, safety_kwargs=eff_safety)

            # If automated login_flow landed on an unexpected OTP/MFA screen, pause for HITL immediately
            if eff_hitl_enabled and spec.auth.mode == "login_flow" and not _remaining_steps_handle_auth(spec.steps):
                post_login_chal = inspect_auth_challenge(page, recent_http_statuses=recent_auth_events)
                if post_login_chal.is_challenge:
                    suppress_sensitive_logging[0] = True
                    if spec.evidence_requirements.trace_on_failure:
                        try:
                            context.tracing.stop()
                        except Exception:
                            pass
                    try:
                        hitl_sess, hitl_res = _pause_for_human_verification(
                            page,
                            run_id=run_id,
                            test_id=test_id,
                            browser_type=browser_type,
                            intended_url=spec.target_url or page.url or "",
                            recent_auth_events=recent_auth_events,
                            hitl_timeout_seconds=eff_hitl_timeout,
                            persist_db=persist_db,
                            fail_fast=hitl_fail_fast,
                            headless=headless,
                        )
                        hitl_events.append(hitl_res)
                        pending_hitl_resumes.append((hitl_sess, hitl_res))
                    finally:
                        suppress_sensitive_logging[0] = False
                        if spec.evidence_requirements.trace_on_failure and not page.is_closed():
                            try:
                                context.tracing.start(screenshots=True, snapshots=True, sources=False)
                            except Exception:
                                pass

            active_redirect_note = ""
            all_step_shots = os.getenv("PLAYWRIGHT_STEP_SCREENSHOTS", "false").strip().lower() in ("1", "true", "yes")
            num_steps = len(spec.steps)
            # Determine initial settled index: if leading steps are navigate + wait_for,
            # take 01_initial after wait_for finishes so page elements are actually visible.
            initial_shot_idx = 0
            if num_steps >= 2 and spec.steps[0].action == UIActionType.NAVIGATE.value and spec.steps[1].action == UIActionType.WAIT_FOR.value:
                initial_shot_idx = 1
            interactive_indices = [
                i
                for i, st in enumerate(spec.steps)
                if i > initial_shot_idx
                and st.action not in (UIActionType.WAIT_FOR.value, UIActionType.ASSERT.value)
            ]
            if interactive_indices:
                mid_step_idx = interactive_indices[len(interactive_indices) // 2]
            elif num_steps >= 2 and initial_shot_idx == 0:
                mid_step_idx = 1 if num_steps == 2 else (num_steps // 2)
            else:
                mid_step_idx = -1

            def _capture_safe_screenshot(active_page: Optional[Page], shot_name: str, kind: str = "screenshot") -> bool:
                if not take_screenshots or suppress_sensitive_logging[0] or active_page is None or active_page.is_closed():
                    return False
                try:
                    if kind == "screenshot":
                        _wait_for_visual_ready(active_page, timeout_ms=2200)
                    chal_state = inspect_auth_challenge(active_page, recent_http_statuses=recent_auth_events)
                    expected_public_auth = _is_expected_auth_screen(
                        spec,
                        None,
                        spec.target_url or "",
                        active_page.url or "",
                        chal_state.challenge_kind,
                        recent_auth_events=recent_auth_events,
                    )
                    if chal_state.has_otp_input:
                        return False
                    if chal_state.has_password_input and (not expected_public_auth or _dom_has_nonempty_secret_input(active_page)):
                        return False
                    if kind == "screenshot" and chal_state.is_challenge and not expected_public_auth:
                        return False
                    img_bytes = active_page.screenshot()
                    art = store.save_bytes(
                        run_id,
                        f"{folder_rel}/{shot_name}",
                        img_bytes,
                        kind=kind,
                        test_id=test_id,
                        content_type="image/png",
                    )
                    artifacts.append(art)
                    screenshots.append(art.public_url)
                    return True
                except Exception:
                    return False

            for step_idx, step in enumerate(spec.steps):
                step_intended_url = ""
                if step.action == UIActionType.NAVIGATE.value:
                    step_intended_url = normalize_url(str(step.value or spec.target_url or ""))

                if all_step_shots and step_idx > 0:
                    _capture_safe_screenshot(page, f"step_{step.step_number}_before.png", kind="screenshot")

                try:
                    step_meta, page = _execute_step(page, step, spec)
                    if step.action == UIActionType.NAVIGATE.value:
                        if step_meta.get("redirected"):
                            active_redirect_note = (
                                f" [Redirected: requested '{step_meta.get('requested_url')}' -> "
                                f"landed on '{step_meta.get('actual_url')}']"
                            )
                        else:
                            active_redirect_note = ""
                    steps_results.append(step_meta)
                    final_page_url = page.url or final_page_url
                    _emit_live_frame(page, f"Step {step.step_number}: {step.action}")
                    if pending_hitl_resumes and not inspect_auth_challenge(page, recent_http_statuses=recent_auth_events).is_challenge:
                        _confirm_hitl_resumed(pending_hitl_resumes, page=page, persist_db=persist_db)
                except Exception as step_err:
                    failure_class = _classify_exception(step_err)
                    blocked_reason = getattr(step_err, "blocked_reason", "") or blocked_reason
                    if (
                        failure_class == FailureClassification.LOCATOR_FAILURE
                        and not page.is_closed()
                        and (
                            _CHALLENGE_URL_QUERY_RE.search(page.url or "")
                            or inspect_auth_challenge(page, recent_http_statuses=recent_auth_events).challenge_kind == "captcha"
                            or _detect_site_block(page) is not None
                        )
                    ):
                        site_blk = _detect_site_block(page)
                        failure_class = FailureClassification.SITE_BLOCKED
                        blocked_reason = "site_blocked" if site_blk else "bot_protection_blocked"
                        step_err = ClassifiedExecutionError(
                            site_blk
                            or (
                                f"Blocked by anti-bot challenge (CAPTCHA/interstitial) on '{page.url}'; "
                                f"step {step.step_number} ({step.action}) was not evaluated against the application."
                            ),
                            FailureClassification.SITE_BLOCKED,
                            blocked_reason=blocked_reason,
                        )
                    raw_step_err = str(step_err)
                    if active_redirect_note and "[Redirected:" not in raw_step_err:
                        raw_step_err = f"{raw_step_err}{active_redirect_note}"
                    is_step_blocked = failure_class in (
                        FailureClassification.SITE_BLOCKED,
                        FailureClassification.SAFETY_BLOCKED,
                    ) or blocked_reason in ("site_blocked", "bot_protection_blocked", "safety_blocked")
                    error_msg = redact_sensitive_text(f"Step {step.step_number} {'blocked' if is_step_blocked else 'failed'} ({step.action}): {raw_step_err}")
                    failed_step_record: Dict[str, Any] = {
                        "step": step.step_number,
                        "action": step.action,
                        "status": "blocked" if is_step_blocked else "failed",
                        "error": redact_sensitive_text(raw_step_err),
                    }
                    # Whose problem this is, named on the step itself: a run can
                    # fail at one step out of ten and a reader needs to know
                    # which kind of thing went wrong where, not only that the
                    # case failed. Derived from the classification the runner
                    # just raised, never from the message text.
                    _step_kind = failure_kind_for(failure_class, failed_step=failed_step_record)
                    if _step_kind is not None:
                        failed_step_record["kind"] = _step_kind.value
                    _step_code = failure_code_for(failure_class, failed_step=failed_step_record)
                    if _step_code:
                        failed_step_record["code"] = _step_code
                    _step_selector = declared_selector(step.locator)
                    if _step_selector:
                        failed_step_record["selector"] = _step_selector
                    _step_candidates = getattr(step_err, "candidates", None)
                    if isinstance(_step_candidates, int):
                        failed_step_record["candidates"] = _step_candidates
                    failed_step = failed_step_record
                    steps_results.append(failed_step_record)
                    shot_label = f"step_{step.step_number}_{'blocked' if is_step_blocked else 'error'}.png"
                    if _capture_safe_screenshot(page, shot_label, kind="screenshot_error"):
                        failure_screenshot_taken = True
                    raise

                # Detect unexpected authentication / OTP / MFA challenge triggered by navigation or click
                if eff_hitl_enabled and not _remaining_steps_handle_auth(spec.steps[step_idx + 1:]):
                    chal = inspect_auth_challenge(page, recent_http_statuses=recent_auth_events)
                    if chal.is_challenge and not _is_expected_auth_screen(
                        spec,
                        step,
                        step_intended_url,
                        page.url or "",
                        chal.challenge_kind,
                        recent_auth_events=recent_auth_events,
                    ):
                        # Wait briefly for fast client-side SPA redirects to settle before pausing for human input.
                        try:
                            page.wait_for_timeout(200)
                        except Exception:
                            pass
                        chal = inspect_auth_challenge(page, recent_http_statuses=recent_auth_events)
                    if chal.is_challenge and not _is_expected_auth_screen(
                        spec,
                        step,
                        step_intended_url,
                        page.url or "",
                        chal.challenge_kind,
                        recent_auth_events=recent_auth_events,
                    ):
                        suppress_sensitive_logging[0] = True
                        if spec.evidence_requirements.trace_on_failure:
                            try:
                                context.tracing.stop()
                            except Exception:
                                pass
                        try:
                            hitl_sess, hitl_res = _pause_for_human_verification(
                                page,
                                run_id=run_id,
                                test_id=test_id,
                                browser_type=browser_type,
                                intended_url=step_intended_url or spec.target_url or page.url or "",
                                recent_auth_events=recent_auth_events,
                                hitl_timeout_seconds=eff_hitl_timeout,
                                persist_db=persist_db,
                                fail_fast=hitl_fail_fast,
                                headless=headless,
                            )
                            hitl_events.append(hitl_res)
                            pending_hitl_resumes.append((hitl_sess, hitl_res))
                        except Exception as hitl_err:
                            # Record failed/cancelled/timed-out HITL session cleanly on result
                            for s_obj in get_hitl_manager().list_sessions(run_id=run_id):
                                if s_obj.test_id == test_id and s_obj.browser_type == browser_type:
                                    hitl_events.append(s_obj.to_public_dict())
                                    break
                            raise hitl_err
                        finally:
                            suppress_sensitive_logging[0] = False
                            if spec.evidence_requirements.trace_on_failure and not page.is_closed():
                                try:
                                    context.tracing.start(screenshots=True, snapshots=True, sources=False)
                                except Exception:
                                    pass

                        # Resume cleanly onto the intended page if verification landed on a different post-auth landing URL
                        if step_intended_url and not _AUTH_PATH_RE.search(urlparse(step_intended_url).path or "/"):
                            curr_path = urlparse(page.url or "").path or "/"
                            want_path = urlparse(step_intended_url).path or "/"
                            if curr_path != want_path:
                                page.goto(step_intended_url, wait_until="domcontentloaded", timeout=_resolve_nav_timeout_ms(20000))
                                _wait_for_spa_hydration(page, timeout_ms=4000)
                                active_redirect_note = ""
                        final_page_url = page.url or final_page_url

                # Adaptive 3-screenshot baseline following step instructions:
                # 1) 01_initial.png once initial navigation + any leading wait_for settles visually
                # 2) 02_step_N_after.png after key state-changing interaction step
                # 3) 03_final.png after all steps and assertions verify cleanly
                if all_step_shots:
                    _capture_safe_screenshot(page, f"step_{step.step_number}_after.png", kind="screenshot")
                elif step_idx == initial_shot_idx:
                    _capture_safe_screenshot(page, "01_initial.png", kind="screenshot")
                elif step_idx == mid_step_idx:
                    _capture_safe_screenshot(page, f"02_step_{step.step_number}_after.png", kind="screenshot")

            for idx, ast in enumerate(spec.assertions):
                try:
                    ast_res = _execute_assertion(page, idx, ast, dialog_logs, timeout_ms=min(spec.timeout_ms, 8000))
                    steps_results.append(ast_res)
                    if pending_hitl_resumes and not inspect_auth_challenge(page, recent_http_statuses=recent_auth_events).is_challenge:
                        _confirm_hitl_resumed(pending_hitl_resumes, page=page, persist_db=persist_db)
                except Exception as ast_err:
                    failure_class = _classify_exception(ast_err)
                    if not page.is_closed():
                        site_blk_ast = _detect_site_block(page)
                        if site_blk_ast or inspect_auth_challenge(page, recent_http_statuses=recent_auth_events).challenge_kind == "captcha":
                            failure_class = FailureClassification.SITE_BLOCKED
                            blocked_reason = "site_blocked" if site_blk_ast else "bot_protection_blocked"
                            ast_err = ClassifiedExecutionError(
                                site_blk_ast or f"Blocked by anti-bot challenge (CAPTCHA/interstitial) on '{page.url}'.",
                                FailureClassification.SITE_BLOCKED,
                                blocked_reason=blocked_reason,
                            )
                    raw_ast_err = str(ast_err)
                    if active_redirect_note and "[Redirected:" not in raw_ast_err:
                        raw_ast_err = f"{raw_ast_err}{active_redirect_note}"
                    is_ast_blocked = failure_class in (
                        FailureClassification.SITE_BLOCKED,
                        FailureClassification.SAFETY_BLOCKED,
                    ) or blocked_reason in ("site_blocked", "bot_protection_blocked", "safety_blocked")
                    error_msg = redact_sensitive_text(raw_ast_err)
                    failed_assertion_record: Dict[str, Any] = {
                        "step": assertion_step_label(idx),
                        "action": ast.type,
                        "status": "blocked" if is_ast_blocked else "failed",
                        "error": error_msg,
                    }
                    _ast_kind = failure_kind_for(failure_class, failed_step=failed_assertion_record)
                    if _ast_kind is not None:
                        failed_assertion_record["kind"] = _ast_kind.value
                    _ast_code = failure_code_for(failure_class, failed_step=failed_assertion_record)
                    if _ast_code:
                        failed_assertion_record["code"] = _ast_code
                    _ast_selector = declared_selector(ast.target)
                    if _ast_selector:
                        failed_assertion_record["selector"] = _ast_selector
                    failed_step = failed_assertion_record
                    steps_results.append(failed_assertion_record)
                    raise

            if not all_step_shots:
                _capture_safe_screenshot(page, "03_final.png", kind="screenshot")

            # Collect Navigation Timing metrics when test reached an HTML page
            try:
                browser_timing = page.evaluate("""() => {
                    const nav = performance.getEntriesByType('navigation')[0];
                    if (!nav) return {};
                    return {
                        ttfb_ms: Math.round((nav.responseStart - nav.requestStart) * 100) / 100,
                        dom_content_loaded_ms: Math.round(nav.domContentLoadedEventEnd * 100) / 100,
                        load_event_ms: Math.round(nav.loadEventEnd * 100) / 100,
                    };
                }""") or {}
            except Exception:
                browser_timing = {}

            if pending_hitl_resumes and not page.is_closed():
                post_check = inspect_auth_challenge(page, recent_http_statuses=recent_auth_events)
                if not post_check.is_challenge and post_check.dom_ready:
                    _confirm_hitl_resumed(pending_hitl_resumes, page=page, persist_db=persist_db)
            _emit_live_frame(page, "Assertions verified")

        except Exception as exc:
            if failure_class == FailureClassification.NONE:
                failure_class = _classify_exception(exc)
            blocked_reason = getattr(exc, "blocked_reason", "") or blocked_reason
            is_blocked_outcome = failure_class in (
                FailureClassification.SITE_BLOCKED,
                FailureClassification.SAFETY_BLOCKED,
            ) or blocked_reason in ("site_blocked", "bot_protection_blocked", "safety_blocked")
            status = "blocked" if is_blocked_outcome else "failed"
            if not error_msg:
                error_msg = redact_sensitive_text(str(exc))
            if (
                take_screenshots
                and not failure_screenshot_taken
                and page is not None
                and not page.is_closed()
            ):
                try:
                    curr_check = inspect_auth_challenge(page, recent_http_statuses=recent_auth_events)
                    allow_public_auth_shot = _is_expected_auth_screen(
                        spec,
                        None,
                        spec.target_url or "",
                        page.url or "",
                        curr_check.challenge_kind,
                        recent_auth_events=recent_auth_events,
                    ) and not _dom_has_nonempty_secret_input(page)
                    if not curr_check.has_otp_input and (not curr_check.has_password_input or allow_public_auth_shot):
                        img_bytes = page.screenshot()
                        err_shot_file = "blocked.png" if status == "blocked" else "failure.png"
                        art = store.save_bytes(
                            run_id,
                            f"{folder_rel}/{err_shot_file}",
                            img_bytes,
                            kind="screenshot_error",
                            test_id=test_id,
                            content_type="image/png",
                        )
                        artifacts.append(art)
                        screenshots.append(art.public_url)
                        failure_screenshot_taken = True
                except Exception:
                    pass
            if pending_hitl_resumes:
                _mark_hitl_resume_failed(pending_hitl_resumes, reason=error_msg, persist_db=persist_db)
        finally:
            if listener_page is not None and not listener_page.is_closed():
                for evt_name, evt_fn in (
                    ("request", log_request),
                    ("response", log_response),
                    ("pageerror", log_pageerror),
                    ("console", log_console),
                    ("dialog", handle_dialog),
                ):
                    try:
                        listener_page.remove_listener(evt_name, evt_fn)
                    except Exception:
                        pass
            if context is not None:
                if spec.evidence_requirements.trace_on_failure:
                    tmp_trace = os.path.join(tmp_dir, "trace.zip")
                    try:
                        if status in ("failed", "blocked"):
                            context.tracing.stop(path=tmp_trace)
                            if os.path.exists(tmp_trace):
                                art = store.save_file(
                                    run_id,
                                    f"{folder_rel}/trace.zip",
                                    tmp_trace,
                                    kind="trace",
                                    test_id=test_id,
                                    content_type="application/zip",
                                )
                                artifacts.append(art)
                                trace_url = art.public_url
                        else:
                            context.tracing.stop()
                    except Exception:
                        pass
                if not reusing_context:
                    try:
                        context.close()
                    except Exception:
                        pass

            net_art = store.save_json(
                run_id,
                f"{folder_rel}/network_logs.json",
                network_logs,
                kind="network_logs",
                test_id=test_id,
            )
            artifacts.append(net_art)
            network_logs_url = net_art.public_url

            if console_errors:
                con_art = store.save_json(
                    run_id,
                    f"{folder_rel}/console_errors.json",
                    console_errors,
                    kind="console_errors",
                    test_id=test_id,
                )
                artifacts.append(con_art)
                console_errors_url = con_art.public_url

    persistent_dir = store.resolve_path(f"runs/{safe_path_segment(run_id)}/{folder_rel}")
    duration_ms = round((time.time() - started) * 1000, 2)
    feedback = BrainFeedback(
        test_id=test_id,
        status="passed" if status == "passed" else ("blocked" if status == "blocked" else "failed"),
        failure_classification=failure_class,
        repairable=failure_class in (
            FailureClassification.LOCATOR_FAILURE,
            FailureClassification.TEST_CASE_ERROR,
            FailureClassification.TEST_DATA_FAILURE,
        ),
        reason=error_msg,
        suggested_fix=(
            "Update locator hints or screen route precondition."
            if failure_class == FailureClassification.LOCATOR_FAILURE
            else ("Verify application behavior or expected assertion." if failure_class == FailureClassification.ASSERTION_FAILURE else error_msg)
        ),
    )

    result: Dict[str, Any] = {
        "test_id": test_id,
        "name": spec.title,
        "browser": browser_type,
        "page_url": final_page_url,
        "status": status,
        "runner_contract_version": RUNNER_CONTRACT_VERSION,
        "failure_classification": failure_class.value,
        "duration_ms": duration_ms,
        "evidence_dir": persistent_dir,
        "error": error_msg,
        "steps": steps_results,
        "screenshots": screenshots,
        "console_errors": console_errors,
        "failed_requests": failed_requests,
        "browser_timing": browser_timing,
        "trace_url": trace_url,
        "network_logs_url": network_logs_url,
        "console_errors_url": console_errors_url,
        "video_url": "",
        "hitl_events": hitl_events,
        "artifacts": [a.__dict__ for a in artifacts],
        "feedback": feedback.model_dump(mode="json"),
    }
    _failure = build_failure(
        failure_class,
        status=status,
        failed_step=failed_step,
        selector=(failed_step or {}).get("selector"),
        candidates=(failed_step or {}).get("candidates"),
        detail=error_msg or None,
    )
    if _failure is not None:
        result["failure"] = _failure
    if blocked_reason:
        result["blocked_reason"] = blocked_reason
    elif HITL_UNAVAILABLE_MESSAGE in error_msg:
        # Not a defect in the application: the run needs a human or credentials.
        result["blocked_reason"] = "auth_required"
    return result


def _rejected_result(
    spec: FunctionalUITestSpec,
    validation: Any,
    browser_type: str = "chromium",
    *,
    skip_non_executable: bool = False,
) -> Dict[str, Any]:
    out_status = "skipped" if (skip_non_executable or spec.manual_only) else "failed"
    fb_dict = validation.feedback.model_dump(mode="json")
    if out_status == "skipped":
        fb_dict["status"] = "skipped"
    return {
        "test_id": spec.test_id,
        "name": spec.title,
        "browser": browser_type,
        "page_url": spec.target_url or "",
        "status": out_status,
        "validation_status": "skipped" if out_status == "skipped" else "rejected",
        "runner_contract_version": RUNNER_CONTRACT_VERSION,
        "failure_classification": validation.feedback.failure_classification.value,
        "failure": build_failure(
            validation.feedback.failure_classification,
            status=out_status,
            detail=validation.feedback.reason,
        ),
        "duration_ms": 0.0,
        "evidence_dir": "",
        "error": validation.feedback.reason,
        "steps": [],
        "screenshots": [],
        "console_errors": [],
        "failed_requests": [],
        "browser_timing": {},
        "trace_url": "",
        "network_logs_url": "",
        "console_errors_url": "",
        "video_url": "",
        "hitl_events": [],
        "artifacts": [],
        "feedback": fb_dict,
    }


def _infra_error_result(spec: FunctionalUITestSpec, exc: Exception, browser_type: str = "chromium") -> Dict[str, Any]:
    reason = redact_sensitive_text(f"Playwright ({browser_type}) infrastructure error: {exc}")
    fb = BrainFeedback(
        test_id=spec.test_id,
        status="error",
        failure_classification=FailureClassification.INFRASTRUCTURE_ERROR,
        repairable=False,
        reason=reason,
        suggested_fix=f"Ensure Playwright {browser_type} browser binary is installed (`playwright install {browser_type}`).",
    )
    return {
        "test_id": spec.test_id,
        "name": spec.title,
        "browser": browser_type,
        "page_url": spec.target_url or "",
        "status": "failed",
        "runner_contract_version": RUNNER_CONTRACT_VERSION,
        "failure_classification": FailureClassification.INFRASTRUCTURE_ERROR.value,
        "failure": build_failure(
            FailureClassification.INFRASTRUCTURE_ERROR,
            status="failed",
            detail=reason,
        ),
        "duration_ms": 0.0,
        "evidence_dir": "",
        "error": reason,
        "steps": [],
        "screenshots": [],
        "console_errors": [],
        "failed_requests": [],
        "browser_timing": {},
        "trace_url": "",
        "network_logs_url": "",
        "console_errors_url": "",
        "video_url": "",
        "hitl_events": [],
        "artifacts": [],
        "feedback": fb.model_dump(mode="json"),
    }


SUPPORTED_BROWSERS = ("chromium", "firefox", "webkit")


def resolve_browser_selection(
    browsers: Optional[Any] = None,
    browser: Optional[str] = None,
) -> List[str]:
    """Normalize user browser selection into deduplicated list of supported engines."""
    raw_items: List[str] = []
    source = browsers if browsers is not None else ([browser] if browser else ["chromium"])
    if isinstance(source, str):
        raw_items = [part.strip().lower() for part in source.split(",") if part.strip()]
    elif isinstance(source, (list, tuple, set)):
        for item in source:
            raw_items.extend(part.strip().lower() for part in str(item or "").split(",") if part.strip())

    out: List[str] = []
    for item in raw_items:
        if item == "all":
            for eng in SUPPORTED_BROWSERS:
                if eng not in out:
                    out.append(eng)
        elif item in SUPPORTED_BROWSERS:
            if item not in out:
                out.append(item)
        else:
            raise ValueError(f"Unsupported Playwright browser {item!r}. Choose from: {', '.join(SUPPORTED_BROWSERS)} or 'all'.")
    return out or ["chromium"]


def _launch_browser(p: Any, browser_type: str, *, headless: bool = True, retries: int = 2) -> Browser:
    bt = (browser_type or "chromium").strip().lower()
    if bt not in ("firefox", "webkit", "chromium"):
        raise ValueError(f"Unsupported Playwright browser {browser_type!r}. Supported: chromium, firefox, webkit.")
    last_exc: Optional[Exception] = None
    for attempt in range(retries + 1):
        try:
            if bt == "firefox":
                return p.firefox.launch(headless=headless)
            if bt == "webkit":
                return p.webkit.launch(headless=headless)
            if not headless:
                return p.chromium.launch(headless=False, args=["--start-maximized"])
            return p.chromium.launch(headless=True)
        except Exception as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(1.0 * (attempt + 1))
                continue
            raise
    assert last_exc is not None
    raise last_exc


def _coerce_auth_override(auth_override: Optional[Any]) -> Optional[AuthConfig]:
    """Normalize an optional AuthConfig or dict into AuthConfig without crashing."""
    if auth_override is None:
        return None
    if isinstance(auth_override, AuthConfig):
        return auth_override
    if isinstance(auth_override, dict):
        return AuthConfig.model_validate(auth_override)
    raise TypeError(f"auth_override must be AuthConfig, dict, or None; got {type(auth_override).__name__}")


def _spec_origin(spec: FunctionalUITestSpec) -> str:
    """Return lowercase scheme://netloc for the spec's starting URL, or ''."""
    candidate = spec.target_url or ""
    if not candidate:
        for st in spec.steps:
            if st.action == UIActionType.NAVIGATE.value and st.value:
                candidate = str(st.value)
                break
    if not candidate:
        return ""
    parsed = urlparse(normalize_url(candidate))
    if not parsed.scheme or not parsed.netloc:
        return ""
    return f"{parsed.scheme.lower()}://{parsed.netloc.lower()}"


def _bot_blocked_result(
    spec: FunctionalUITestSpec,
    origin: str,
    prior_reason: str,
    browser_type: str = "chromium",
) -> Dict[str, Any]:
    msg = (
        f"Blocked by anti-bot challenge / WAF on '{origin}': "
        f"skipped without waiting after earlier block ({prior_reason})."
    )
    fb = BrainFeedback(
        test_id=spec.test_id,
        status="blocked",
        failure_classification=FailureClassification.SITE_BLOCKED,
        repairable=False,
        reason=msg,
        suggested_fix="Run against an environment without anti-bot protection or complete the verification challenge when prompted.",
    )
    return {
        "test_id": spec.test_id,
        "name": spec.title,
        "browser": browser_type,
        "page_url": spec.target_url or origin,
        "status": "blocked",
        "runner_contract_version": RUNNER_CONTRACT_VERSION,
        "failure_classification": FailureClassification.SITE_BLOCKED.value,
        "blocked_reason": "bot_protection_blocked",
        "failure": build_failure(
            FailureClassification.SITE_BLOCKED,
            status="blocked",
            detail=msg,
        ),
        "duration_ms": 0.0,
        "evidence_dir": "",
        "error": msg,
        "steps": [],
        "screenshots": [],
        "console_errors": [],
        "failed_requests": [],
        "browser_timing": {},
        "trace_url": "",
        "network_logs_url": "",
        "console_errors_url": "",
        "video_url": "",
        "hitl_events": [],
        "artifacts": [],
        "feedback": fb.model_dump(mode="json"),
    }


def execute_playwright_test(
    test_case: Any,
    browser_type: str = "chromium",
    base_url: str = "",
    auth_override: Optional[Any] = None,
    take_screenshots: bool = True,
    run_id: Optional[str] = None,
    evidence_store: Optional[EvidenceStore] = None,
    verify_tls: Optional[bool] = None,
    safety_kwargs: Optional[Dict[str, Any]] = None,
    hitl_enabled: Optional[bool] = None,
    hitl_timeout_seconds: Optional[int] = None,
    persist_db: bool = False,
    hitl_fail_fast: bool = False,
    headless: bool = True,
    shared_context: Optional[BrowserContext] = None,
    shared_page: Optional[Page] = None,
) -> Dict[str, Any]:
    """Validate and execute a single functional UI test case using Playwright.

    `hitl_fail_fast`: set by callers with no HITL channel (no persisted run, no
    capability token); an auth challenge then fails the test immediately.
    """
    spec = _coerce_spec(test_case, base_url=base_url)
    eff_auth = _coerce_auth_override(auth_override)
    if eff_auth is not None and spec.auth.mode == "none" and (eff_auth.mode != "none" or eff_auth.required):
        spec.auth = eff_auth

    validation = validate_ui_test(spec)
    if not validation.executable:
        return _rejected_result(spec, validation, browser_type=browser_type)

    eff_run_id = run_id or f"standalone_{int(time.time())}"
    store = evidence_store or get_evidence_store()

    try:
        with sync_playwright() as p:
            browser = _launch_browser(p, browser_type)
            try:
                return _run_spec_in_browser(
                    spec,
                    browser,
                    run_id=eff_run_id,
                    browser_type=browser_type,
                    evidence_store=store,
                    take_screenshots=take_screenshots,
                    verify_tls=verify_tls,
                    safety_kwargs=safety_kwargs,
                    hitl_enabled=hitl_enabled,
                    hitl_timeout_seconds=hitl_timeout_seconds,
                    persist_db=persist_db,
                    hitl_fail_fast=hitl_fail_fast,
                )
            finally:
                browser.close()
    except Exception as exc:
        return _infra_error_result(spec, exc, browser_type=browser_type)


def execute_playwright_suite(
    test_cases: List[Any],
    browser_type: str = "chromium",
    base_url: str = "",
    auth_override: Optional[Any] = None,
    max_workers: int = 3,
    headless: bool = True,
    take_screenshots: bool = True,
    run_id: Optional[str] = None,
    evidence_store: Optional[EvidenceStore] = None,
    verify_tls: Optional[bool] = None,
    safety_kwargs: Optional[Dict[str, Any]] = None,
    hitl_enabled: Optional[bool] = None,
    hitl_timeout_seconds: Optional[int] = None,
    persist_db: bool = False,
) -> List[Dict[str, Any]]:
    """Execute a suite of UI tests reusing one Browser per worker thread with isolated BrowserContexts."""
    settings = get_settings()
    eff_run_id = run_id or f"suite_{int(time.time())}"
    store = evidence_store or get_evidence_store()
    eff_hitl = settings.hitl_enabled if hitl_enabled is None else bool(hitl_enabled)
    eff_auth = _coerce_auth_override(auth_override)

    results: List[Dict[str, Any]] = []
    executable_specs: List[FunctionalUITestSpec] = []

    for tc in test_cases:
        spec = _coerce_spec(tc, base_url=base_url)
        if eff_auth is not None and spec.auth.mode == "none" and (eff_auth.mode != "none" or eff_auth.required):
            spec.auth = eff_auth
        validation = validate_ui_test(spec)
        if not validation.executable:
            results.append(_rejected_result(spec, validation, browser_type=browser_type, skip_non_executable=True))
        else:
            executable_specs.append(spec)

    if not executable_specs:
        return results

    # Run sequentially within a browser engine when headed (one visible desktop window)
    # or when HITL is enabled without pre-shared auth so session state carries across tests.
    if (not headless) or (eff_hitl and eff_auth is None and len(executable_specs) > 1):
        worker_count = 1
    else:
        worker_count = max(1, min(max_workers, len(executable_specs), 8))

    chunks: List[List[FunctionalUITestSpec]] = [[] for _ in range(worker_count)]
    for idx, spec in enumerate(executable_specs):
        chunks[idx % worker_count].append(spec)

    captcha_blocked_origins: Dict[str, str] = {}
    captcha_lock = threading.Lock()

    def run_worker(batch: List[FunctionalUITestSpec]) -> List[Dict[str, Any]]:
        batch_results: List[Dict[str, Any]] = []
        eff_tls_verify = settings.default_verify_tls if verify_tls is None else bool(verify_tls)
        eff_safety: Dict[str, Any] = dict(safety_kwargs or {"require_explicit_scope": False})
        try:
            with sync_playwright() as p:
                browser = _launch_browser(p, browser_type, headless=headless)
                shared_context: Optional[BrowserContext] = None
                shared_page: Optional[Page] = None
                try:
                    if not headless:
                        shared_ctx_kwargs: Dict[str, Any] = {
                            "ignore_https_errors": not eff_tls_verify,
                            "no_viewport": True,
                        }
                        if batch and batch[0].auth.mode == "storage_state":
                            resolved_state, err_auth = resolve_storage_state(batch[0].auth)
                            if not err_auth and resolved_state is not None:
                                shared_ctx_kwargs["storage_state"] = resolved_state
                        else:
                            ephemeral_state = get_hitl_manager().get_ephemeral_browser_state(eff_run_id, browser_type)
                            if ephemeral_state is not None:
                                shared_ctx_kwargs["storage_state"] = ephemeral_state
                        shared_context = browser.new_context(**shared_ctx_kwargs)

                        def _shared_route_ssrf_guard(route: Any) -> None:
                            req_url = route.request.url
                            if req_url.startswith(("http://", "https://")):
                                try:
                                    assert_url_safe_to_connect(
                                        req_url,
                                        allowed_hosts=[
                                            *(eff_safety.get("allowed_hosts") or []),
                                            urlparse(req_url).hostname or "",
                                        ],
                                        authorized=True,
                                        allow_external=True,
                                        require_explicit_scope=False,
                                    )
                                except SSRFBlockedError:
                                    route.abort("blockedbyclient")
                                    return
                            route.continue_()

                        shared_context.route("**/*", _shared_route_ssrf_guard)
                        shared_page = shared_context.new_page()

                    for spec in batch:
                        origin = _spec_origin(spec)
                        if origin:
                            with captcha_lock:
                                prior_block = captcha_blocked_origins.get(origin)
                            if prior_block:
                                res = _bot_blocked_result(spec, origin, prior_block, browser_type=browser_type)
                                batch_results.append(res)
                                if persist_db:
                                    try:
                                        from db import repository

                                        repository.upsert_live_playwright_result(eff_run_id, res)
                                    except Exception:
                                        pass
                                continue

                        if shared_context is not None and (shared_page is None or shared_page.is_closed()):
                            try:
                                shared_page = shared_context.new_page()
                            except Exception:
                                shared_page = None

                        res = _run_spec_in_browser(
                            spec,
                            browser,
                            run_id=eff_run_id,
                            browser_type=browser_type,
                            evidence_store=store,
                            take_screenshots=take_screenshots,
                            verify_tls=verify_tls,
                            safety_kwargs=safety_kwargs,
                            hitl_enabled=eff_hitl,
                            hitl_timeout_seconds=hitl_timeout_seconds,
                            persist_db=persist_db,
                            headless=headless,
                            shared_context=shared_context,
                            shared_page=shared_page,
                        )
                        if (
                            res.get("status") != "passed"
                            and res.get("failure_classification") == FailureClassification.INFRASTRUCTURE_ERROR.value
                            and not res.get("hitl_events")
                        ):
                            if shared_context is not None and (shared_page is None or shared_page.is_closed()):
                                try:
                                    shared_page = shared_context.new_page()
                                except Exception:
                                    shared_page = None
                            res = _run_spec_in_browser(
                                spec,
                                browser,
                                run_id=eff_run_id,
                                browser_type=browser_type,
                                evidence_store=store,
                                take_screenshots=take_screenshots,
                                verify_tls=verify_tls,
                                safety_kwargs=safety_kwargs,
                                hitl_enabled=eff_hitl,
                                hitl_timeout_seconds=hitl_timeout_seconds,
                                persist_db=persist_db,
                                headless=headless,
                                shared_context=shared_context,
                                shared_page=shared_page,
                            )
                        if res.get("blocked_reason") == "bot_protection_blocked" and origin:
                            with captcha_lock:
                                captcha_blocked_origins.setdefault(
                                    origin,
                                    str(res.get("error") or "CAPTCHA challenge timed out."),
                                )
                        batch_results.append(res)
                        if persist_db:
                            try:
                                from db import repository

                                repository.upsert_live_playwright_result(eff_run_id, res)
                            except Exception:
                                pass
                finally:
                    if shared_context is not None:
                        try:
                            shared_context.close()
                        except Exception:
                            pass
                    browser.close()
        except Exception as worker_exc:
            logger.error(
                "Playwright worker browser launch failed",
                extra={"extra_data": {"browser": browser_type, "error": str(worker_exc)}},
            )
            for spec in batch:
                batch_results.append(_infra_error_result(spec, worker_exc, browser_type=browser_type))
        return batch_results

    if worker_count == 1:
        results.extend(run_worker(chunks[0]))
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=worker_count) as executor:
            futures = [executor.submit(run_worker, chunk) for chunk in chunks if chunk]
            for fut in concurrent.futures.as_completed(futures):
                results.extend(fut.result())

    return results


def execute_playwright_multi_browser(
    test_cases: List[Any],
    *,
    browsers: Optional[List[str]] = None,
    base_url: str = "",
    auth_override: Optional[AuthConfig] = None,
    max_workers: int = 3,
    headless: bool = True,
    take_screenshots: bool = True,
    run_id: Optional[str] = None,
    evidence_store: Optional[EvidenceStore] = None,
    verify_tls: Optional[bool] = None,
    safety_kwargs: Optional[Dict[str, Any]] = None,
    hitl_enabled: Optional[bool] = None,
    hitl_timeout_seconds: Optional[int] = None,
    persist_db: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Execute UI tests across all requested browser engines and report real per-engine status."""
    engine_list = resolve_browser_selection(browsers=browsers)

    all_results: List[Dict[str, Any]] = []
    engine_status: Dict[str, Dict[str, Any]] = {}

    for browser_name in dict.fromkeys(engine_list):
        b_results = execute_playwright_suite(
            test_cases,
            browser_type=browser_name,
            base_url=base_url,
            auth_override=auth_override,
            max_workers=max_workers,
            headless=headless,
            take_screenshots=take_screenshots,
            run_id=run_id,
            evidence_store=store if (store := evidence_store) else None,
            verify_tls=verify_tls,
            safety_kwargs=safety_kwargs,
            hitl_enabled=hitl_enabled,
            hitl_timeout_seconds=hitl_timeout_seconds,
            persist_db=persist_db,
        )
        all_results.extend(b_results)
        passed = sum(1 for r in b_results if r.get("status") == "passed")
        blocked = sum(1 for r in b_results if r.get("status") == "blocked")
        skipped = sum(1 for r in b_results if r.get("status") == "skipped")
        failed = sum(
            1 for r in b_results if r.get("status") not in ("passed", "blocked", "skipped")
        )
        infra_errs = sum(
            1 for r in b_results if r.get("failure_classification") == FailureClassification.INFRASTRUCTURE_ERROR.value
        )
        total = len(b_results)
        if total > 0 and infra_errs == total:
            st = "incomplete"
        elif total == 0:
            st = "skipped"
        elif failed == 0:
            st = "completed"
        else:
            st = "failed"
        engine_status[browser_name] = {
            "browser": browser_name,
            "status": st,
            "total": total,
            "passed": passed,
            "failed": failed,
            "blocked": blocked,
            "skipped": skipped,
            "infrastructure_errors": infra_errs,
        }

    return all_results, engine_status
