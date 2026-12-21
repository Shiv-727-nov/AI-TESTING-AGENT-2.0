"""Multi-signal authentication, OTP/MFA, and verification state detector.

Combines DOM form/input semantics, ARIA/alert error banners, URL/title cues,
authenticated app landmarks, and HTTP auth network events to detect:
1. When execution is paused on an authentication / OTP / MFA challenge.
2. Whether verification failed or transitioned to another challenge (e.g. Password -> OTP).
3. When verification genuinely succeeded so execution can automatically resume.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from playwright.sync_api import Page

_AUTH_PATH_RE = re.compile(
    r"/(?:login|signin|sign-in|log-in|auth|oauth|sso|otp|mfa|2fa|two-factor|"
    r"verify|verification|challenge|checkpoint|confirm-email|password)(?:/|$|\?)",
    re.I,
)
_ERROR_TEXT_RE = re.compile(
    r"\b(?:invalid\s+(?:otp|code|pin|password|credentials|token)|"
    r"incorrect\s+(?:otp|code|pin|password)|wrong\s+(?:otp|code|password)|"
    r"expired|code\s+has\s+expired|try\s+again|verification\s+failed|"
    r"unauthorized|authentication\s+failed|too\s+many\s+attempts)\b",
    re.I,
)


@dataclass
class AuthChallengeState:
    is_challenge: bool
    challenge_kind: str  # none | password_login | otp_mfa | email_verification | auth_gate
    url: str
    path: str
    has_password_input: bool = False
    has_otp_input: bool = False
    has_email_verify_cue: bool = False
    error_message: str = ""
    signals: List[str] = field(default_factory=list)
    cookie_names: List[str] = field(default_factory=list)
    dom_ready: bool = True


@dataclass
class VerificationCheckResult:
    verified: bool
    still_challenged: bool
    challenge_state: AuthChallengeState
    signals: List[str] = field(default_factory=list)
    error_message: str = ""


def _cookie_names_safe(page: Page) -> List[str]:
    """Return ONLY sorted cookie names (never cookie values!) for transition comparison."""
    try:
        return sorted({str(c.get("name") or "") for c in page.context.cookies() if c.get("name")})
    except Exception:
        return []


def inspect_auth_challenge(
    page: Page,
    *,
    recent_http_statuses: Optional[List[Dict[str, Any]]] = None,
) -> AuthChallengeState:
    """Inspect live Playwright Page using DOM, network, and URL signals."""
    current_url = page.url or ""
    path = urlparse(current_url).path or "/"
    cookie_names = _cookie_names_safe(page)

    try:
        dom = page.evaluate("""() => {
            const isVisible = (el) => {
                if (!el) return false;
                const st = window.getComputedStyle(el);
                if (st.display === 'none' || st.visibility === 'hidden' || parseFloat(st.opacity || '1') === 0) return false;
                const r = el.getBoundingClientRect();
                return r.width > 0 && r.height > 0;
            };
            const inputs = Array.from(document.querySelectorAll('input')).filter(isVisible);
            let passwordInputs = 0;
            let otpInputs = 0;
            for (const inp of inputs) {
                const t = (inp.type || 'text').toLowerCase();
                const ac = (inp.getAttribute('autocomplete') || '').toLowerCase();
                const meta = [
                    inp.name || '', inp.id || '', inp.placeholder || '',
                    inp.getAttribute('aria-label') || '', inp.getAttribute('data-testid') || ''
                ].join(' ').toLowerCase();
                if (t === 'password') {
                    passwordInputs += 1;
                } else if (
                    ac === 'one-time-code' ||
                    /\\b(otp|mfa|2fa|totp|passcode|pin|verification[_\\s-]*code|auth[_\\s-]*code)\\b/i.test(meta) ||
                    (inp.maxLength === 1 && inputs.length >= 4)
                ) {
                    otpInputs += 1;
                }
            }
            const forms = Array.from(document.querySelectorAll('form')).filter(isVisible).length;
            const alertNodes = Array.from(document.querySelectorAll('[role="alert"], .error, .alert-danger, .invalid-feedback, [aria-invalid="true"], [data-error]')).filter(isVisible);
            const alertTexts = alertNodes.map(n => (n.innerText || n.textContent || '').trim()).filter(Boolean);
            const bodyText = (document.body ? (document.body.innerText || '') : '').slice(0, 3000);
            const title = (document.title || '').trim();
            const hasVerifyBtn = Array.from(document.querySelectorAll('button, input[type="submit"], a')).filter(isVisible)
                .some(el => /\\b(verify|resend|confirm\\s+email|send\\s+code|submit\\s+otp|sign\\s+in|log\\s+in|continue)\\b/i.test((el.innerText || el.value || '').trim()));
            const hasProtectedNav = Array.from(document.querySelectorAll('a, button')).filter(isVisible)
                .some(el => /\\b(logout|log\\s+out|sign\\s+out|account|profile|dashboard|settings)\\b/i.test((el.innerText || el.getAttribute('aria-label') || '').trim()));
            return {
                passwordInputs,
                otpInputs,
                forms,
                alertTexts,
                bodyText,
                title,
                hasVerifyBtn,
                hasProtectedNav,
            };
        }""")
    except Exception:
        return AuthChallengeState(
            is_challenge=False,
            challenge_kind="none",
            url=current_url,
            path=path,
            cookie_names=cookie_names,
            dom_ready=False,
        )

    pw_count = int(dom.get("passwordInputs", 0))
    otp_count = int(dom.get("otpInputs", 0))
    forms = int(dom.get("forms", 0))
    alert_texts = [str(t) for t in (dom.get("alertTexts") or []) if t]
    body_text = str(dom.get("bodyText") or "")
    title = str(dom.get("title") or "")
    has_verify_btn = bool(dom.get("hasVerifyBtn"))

    signals: List[str] = []
    if pw_count > 0:
        signals.append("visible_password_input")
    if otp_count > 0:
        signals.append("visible_otp_mfa_input")
    if _AUTH_PATH_RE.search(path):
        signals.append("auth_url_path")

    email_cue = bool(
        re.search(
            r"\b(?:enter\s+(?:the\s+)?(?:verification|otp|security|one[- ]time)\s+code|"
            r"check\s+your\s+email|verify\s+your\s+(?:email|account|identity)|"
            r"two[- ]factor\s+authentication|multi[- ]factor)\b",
            f"{title}\n{body_text}",
            re.I,
        )
    )
    if email_cue:
        signals.append("verification_prompt_detected")

    http_401_403 = False
    for ev in (recent_http_statuses or []):
        st = int(ev.get("status") or 0)
        if st in (401, 403):
            http_401_403 = True
            signals.append(f"http_{st}_challenge")
            break

    err_msg = ""
    for candidate in [*alert_texts, body_text]:
        m = _ERROR_TEXT_RE.search(candidate)
        if m:
            err_msg = candidate.strip().splitlines()[0][:200]
            break

    # Determine challenge kind using combined DOM + URL + network evidence
    if otp_count > 0 or (email_cue and re.search(r"\b(?:otp|passcode|2fa|mfa|verification code)\b", body_text, re.I)):
        kind = "otp_mfa"
        is_challenge = True
    elif pw_count > 0:
        kind = "password_login"
        is_challenge = True
    elif email_cue and (forms > 0 or has_verify_btn or _AUTH_PATH_RE.search(path)):
        kind = "email_verification"
        is_challenge = True
    elif http_401_403 and (forms > 0 or _AUTH_PATH_RE.search(path)):
        kind = "auth_gate"
        is_challenge = True
    else:
        kind = "none"
        is_challenge = False

    return AuthChallengeState(
        is_challenge=is_challenge,
        challenge_kind=kind,
        url=current_url,
        path=path,
        has_password_input=pw_count > 0,
        has_otp_input=otp_count > 0,
        has_email_verify_cue=email_cue,
        error_message=err_msg,
        signals=signals,
        cookie_names=cookie_names,
    )


def check_verification_succeeded(
    page: Page,
    initial_state: AuthChallengeState,
    *,
    recent_http_statuses: Optional[List[Dict[str, Any]]] = None,
) -> VerificationCheckResult:
    """Determine automatically if manual human verification succeeded without false positives."""
    curr = inspect_auth_challenge(page, recent_http_statuses=recent_http_statuses)

    # Reject premature completion if DOM is mid-navigation or execution context is destroyed
    if not curr.dom_ready:
        return VerificationCheckResult(
            verified=False,
            still_challenged=True,
            challenge_state=curr,
            signals=["navigation_in_progress"],
        )

    # Reject premature resume if any auth form / OTP prompt is still active or error appeared
    if curr.is_challenge:
        return VerificationCheckResult(
            verified=False,
            still_challenged=True,
            challenge_state=curr,
            signals=curr.signals,
            error_message=curr.error_message,
        )

    if curr.error_message:
        return VerificationCheckResult(
            verified=False,
            still_challenged=True,
            challenge_state=curr,
            signals=["auth_error_banner_present"],
            error_message=curr.error_message,
        )

    # Check if latest auth HTTP status returned rejection (400/401/403/422)
    for ev in reversed(recent_http_statuses or []):
        st = int(ev.get("status") or 0)
        method = str(ev.get("method") or "GET").upper()
        if method == "POST" and st in (400, 401, 403, 422):
            return VerificationCheckResult(
                verified=False,
                still_challenged=True,
                challenge_state=curr,
                signals=[f"auth_post_rejected_http_{st}"],
                error_message=f"Target rejected verification (HTTP {st}). Waiting for valid verification.",
            )
        if method == "POST" and 200 <= st < 400:
            break

    positive_signals: List[str] = ["challenge_form_cleared"]

    if curr.path != initial_state.path or curr.url != initial_state.url:
        if not _AUTH_PATH_RE.search(curr.path):
            positive_signals.append("navigated_off_auth_url")

    new_cookies = set(curr.cookie_names) - set(initial_state.cookie_names)
    if new_cookies or len(curr.cookie_names) > len(initial_state.cookie_names):
        positive_signals.append("session_cookie_established")

    for ev in (recent_http_statuses or []):
        if str(ev.get("method") or "").upper() == "POST" and 200 <= int(ev.get("status") or 0) < 400:
            positive_signals.append("auth_post_succeeded")
            break

    try:
        has_app_state = page.evaluate("""() => {
            const bodyLen = document.body ? (document.body.innerText || '').trim().length : 0;
            const navOrMain = Boolean(document.querySelector('main, [role="main"], nav, header, [data-testid]'));
            return bodyLen > 10 && navOrMain;
        }""")
        if has_app_state:
            positive_signals.append("authenticated_app_dom_ready")
    except Exception:
        pass

    # Require challenge cleared PLUS at least one concrete positive confirmation signal
    verified = len(positive_signals) >= 2
    return VerificationCheckResult(
        verified=verified,
        still_challenged=not verified,
        challenge_state=curr,
        signals=positive_signals,
    )
