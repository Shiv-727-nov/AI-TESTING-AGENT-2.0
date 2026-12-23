"""Establish an authenticated session, interactively, and save it.

    python -m app.execution.auth_login [--profile google] [--force]

Opens a **headed** browser, fills in the configured test-account credentials,
and then gets out of the way. If the provider asks for a CAPTCHA, a second
factor or a "was this you" confirmation, this waits while the operator answers
it in the window. Nothing is automated past a security check — see
`app.execution.auth` for why that is a design position and not a limitation.

The session that results is verified before it is saved, so a run that ends on
a challenge page saves nothing and says so. A saved session is then reused by
`EXECUTION_MODE=local` runs and by the walkthrough recorder until it expires.

**Run this yourself, at a terminal.** It is deliberately not reachable from the
API: it needs a human at the keyboard, and an endpoint that opened a browser
on a server and waited for one would hang until its timeout.

Credentials come only from the environment, are never printed, and never reach
a log — including the provider's own error text, which is redacted before it is
shown.
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import Any

from app.config import get_settings
from app.execution.auth import (
    AuthProfile,
    Credentials,
    credentials_for,
    profile_named,
    redact,
    storage_state_for,
    verify_signed_in,
)

#: How long the operator has to finish a challenge before this gives up. Long,
#: because an unexpected verification can mean fetching a phone.
CHALLENGE_TIMEOUT_SECONDS = 600.0

#: How often the sign-in is re-checked while waiting for the operator.
POLL_SECONDS = 2.0

#: Playwright's own default is 30s; a sign-in page on a cold profile is slower.
NAVIGATION_TIMEOUT_MS = 60_000


def _say(message: str) -> None:
    """Print for the operator. Every message passes through `redact` first."""
    print(redact(message), flush=True)


def _fill_credentials(page: Any, profile: AuthProfile, credentials: Credentials) -> None:
    """Enter the email, then the password, as a person would.

    Accessible names rather than CSS, for the reason `AuthProfile` gives: a
    sign-in page's class names change far more often than its labels. Each
    step is best-effort — the provider may present them on one page or two, or
    may skip the email step entirely for a remembered account — and anything
    that does not appear is simply left to the operator.
    """
    try:
        email_box = page.get_by_label("Email or phone")
        if email_box.count() == 0:
            email_box = page.locator('input[type="email"]')
        if email_box.count() > 0:
            email_box.first.fill(credentials.email, timeout=15_000)
            page.get_by_role("button", name="Next").first.click(timeout=15_000)
    except Exception as exc:  # noqa: BLE001 - the operator can finish by hand
        _say(f"  (could not fill the email automatically: {type(exc).__name__})")

    try:
        password_box = page.locator('input[type="password"]')
        password_box.first.wait_for(state="visible", timeout=30_000)
        password_box.first.fill(credentials.password.get_secret_value(), timeout=15_000)
        page.get_by_role("button", name="Next").first.click(timeout=15_000)
    except Exception as exc:  # noqa: BLE001
        _say(f"  (could not fill the password automatically: {type(exc).__name__})")


def _wait_for_the_operator(page: Any, profile: AuthProfile) -> bool:
    """Poll until the session verifies, or the operator runs out of time.

    Verification is the *only* success condition. A page that stops looking
    like a sign-in form is not a signed-in session, and treating it as one is
    how an expired session later reports an application as broken.
    """
    deadline = time.monotonic() + CHALLENGE_TIMEOUT_SECONDS
    announced = False
    while time.monotonic() < deadline:
        state = verify_signed_in(page, profile, timeout_ms=15_000)
        if state.authenticated:
            return True
        if not announced:
            _say(
                "\n  Waiting for you to finish signing in in the browser window.\n"
                "  If Google is asking for a code, a CAPTCHA or a confirmation,\n"
                "  complete it there - this will notice when you are done.\n"
            )
            announced = True
        time.sleep(POLL_SECONDS)
    return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", default="google", help="which sign-in to establish")
    parser.add_argument(
        "--force",
        action="store_true",
        help="sign in again even if a usable session is already saved",
    )
    args = parser.parse_args(argv)

    settings = get_settings()
    profile = profile_named(args.profile)
    state = storage_state_for(profile, settings)

    # Credentials are checked before anything opens, so a misconfigured run
    # costs nothing and names the variable to set.
    credentials = credentials_for(profile)

    _say(f"Profile      : {profile.name} ({profile.description})")
    _say(
        f"Account      : {credentials.email.split('@')[0][:1]}***@{credentials.email.split('@')[-1]}"
    )
    _say(f"Session file : {state.path}")
    _say(
        "\nUse a DEDICATED test account. This opens a real browser and signs in "
        "for real;\nnothing here bypasses a CAPTCHA, a second factor or any other "
        "security check.\n"
    )

    if state.fresh and not args.force:
        _say("A recent session is already saved. Re-run with --force to replace it.")
        return 0

    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        _say(
            "playwright is not installed. Install it with "
            '`pip install -e ".[walkthrough]"` and then '
            "`python -m playwright install chromium`."
        )
        return 3

    # Through the same helper the recorder uses, and for the same reason: this
    # window is one an operator has to read and type into, often to complete a
    # verification challenge. Handing them a 1280px window to resize first is
    # the complaint `app.walkthrough.window` exists to prevent, and a test
    # pins that no launch anywhere under `app/` bypasses it.
    from app.walkthrough.window import context_options, launch_options

    with sync_playwright() as pw:
        browser = pw.chromium.launch(**launch_options(headless=False))
        context = browser.new_context(**context_options(headless=False))
        page = context.new_page()
        try:
            _say(f"Opening {profile.sign_in_url} ...")
            page.goto(
                profile.sign_in_url, wait_until="domcontentloaded", timeout=NAVIGATION_TIMEOUT_MS
            )
            _fill_credentials(page, profile, credentials)

            if not _wait_for_the_operator(page, profile):
                _say(
                    "\nFAILED: the session was never verified as signed in.\n"
                    "Nothing has been saved. The browser is closing."
                )
                return 1

            saved = context.storage_state()
            state.write(saved)
            cookies = len(saved.get("cookies", []))
            _say(
                f"\nOK: signed in and verified. Saved {cookies} cookie(s) to the session file.\n"
                f"It will be reused for about {settings.auth_state_max_age_seconds / 3600:.0f} "
                "hour(s), and re-verified before each protected run."
            )
            return 0
        except Exception as exc:  # noqa: BLE001 - reported, never raised at a terminal
            _say(f"\nFAILED: {type(exc).__name__}: {exc}")
            return 1
        finally:
            context.close()
            browser.close()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
