"""Run one case in a browser that is already signed in.

**Why this is not a change to the runner.** `app/execution/runner/` is a
*vendored* copy of the Phase 2 engine, kept byte-identical to it and pinned by
`app.execution.parity.PINNED_VENDORED_DIGEST`. Adding a storage-state argument
to `execute_playwright_test` would fork it, and the next upstream change would
have to be merged by hand forever.

The runner anticipated this. `run_test_case(page, test_case, ...)` takes an
*already-open page* and says why in its own docstring — "separated from browser
setup so it can be driven by a fake page in tests without launching anything".
That is the seam, and this module is the one caller that uses it: it opens the
browser itself, seeds the context with a saved session, and then hands the page
to exactly the same step executor, assertion evaluator and failure classifier
the ordinary path uses. **No step, no assertion and no verdict is reimplemented
here**, so an authenticated run and an anonymous one cannot disagree about what
a case means.

**The session is verified before the case runs, and the case is abandoned if it
is not valid.** An expired cookie does not fail quietly: the browser lands on a
sign-in page, every locator misses, and the run reports the application broken.
So the first thing this does with an authenticated context is prove it is
authenticated, and a case whose session cannot be proved is returned as an
`environment_error` — never as a failure of the application, and never as a
pass.

Evidence is captured the same way, through the hooks `run_test_case` already
offers. Screenshots are written per step; the session cookie is never among
what is written, because a screenshot is a picture of a page.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.execution.auth import AuthProfile, StorageState, redact, verify_signed_in
from app.execution.local import load_runner

logger = logging.getLogger(__name__)

__all__ = ["AuthenticatedRunner", "SessionUnavailable"]


@dataclass(frozen=True)
class SessionUnavailable(Exception):
    """No usable signed-in session, so the case was not run."""

    detail: str


def _safe_folder(test_id: str, when: int) -> str:
    """The runner's own naming rule, so evidence lands where a reader expects."""
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", test_id).strip(".")[:64] or "test"
    return f"{safe}_{when}"


@dataclass
class AuthenticatedRunner:
    """Executes a converted case in a context seeded with a saved session."""

    profile: AuthProfile
    state: StorageState
    evidence_dir: str
    #: Matches the runner's own default so an authenticated run is not shaped
    #: differently from an anonymous one.
    viewport: tuple[int, int] = (1440, 900)

    def run(self, payload: dict[str, Any]) -> dict[str, Any]:
        """One case, in the runner's own result shape.

        Raises `SessionUnavailable` before opening anything when there is no
        saved session to use — the caller turns that into a blocked case with
        the reason attached, which is more useful than a run that could only
        have failed.
        """
        saved = self.state.read()
        if saved is None:
            raise SessionUnavailable(
                f"no saved {self.profile.name} session; run "
                f"`python -m app.execution.auth_login --profile {self.profile.name}` first"
            )
        if not self.state.fresh:
            raise SessionUnavailable(
                f"the saved {self.profile.name} session is older than this deployment "
                "reuses; sign in again"
            )

        runner = load_runner()
        from playwright.sync_api import sync_playwright

        test_id = str(payload.get("test_id") or payload.get("id") or "test_default")
        folder = _safe_folder(test_id, int(time.time()))
        case_dir = Path(self.evidence_dir) / folder
        case_dir.mkdir(parents=True, exist_ok=True)

        screenshots: list[str] = []
        dialog_logs: list[str] = []
        steps: list[dict[str, Any]] = []
        failure: dict[str, Any] | None = None

        with sync_playwright() as playwright:
            # Through the one helper every Chromium launch under `app/` goes
            # through, which a test enforces. Headless it returns exactly
            # `{"headless": True}` - what the vendored runner itself passes -
            # so an authenticated run is launched identically to an anonymous
            # one and only the context differs.
            from app.walkthrough.window import launch_options

            browser = playwright.chromium.launch(**launch_options(headless=True))
            context = browser.new_context(
                viewport={"width": self.viewport[0], "height": self.viewport[1]},
                device_scale_factor=1,
                ignore_https_errors=True,
                # The whole point: the browser starts already holding the
                # cookies a sign-in produced.
                storage_state=saved,
            )
            page = context.new_page()

            def handle_dialog(dialog: Any) -> None:
                dialog_logs.append(f"{dialog.type}: {dialog.message}")
                dialog.dismiss()

            page.on("dialog", handle_dialog)

            def shoot(label: str) -> None:
                try:
                    page.screenshot(path=str(case_dir / label))
                    screenshots.append(f"/evidence/{folder}/{label}")
                except Exception:  # noqa: BLE001 - evidence is best effort
                    logger.debug("could not capture evidence for %s", test_id)

            try:
                # **Prove it before trusting it.** A session that does not
                # verify means this case was never going to test anything.
                session = verify_signed_in(page, self.profile)
                if not session.authenticated:
                    shoot("session_not_authenticated.png")
                    failure = _environment_failure(
                        f"the saved {self.profile.name} session is not signed in "
                        f"({session.detail}). The case was abandoned rather than "
                        "run signed out."
                    )
                else:
                    steps, failure = runner.run_test_case(
                        page,
                        payload,
                        dialog_logs=dialog_logs,
                        before_step=lambda i: shoot(f"step_{i + 1}_before.png"),
                        after_step=lambda i: shoot(f"step_{i + 1}_after.png"),
                        on_step_error=lambda i: shoot(f"step_{i + 1}_error.png"),
                    )
            except Exception as exc:  # noqa: BLE001 - mirrors the runner's own guard
                failure = _environment_failure(
                    redact(f"the browser session could not be completed: {exc}")
                )
            finally:
                context.close()
                browser.close()

        self._write_session_note(case_dir)
        result: dict[str, Any] = {
            "test_id": test_id,
            "name": str(payload.get("name") or test_id),
            "status": "failed" if failure else "passed",
            "evidence_dir": str(case_dir),
            "steps": steps,
            "screenshots": screenshots,
            "video_url": "",
            "runner_contract_version": runner.RUNNER_CONTRACT_VERSION,
        }
        if failure:
            result["failure"] = failure
            result["error"] = failure.get("detail", "")
        return result

    def _write_session_note(self, case_dir: Path) -> None:
        """Record *that* the run was authenticated, never *how*.

        A reader of the evidence has to be able to tell an authenticated run
        from an anonymous one — it changes what the screenshots mean. The
        profile name and the session's age say that; the cookies say it too and
        are never written, because evidence folders get attached to tickets.
        """
        try:
            (case_dir / "session.json").write_text(
                json.dumps(
                    {
                        "authenticated": True,
                        "profile": self.profile.name,
                        "session_age_seconds": self.state.age_seconds,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        except OSError:  # pragma: no cover - evidence is best effort
            logger.debug("could not write the session note")


def _environment_failure(detail: str) -> dict[str, Any]:
    """The runner's own failure shape for "not the application's fault"."""
    return {
        "kind": "environment_error",
        "code": "navigation_failed",
        "detail": detail,
    }


def evidence_dir_for(settings: Any) -> str:
    """Where an authenticated run writes its evidence."""
    return os.path.join(settings.execution_evidence_dir, "authenticated")
