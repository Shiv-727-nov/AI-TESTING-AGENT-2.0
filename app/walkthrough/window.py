"""Open the recorder's browser window maximized, and prove it before recording.

**The root cause this removes.** `WalkthroughRecorder.start` launched Chromium
with `launch(headless=self.headless)` and built its context with
`new_context()` — no window arguments and no viewport override. Chromium then
opens at its default restored size and Playwright pins the page to its default
**1280x720** viewport, so an operator had to click maximize on every single
recording session, and the page still rendered at 1280x720 inside whatever
window they had just resized.

Those are two separate problems and both have to be fixed:

* the **OS window** has to open maximized — `--start-maximized`, and the CDP
  window API as the fallback when the flag does not take;
* the **page viewport** has to follow that window rather than staying at a
  fixed size — `no_viewport=True`, which is Playwright Python's way of saying
  "no emulated viewport; use the window".

Fixing only the first leaves a maximized window rendering a 1280-wide page.
Fixing only the second leaves a full-bleed page in a small window.

**Headless is untouched.** There is no OS window to maximize, `--start-maximized`
means nothing, and removing the fixed viewport would change the size every
existing headless capture is taken at. So every function here is a no-op when
`headless` is true, and a headless recording behaves exactly as it did.

**Readiness is verified, not assumed.** `maximize_window` re-reads the window
after acting and raises `RecorderError` when it is still not filling the
screen, so a recorder cannot report itself ready in a window state the operator
would have had to fix by hand. The check compares the window against
`screen.availWidth/availHeight`, never against a pixel count, so it holds on
any monitor and in CI.

Pure configuration and one CDP call: no database, no provider, no network.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from app.core.errors import AppError

logger = logging.getLogger(__name__)

__all__ = [
    "MAXIMIZE_ARGS",
    "WindowNotMaximizedError",
    "WindowState",
    "context_options",
    "launch_options",
    "maximize_window",
    "measure_window",
]


class WindowNotMaximizedError(AppError):
    """The recorder's window could not be put into a maximized state.

    Its own type, rather than `RecorderError`, because `RecorderError` lives in
    `app.walkthrough.recorder` and importing it here would be a cycle. The
    recorder catches this and re-raises its own error with these details
    intact, so a caller still sees one error type from a recording and the
    operator still sees what the window actually measured.
    """

    code = "recorder_window_error"


#: Chromium's own switch for opening maximized. First choice because it applies
#: before the window is ever painted, so there is no visible resize — and
#: because it needs no CDP round trip.
#:
#: It is **not** sufficient on its own: it is ignored when Chromium restores a
#: previous window state from a profile, and on some window managers. That is
#: what `maximize_window` exists to catch.
MAXIMIZE_ARGS: tuple[str, ...] = ("--start-maximized",)

#: How far below the available screen size a window may sit and still count as
#: maximized. Window borders, a shadow, or a fractional display scale can each
#: cost a few pixels, and a maximized Chromium on Windows is occasionally
#: reported one or two pixels under. Deliberately small: a *restored* window is
#: hundreds of pixels short, so this cannot mistake one for the other.
MAXIMIZE_SLACK_PX = 24

#: Read once from the page, so the check and the error message describe the same
#: observation rather than two reads a resize could fall between.
_MEASURE = """() => ({
  outerWidth: window.outerWidth,
  outerHeight: window.outerHeight,
  innerWidth: window.innerWidth,
  innerHeight: window.innerHeight,
  availWidth: window.screen.availWidth,
  availHeight: window.screen.availHeight,
})"""


@dataclass(frozen=True)
class WindowState:
    """What the recorder's window measured, and whether it is maximized.

    `skipped` is true for a headless run, where there is no window and the
    question does not apply. A caller must treat `skipped` as "nothing to
    verify", never as "verified".
    """

    outer_width: int = 0
    outer_height: int = 0
    inner_width: int = 0
    inner_height: int = 0
    avail_width: int = 0
    avail_height: int = 0
    skipped: bool = False
    #: True when the window had to be maximized through CDP because
    #: `--start-maximized` had not taken effect. Recorded because it is the
    #: signal that the flag is no longer reliable on this platform.
    used_cdp: bool = False

    @property
    def maximized(self) -> bool:
        """Whether the window fills the screen's available area.

        Measured against `screen.availWidth/availHeight` rather than a pixel
        threshold: a 1366x768 laptop maximizes to less than Playwright's own
        1280x720 default, so "bigger than the default" would call a correctly
        maximized window a failure.
        """
        if self.skipped:
            return False
        if self.avail_width <= 0 or self.avail_height <= 0:
            return False
        return (
            self.outer_width >= self.avail_width - MAXIMIZE_SLACK_PX
            and self.outer_height >= self.avail_height - MAXIMIZE_SLACK_PX
        )

    def to_metrics(self) -> dict[str, Any]:
        """Flat and JSON-safe, for a recording's metadata or a log line."""
        return {
            "maximized": self.maximized,
            "skipped": self.skipped,
            "used_cdp": self.used_cdp,
            "outer": [self.outer_width, self.outer_height],
            "inner": [self.inner_width, self.inner_height],
            "available": [self.avail_width, self.avail_height],
        }


def launch_options(*, headless: bool) -> dict[str, Any]:
    """The keyword arguments for `chromium.launch`.

    One place decides this, so a future recorder entry point cannot reintroduce
    a bare `launch(headless=...)` — `tests/test_walkthrough_window.py` pins that
    by source.
    """
    if headless:
        return {"headless": True}
    return {"headless": False, "args": list(MAXIMIZE_ARGS)}


def context_options(*, headless: bool) -> dict[str, Any]:
    """The keyword arguments for `browser.new_context`.

    `no_viewport=True` is the half that makes the maximized window *useful*:
    without it Playwright emulates a fixed 1280x720 viewport and the page
    renders at that size however large the window is.

    Headless keeps the default viewport deliberately. A headless capture has no
    window for the page to follow, and `no_viewport` there would silently change
    the dimensions every existing headless recording is taken at.
    """
    if headless:
        return {}
    return {"no_viewport": True}


def measure_window(page: Any) -> WindowState:
    """Read the window's current geometry from the page."""
    raw = page.evaluate(_MEASURE)
    return WindowState(
        outer_width=int(raw.get("outerWidth") or 0),
        outer_height=int(raw.get("outerHeight") or 0),
        inner_width=int(raw.get("innerWidth") or 0),
        inner_height=int(raw.get("innerHeight") or 0),
        avail_width=int(raw.get("availWidth") or 0),
        avail_height=int(raw.get("availHeight") or 0),
    )


def _maximize_through_cdp(page: Any) -> None:
    """Ask Chromium to maximize the window that owns `page`.

    The supported browser-window API: `Browser.setWindowBounds` with
    `windowState: "maximized"`. Used only when the launch flag did not take,
    because it happens after the window is painted and is therefore visible as
    a resize.

    `bounds` carries the state and nothing else — Chromium rejects a request
    that sets a state together with explicit dimensions.
    """
    session = page.context.new_cdp_session(page)
    try:
        target = session.send("Browser.getWindowForTarget")
        session.send(
            "Browser.setWindowBounds",
            {"windowId": target["windowId"], "bounds": {"windowState": "maximized"}},
        )
    finally:
        try:
            session.detach()
        except Exception:  # pragma: no cover - teardown is best effort
            logger.debug("could not detach the CDP session", exc_info=True)


def maximize_window(page: Any, *, headless: bool) -> WindowState:
    """Ensure `page`'s window is maximized, and prove it. Raises if it is not.

    Called **before** the opening navigation and before the first screen is
    observed, so an operator never interacts with a window they would have had
    to resize, and the first captured screen is taken at the final size.

    Three steps, each only as expensive as it needs to be:

    1. measure — `--start-maximized` has usually already done the work, and
       then nothing else happens;
    2. if it has not, maximize through CDP and measure again;
    3. if it still has not, raise. **The recorder must not report itself ready
       in a window state the operator would have to fix by hand** — that is the
       whole complaint this fixes, and silently continuing would reproduce it
       with extra steps.

    A headless run returns `WindowState(skipped=True)` without touching the
    page: there is no window, and `skipped` is not `maximized`.
    """
    if headless:
        return WindowState(skipped=True)

    state = measure_window(page)
    if state.maximized:
        return state

    logger.info(
        "the recorder window did not open maximized (%sx%s of %sx%s available); "
        "maximizing through the browser window API",
        state.outer_width,
        state.outer_height,
        state.avail_width,
        state.avail_height,
    )
    try:
        _maximize_through_cdp(page)
    except Exception as exc:
        raise WindowNotMaximizedError(
            "could not maximize the recorder's browser window",
            details={
                "reason": type(exc).__name__,
                "stage": "browser_window_api",
                **state.to_metrics(),
            },
        ) from exc

    state = measure_window(page)
    state = WindowState(
        outer_width=state.outer_width,
        outer_height=state.outer_height,
        inner_width=state.inner_width,
        inner_height=state.inner_height,
        avail_width=state.avail_width,
        avail_height=state.avail_height,
        used_cdp=True,
    )
    if not state.maximized:
        raise WindowNotMaximizedError(
            "the recorder's browser window is not maximized, so recording was not started",
            details={"stage": "verification", **state.to_metrics()},
        )
    return state
