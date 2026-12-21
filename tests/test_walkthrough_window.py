"""The recorder's browser window must open maximized, every session.

**Mocked, not a real browser.** Playwright is an optional dependency and CI has
no desktop, so these drive the launch options, the viewport decision, the
ordering and the failure path through a fake `chromium` — no browser is started
and no window is opened. Whether a real Chromium actually opens maximized on a
particular desktop is stated in the task report, not asserted here: a test that
needed a physical monitor would make CI depend on one.

What *is* asserted is everything that decides the outcome: the flag, the
viewport override, that maximization completes before navigation and before the
first screen, that a failure cannot produce a ready recorder, and that the
headless path is unchanged.
"""

from typing import Any

import pytest

from app.walkthrough.recorder import Recorder, RecorderError
from app.walkthrough.window import (
    MAXIMIZE_ARGS,
    MAXIMIZE_SLACK_PX,
    WindowState,
    context_options,
    launch_options,
    maximize_window,
    measure_window,
)

# --- a fake Playwright ------------------------------------------------------------

#: A maximized 1920x1080 desktop, as the measuring script would report it.
MAXIMIZED = {
    "outerWidth": 1920,
    "outerHeight": 1040,
    "innerWidth": 1920,
    "innerHeight": 940,
    "availWidth": 1920,
    "availHeight": 1040,
}

#: Chromium's default restored window on the same desktop.
RESTORED = {
    "outerWidth": 1050,
    "outerHeight": 800,
    "innerWidth": 1050,
    "innerHeight": 700,
    "availWidth": 1920,
    "availHeight": 1040,
}


class FakeCdpSession:
    def __init__(self, page: "FakePage") -> None:
        self._page = page
        self.detached = False

    def send(self, method: str, params: dict[str, Any] | None = None) -> Any:
        self._page.cdp_calls.append((method, params))
        if method == "Browser.getWindowForTarget":
            return {"windowId": 1}
        if method == "Browser.setWindowBounds":
            if self._page.cdp_maximize_fails:
                raise RuntimeError("the window manager refused")
            if self._page.cdp_maximize_works:
                self._page.measurements = MAXIMIZED
        return {}

    def detach(self) -> None:
        self.detached = True


class FakePage:
    """Records the order of everything the recorder asks of it."""

    def __init__(self, context: "FakeContext", measurements: dict[str, int]) -> None:
        self.context = context
        self.measurements = dict(measurements)
        self.url = "about:blank"
        self.events: list[str] = []
        self.cdp_calls: list[tuple[str, dict[str, Any] | None]] = []
        self.cdp_maximize_works = True
        self.cdp_maximize_fails = False
        self.handlers: dict[str, Any] = {}

    def evaluate(self, script: str, *_args: Any) -> Any:
        if "outerWidth" in script:
            self.events.append("measure")
            return dict(self.measurements)
        # The recorder's own screen-observation scripts.
        self.events.append("evaluate")
        return {}

    def goto(self, url: str, **_kwargs: Any) -> None:
        self.events.append(f"goto:{url}")
        self.url = url

    def on(self, event: str, handler: Any) -> None:
        self.handlers[event] = handler

    def title(self) -> str:
        return "Fake"

    def content(self) -> str:
        return "<html></html>"

    def close(self) -> None:
        self.events.append("close")


class FakeContext:
    def __init__(self, browser: "FakeBrowser", kwargs: dict[str, Any]) -> None:
        self.browser = browser
        self.kwargs = kwargs
        self.bindings: list[str] = []
        self.init_scripts: list[str] = []
        self.page: FakePage | None = None

    def expose_binding(self, name: str, _fn: Any) -> None:
        self.bindings.append(name)

    def add_init_script(self, script: str) -> None:
        self.init_scripts.append(script)

    def new_page(self) -> FakePage:
        self.page = FakePage(self, self.browser.measurements)
        self.page.cdp_maximize_works = self.browser.cdp_maximize_works
        self.page.cdp_maximize_fails = self.browser.cdp_maximize_fails
        self.browser.pages.append(self.page)
        return self.page

    def new_cdp_session(self, page: FakePage) -> FakeCdpSession:
        return FakeCdpSession(page)


class FakeBrowser:
    def __init__(self, kwargs: dict[str, Any], owner: "FakeChromium") -> None:
        self.launch_kwargs = kwargs
        self.owner = owner
        self.contexts: list[FakeContext] = []
        self.pages: list[FakePage] = []
        self.measurements = owner.measurements
        self.cdp_maximize_works = owner.cdp_maximize_works
        self.cdp_maximize_fails = owner.cdp_maximize_fails
        self.closed = False

    def new_context(self, **kwargs: Any) -> FakeContext:
        context = FakeContext(self, kwargs)
        self.contexts.append(context)
        return context

    def close(self) -> None:
        self.closed = True


class FakeChromium:
    def __init__(self, owner: "FakePlaywright") -> None:
        self.owner = owner
        self.launches: list[dict[str, Any]] = []

    @property
    def measurements(self) -> dict[str, int]:
        return self.owner.measurements

    @property
    def cdp_maximize_works(self) -> bool:
        return self.owner.cdp_maximize_works

    @property
    def cdp_maximize_fails(self) -> bool:
        return self.owner.cdp_maximize_fails

    def launch(self, **kwargs: Any) -> FakeBrowser:
        self.launches.append(kwargs)
        browser = FakeBrowser(kwargs, self)
        self.owner.browsers.append(browser)
        return browser


class FakePlaywright:
    def __init__(
        self,
        *,
        measurements: dict[str, int] | None = None,
        cdp_maximize_works: bool = True,
        cdp_maximize_fails: bool = False,
    ) -> None:
        self.measurements = dict(measurements or MAXIMIZED)
        self.cdp_maximize_works = cdp_maximize_works
        self.cdp_maximize_fails = cdp_maximize_fails
        self.browsers: list[FakeBrowser] = []
        self.chromium = FakeChromium(self)
        self.stopped = False

    def start(self) -> "FakePlaywright":
        return self

    def stop(self) -> None:
        self.stopped = True


@pytest.fixture
def fake_playwright(monkeypatch: pytest.MonkeyPatch):
    """Patch `sync_playwright` where the recorder imports it, inside `start`."""

    def install(**kwargs: Any) -> FakePlaywright:
        instance = FakePlaywright(**kwargs)
        module = pytest.importorskip("playwright.sync_api")
        monkeypatch.setattr(module, "sync_playwright", lambda: instance)
        return instance

    return install


# --- 1. every launch path asks for a maximized window -----------------------------


def test_the_headed_launch_requests_a_maximized_window() -> None:
    options = launch_options(headless=False)

    assert options["headless"] is False
    assert "--start-maximized" in options["args"]
    assert MAXIMIZE_ARGS == ("--start-maximized",)


def test_the_recorder_passes_the_flag_to_chromium(fake_playwright: Any) -> None:
    """The production path, not just the helper."""
    instance = fake_playwright()
    recorder = Recorder(start_url="https://example.test/", headless=False)

    recorder.start()
    try:
        (launch_kwargs,) = instance.chromium.launches
        assert launch_kwargs["headless"] is False
        assert "--start-maximized" in launch_kwargs["args"]
    finally:
        recorder.close()


def test_the_only_launch_call_goes_through_the_helper() -> None:
    """Future-proofing: a new entry point cannot reintroduce a bare launch.

    The root cause was a hard-coded `launch(headless=self.headless)`. This pins
    by source that every Chromium launch in the application takes its options
    from `app.walkthrough.window`, so the same mistake in a second recorder
    path fails here rather than in an operator's hands.

    **`app/execution/runner/` is excluded, and only that directory.** It holds
    a byte-identical copy of the Phase 2 execution engine (see
    `app/execution/runner/playwright_runner_README.md`), which launches its own
    headless browser at a fixed 1440x900 viewport *by contract* - a test
    executor must render the same way every run, which is the opposite of what
    the recorder needs. Editing it to call `launch_options` would fork it from
    its source, and `tests/test_execution_integration.py` asserts it has not
    forked. The exclusion is one directory deep so a bare launch anywhere else
    under `app/`, including elsewhere in `app/execution/`, still fails here.
    """
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    vendored = root / "app" / "execution" / "runner"
    newline = chr(10)
    offenders: list[str] = []
    for path in (root / "app").rglob("*.py"):
        if path.parent == vendored:
            continue
        source = path.read_text(encoding="utf-8")
        start = 0
        while (found := source.find(".launch(", start)) != -1:
            start = found + 1
            line_start = source.rfind(newline, 0, found) + 1
            if source[line_start:found].lstrip().startswith("#"):
                continue
            # The options may be passed on the following line, so look at the
            # call rather than at the single line it opens on.
            if "launch_options(" not in source[found : found + 200]:
                where = source[:found].count(newline) + 1
                offenders.append(f"{path.relative_to(root).as_posix()}:{where}")

    assert offenders == [], "a Chromium launch bypasses window.launch_options"


# --- 2. the context is not pinned to a fixed viewport -----------------------------


def test_the_headed_context_disables_the_fixed_viewport() -> None:
    """The half that makes the maximized window useful.

    Without it Playwright emulates 1280x720 and the page renders at that size
    however large the window is.
    """
    assert context_options(headless=False) == {"no_viewport": True}


def test_the_recorder_builds_its_context_without_a_viewport(
    fake_playwright: Any,
) -> None:
    instance = fake_playwright()
    recorder = Recorder(start_url="https://example.test/", headless=False)

    recorder.start()
    try:
        (context,) = instance.browsers[0].contexts
        assert context.kwargs == {"no_viewport": True}
        assert "viewport" not in context.kwargs, "no fixed size is reintroduced"
    finally:
        recorder.close()


# --- 3. maximize completes before recording is available --------------------------


def test_the_window_is_maximized_before_navigation(fake_playwright: Any) -> None:
    """The operator must never be handed a window they would have to resize.

    Ordering is the requirement, so it is asserted as an order: the window is
    measured before the first `goto`.
    """
    instance = fake_playwright()
    recorder = Recorder(start_url="https://example.test/", headless=False)

    recorder.start()
    try:
        page = instance.browsers[0].pages[0]
        measured = page.events.index("measure")
        navigated = next(
            index for index, event in enumerate(page.events) if event.startswith("goto:")
        )
        assert measured < navigated, page.events
    finally:
        recorder.close()


def test_the_first_screen_is_observed_after_the_window_is_settled(
    fake_playwright: Any,
) -> None:
    """A screen captured at 1280px would describe a layout nobody saw."""
    instance = fake_playwright()
    recorder = Recorder(start_url="https://example.test/", headless=False)

    recorder.start()
    try:
        page = instance.browsers[0].pages[0]
        assert page.events.index("measure") < page.events.index("evaluate")
        assert recorder.window_state is not None
        assert recorder.window_state.maximized
    finally:
        recorder.close()


def test_the_cdp_fallback_runs_when_the_flag_did_not_take(
    fake_playwright: Any,
) -> None:
    """`--start-maximized` is ignored on some window managers and profiles."""
    instance = fake_playwright(measurements=RESTORED, cdp_maximize_works=True)
    recorder = Recorder(start_url="https://example.test/", headless=False)

    recorder.start()
    try:
        page = instance.browsers[0].pages[0]
        methods = [method for method, _ in page.cdp_calls]
        assert methods == ["Browser.getWindowForTarget", "Browser.setWindowBounds"]
        bounds = page.cdp_calls[1][1]
        assert bounds["bounds"] == {"windowState": "maximized"}
        assert recorder.window_state is not None
        assert recorder.window_state.used_cdp is True
        assert recorder.window_state.maximized
    finally:
        recorder.close()


def test_no_cdp_call_is_made_when_the_flag_worked(fake_playwright: Any) -> None:
    """The flag applies before the window is painted, so there is no resize."""
    instance = fake_playwright(measurements=MAXIMIZED)
    recorder = Recorder(start_url="https://example.test/", headless=False)

    recorder.start()
    try:
        assert instance.browsers[0].pages[0].cdp_calls == []
        assert recorder.window_state is not None
        assert recorder.window_state.used_cdp is False
    finally:
        recorder.close()


# --- 4. every session, not just the first -----------------------------------------


def test_repeated_sessions_apply_the_same_configuration(fake_playwright: Any) -> None:
    """The complaint was "every time". Three sessions, three maximized windows."""
    instance = fake_playwright()

    for _ in range(3):
        recorder = Recorder(start_url="https://example.test/", headless=False)
        recorder.start()
        try:
            assert recorder.window_state is not None
            assert recorder.window_state.maximized
        finally:
            recorder.close()

    assert len(instance.chromium.launches) == 3
    for launch_kwargs in instance.chromium.launches:
        assert "--start-maximized" in launch_kwargs["args"]
    for browser in instance.browsers:
        assert browser.contexts[0].kwargs == {"no_viewport": True}


def test_a_different_site_changes_nothing_about_the_window(
    fake_playwright: Any,
) -> None:
    """Requirement: independent of the website being tested."""
    instance = fake_playwright()

    for url in ("https://a.test/", "https://b.test/deep/path?q=1"):
        recorder = Recorder(start_url=url, headless=False)
        recorder.start()
        try:
            assert recorder.window_state is not None
            assert recorder.window_state.maximized
        finally:
            recorder.close()

    assert {tuple(k["args"]) for k in instance.chromium.launches} == {MAXIMIZE_ARGS}


# --- 5. a failure cannot produce a ready recorder ---------------------------------


def test_a_window_that_cannot_be_maximized_fails_the_recording(
    fake_playwright: Any,
) -> None:
    """Never silently ready in a state the operator would have to fix."""
    instance = fake_playwright(measurements=RESTORED, cdp_maximize_works=False)
    recorder = Recorder(start_url="https://example.test/", headless=False)

    with pytest.raises(RecorderError) as caught:
        recorder.start()

    assert "not maximized" in caught.value.message
    assert caught.value.details["outer"] == [1050, 800]
    assert caught.value.details["available"] == [1920, 1040]
    assert caught.value.details["url"] == "https://example.test/"
    # And the browser was shut down rather than left open.
    assert instance.browsers[0].closed
    assert recorder.window_state is None, "no ready state is recorded"


def test_a_cdp_failure_is_reported_rather_than_swallowed(
    fake_playwright: Any,
) -> None:
    instance = fake_playwright(measurements=RESTORED, cdp_maximize_fails=True)
    recorder = Recorder(start_url="https://example.test/", headless=False)

    with pytest.raises(RecorderError) as caught:
        recorder.start()

    assert "could not maximize" in caught.value.message
    assert caught.value.details["stage"] == "browser_window_api"
    assert instance.browsers[0].closed


def test_the_recorder_never_navigates_when_maximizing_fails(
    fake_playwright: Any,
) -> None:
    """Recording must not begin in an unmaximized window."""
    instance = fake_playwright(measurements=RESTORED, cdp_maximize_works=False)
    recorder = Recorder(start_url="https://example.test/", headless=False)

    with pytest.raises(RecorderError):
        recorder.start()

    page = instance.browsers[0].pages[0]
    assert not any(event.startswith("goto:") for event in page.events)


def test_a_skipped_check_is_not_a_passed_check() -> None:
    """`skipped` must never read as verified."""
    assert WindowState(skipped=True).maximized is False
    assert maximize_window(object(), headless=True).skipped is True


# --- the measurement rule ---------------------------------------------------------


def test_a_restored_window_is_not_mistaken_for_a_maximized_one() -> None:
    assert WindowState(**_state(RESTORED)).maximized is False


def test_a_small_laptop_maximizes_below_the_playwright_default() -> None:
    """Why the rule is not "wider than 1280".

    A 1366x768 laptop maximizes to less than Playwright's own default viewport,
    and a pixel threshold would call that a failure.
    """
    laptop = WindowState(
        outer_width=1366,
        outer_height=728,
        inner_width=1366,
        inner_height=640,
        avail_width=1366,
        avail_height=728,
    )

    assert laptop.maximized is True
    # The usable page area on this maximized laptop is *shorter* than
    # Playwright's own 720px default, which is exactly why the rule compares
    # against the screen rather than against a pixel count.
    assert laptop.inner_height < 720


def test_a_few_pixels_of_border_still_counts_as_maximized() -> None:
    """Window shadow and fractional scaling cost a handful of pixels."""
    state = WindowState(
        outer_width=1920 - MAXIMIZE_SLACK_PX + 1,
        outer_height=1040 - MAXIMIZE_SLACK_PX + 1,
        inner_width=1900,
        inner_height=1000,
        avail_width=1920,
        avail_height=1040,
    )

    assert state.maximized is True


def test_an_unreadable_screen_size_is_not_maximized() -> None:
    """A page that reports nothing must not pass the check by default."""
    assert WindowState(outer_width=1920, outer_height=1040).maximized is False


def test_the_metrics_are_json_safe() -> None:
    import json

    payload = json.loads(json.dumps(WindowState(**_state(MAXIMIZED)).to_metrics()))

    assert payload["maximized"] is True
    assert payload["available"] == [1920, 1040]


def _state(raw: dict[str, int]) -> dict[str, int]:
    return {
        "outer_width": raw["outerWidth"],
        "outer_height": raw["outerHeight"],
        "inner_width": raw["innerWidth"],
        "inner_height": raw["innerHeight"],
        "avail_width": raw["availWidth"],
        "avail_height": raw["availHeight"],
    }


def test_measure_reads_the_window_from_the_page() -> None:
    class Page:
        def evaluate(self, _script: str) -> dict[str, int]:
            return MAXIMIZED

    state = measure_window(Page())

    assert state.outer_width == 1920
    assert state.maximized


# --- 6. headless and the rest of the lifecycle are unchanged ----------------------


def test_headless_keeps_its_launch_options_exactly() -> None:
    """No window to maximize, and the flag means nothing."""
    assert launch_options(headless=True) == {"headless": True}


def test_headless_keeps_the_default_viewport() -> None:
    """Removing it would change the size every existing headless capture uses."""
    assert context_options(headless=True) == {}


def test_a_headless_recording_touches_no_window(fake_playwright: Any) -> None:
    instance = fake_playwright()
    recorder = Recorder(start_url="https://example.test/", headless=True)

    recorder.start()
    try:
        page = instance.browsers[0].pages[0]
        assert page.cdp_calls == []
        assert "measure" not in page.events
        assert recorder.window_state is not None
        assert recorder.window_state.skipped is True
        assert recorder.window_state.maximized is False
    finally:
        recorder.close()


def test_the_observer_and_binding_are_still_installed(fake_playwright: Any) -> None:
    """Capture is what the recorder is for; the window work must not disturb it."""
    instance = fake_playwright()
    recorder = Recorder(start_url="https://example.test/", headless=False)

    recorder.start()
    try:
        context = instance.browsers[0].contexts[0]
        assert context.bindings == ["__walkthroughAction"]
        assert len(context.init_scripts) == 1
        page = instance.browsers[0].pages[0]
        assert "framenavigated" in page.handlers
        assert "console" in page.handlers
    finally:
        recorder.close()


def test_the_first_screen_is_still_recorded(fake_playwright: Any) -> None:
    """Source-segment generation starts from this observation."""
    fake_playwright()
    recorder = Recorder(start_url="https://example.test/", headless=False)

    recorder.start()
    try:
        assert recorder.observations, "the opening screen was not observed"
    finally:
        recorder.close()


def test_close_is_still_idempotent(fake_playwright: Any) -> None:
    instance = fake_playwright()
    recorder = Recorder(start_url="https://example.test/", headless=False)
    recorder.start()

    recorder.close()
    recorder.close()

    assert instance.browsers[0].closed
    assert instance.stopped


def test_the_context_manager_still_works(fake_playwright: Any) -> None:
    instance = fake_playwright()

    with Recorder(start_url="https://example.test/", headless=False) as recorder:
        assert recorder.window_state is not None
        assert recorder.window_state.maximized

    assert instance.browsers[0].closed


def test_no_maximize_flag_leaks_into_a_personal_chrome_profile() -> None:
    """Only the dedicated recorder window is affected.

    `launch` starts a fresh Chromium with its own temporary profile; nothing
    here attaches to an existing browser or names a user profile directory, so
    an operator's own Chrome window is untouched.
    """
    options = launch_options(headless=False)

    assert set(options) == {"headless", "args"}
    joined = " ".join(options["args"])
    for forbidden in ("--user-data-dir", "--remote-debugging-port", "--profile-directory"):
        assert forbidden not in joined
