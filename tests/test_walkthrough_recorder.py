"""Recorder and CLI tests — no browser required.

Playwright is an optional dependency and no browser is installed in CI, so the
recorder is driven through a fake page: `Recorder.observe_screen`, `poll` and
`_on_action` are the whole observation surface, and each takes plain data. That
covers ordering, screen/action/navigation shapes, `screen_key` reuse,
serialization and privacy without launching anything.

`start()` — the only part that genuinely needs Playwright — is exercised only
for its error path when the package is absent.
"""

import json
import threading
from pathlib import Path
from typing import Any

import pytest

from app.ingestion.walkthrough import (
    WALKTHROUGH_SUFFIX,
    ActionObservation,
    NavigationObservation,
    ScreenObservation,
    WalkthroughCapture,
)
from app.walkthrough.record import (
    EXIT_FAILED,
    EXIT_OK,
    EXIT_USAGE,
    FINAL_PUMP_MS,
    build_parser,
    main,
    validate_out,
    validate_url,
)
from app.walkthrough.recorder import (
    DEFAULT_PUMP_MS,
    MAX_CAPTURED_TEXT_CHARS,
    Recorder,
    RecorderError,
)

LOGIN_URL = "https://shop.test/login"
DASHBOARD_URL = "https://shop.test/dashboard"

LOGIN_PAGE: dict[str, Any] = {
    "title": "Sign in",
    "headings": ["Sign in", "   "],
    "controls": [
        {"role": "textbox", "name": "Email", "input_type": "email", "required": True},
        {"role": "textbox", "name": "Password", "input_type": "password", "required": True},
        {"role": "button", "name": "Log in", "input_type": None, "required": None},
        {"role": "textbox", "name": "", "input_type": "text", "required": None},
    ],
    "links": [{"name": "Forgot password", "href": "/reset"}, {"name": "", "href": "/x"}],
    "text": "Sign in to your account to continue.",
}

DASHBOARD_PAGE: dict[str, Any] = {
    "title": "Dashboard",
    "headings": ["Your account"],
    "controls": [{"role": "button", "name": "Log out", "input_type": None, "required": None}],
    "links": [],
    "text": "Your account information.",
}


#: What `app.walkthrough.window` reads to confirm the recorder's window is
#: maximized. A plain 1920x1080 desktop with the window filling it, so the
#: headed `start()` these fakes drive needs no CDP fallback and no test here has
#: to know the window exists.
MAXIMIZED_WINDOW: dict[str, int] = {
    "outerWidth": 1920,
    "outerHeight": 1040,
    "innerWidth": 1920,
    "innerHeight": 940,
    "availWidth": 1920,
    "availHeight": 1040,
}


class FakePage:
    """Stands in for a Playwright page. Returns what the test scripted.

    `calls` records the order of `evaluate` and `wait_for_timeout`, which is how
    the tests check that pumping really is interleaved with polling — the thing
    whose absence lost every observation in the first real recording.
    """

    def __init__(self, url: str, described: dict[str, Any]) -> None:
        self.url = url
        self.described = described
        self.evaluations = 0
        self.pumps: list[int] = []
        self.handlers: dict[str, Any] = {}
        self.calls: list[str] = []
        self.fail = False

    def evaluate(self, _script: str) -> dict[str, Any]:
        # The window measurement is answered *before* the bookkeeping below, so
        # `calls` and `evaluations` still count only screen observations - every
        # existing assertion about pumping and polling order depends on that.
        if "outerWidth" in _script:
            return MAXIMIZED_WINDOW
        self.calls.append("evaluate")
        self.evaluations += 1
        if self.fail:
            raise RuntimeError("execution context was destroyed")
        return self.described

    def wait_for_timeout(self, ms: int) -> None:
        self.calls.append("pump")
        self.pumps.append(ms)

    def on(self, event: str, handler: Any) -> None:
        self.handlers[event] = handler


def recorder_at(url: str = LOGIN_URL, described: dict[str, Any] | None = None) -> Recorder:
    """A recorder wired to a fake page, as `start()` would leave it."""
    recorder = Recorder(start_url=url)
    recorder._page = FakePage(url, described if described is not None else LOGIN_PAGE)  # type: ignore[assignment]
    recorder._last_url = url
    return recorder


def walk_through_login() -> Recorder:
    """The canonical recording: screen, two fills, a click, a navigation, a screen."""
    recorder = recorder_at()
    recorder.observe_screen()
    recorder._on_action({"action": "change", "role": "textbox", "name": "Email"})
    recorder._on_action({"action": "change", "role": "textbox", "name": "Password"})
    recorder._on_action(
        {"action": "click", "role": "button", "name": "Log in", "selector": "button"}
    )
    page: FakePage = recorder._page  # type: ignore[assignment]
    page.url = DASHBOARD_URL
    page.described = DASHBOARD_PAGE
    recorder.poll()
    return recorder


def stopped() -> threading.Event:
    """A stop signal that is already set, so the loop body never runs."""
    event = threading.Event()
    event.set()
    return event


class StopAfter(threading.Event):
    """Reports "keep going" for `cycles` checks, then stops.

    Lets a test watch the recording loop actually iterate, which is what the
    original once-at-the-end flow could never do.
    """

    def __init__(self, cycles: int) -> None:
        super().__init__()
        self.remaining = cycles

    def is_set(self) -> bool:  # type: ignore[override]
        if self.remaining > 0:
            self.remaining -= 1
            return False
        return True


# --- 1. screen observations ----------------------------------------------------


def test_a_screen_records_its_structure() -> None:
    recorder = recorder_at()
    observation = recorder.observe_screen()

    assert isinstance(observation, ScreenObservation)
    assert observation.index == 0
    assert observation.url == LOGIN_URL
    assert observation.screen_key == "login"
    assert observation.title == "Sign in"
    assert observation.headings == ["Sign in"], "blank headings are dropped"
    assert [c.name for c in observation.controls] == ["Email", "Password", "Log in"]
    assert observation.controls[1].input_type == "password"
    assert observation.controls[1].required is True
    assert observation.controls[2].required is None, "not required is null, not False"
    assert [link.name for link in observation.links] == ["Forgot password"]


def test_an_unnamed_control_is_skipped() -> None:
    """A control nobody can name is not something a flow can reference."""
    assert len(recorder_at().observe_screen().controls) == 3


def test_visible_text_is_captured_and_bounded() -> None:
    page = dict(LOGIN_PAGE, text="word " * 5000)
    observation = recorder_at(described=page).observe_screen()
    assert observation.text is not None
    assert len(observation.text) <= MAX_CAPTURED_TEXT_CHARS


def test_a_page_that_cannot_be_read_is_skipped_not_fatal() -> None:
    recorder = recorder_at()
    recorder._page.fail = True  # type: ignore[union-attr]
    assert recorder.observe_screen() is None
    assert recorder.observations == []


def test_observing_with_no_page_is_a_no_op() -> None:
    assert Recorder(start_url=LOGIN_URL).observe_screen() is None


# --- 2. action observations ----------------------------------------------------


def test_a_click_is_recorded_against_its_screen() -> None:
    recorder = recorder_at()
    recorder._on_action({"action": "click", "role": "button", "name": "Log in"})

    action = recorder.observations[0]
    assert isinstance(action, ActionObservation)
    assert action.action == "click"
    assert action.target.role == "button"
    assert action.target.name == "Log in"
    assert action.screen_key == "login"
    assert action.url == LOGIN_URL


def test_a_change_event_becomes_a_fill() -> None:
    recorder = recorder_at()
    recorder._on_action({"action": "change", "role": "textbox", "name": "Password"})
    assert recorder.observations[0].action == "fill"


def test_a_submit_is_recorded() -> None:
    recorder = recorder_at()
    recorder._on_action({"action": "submit", "role": "form", "name": "Sign in form"})
    assert recorder.observations[0].action == "submit"


@pytest.mark.parametrize(
    "payload",
    [
        {"action": "scroll", "role": "button", "name": "Log in"},
        {"action": "click", "role": "button", "name": "   "},
        {"action": "click", "role": "button"},
        {"role": "button", "name": "Log in"},
        "not a dict",
        None,
    ],
    ids=["unknown-verb", "blank-name", "no-name", "no-verb", "not-a-dict", "none"],
)
def test_an_unusable_action_report_is_ignored(payload: Any) -> None:
    """The page can report anything; only well-formed actions are recorded."""
    recorder = recorder_at()
    recorder._on_action(payload)
    assert recorder.observations == []


def test_a_missing_role_is_discarded_without_failing() -> None:
    """A report that cannot say what it happened to is not evidence.

    The role used to fall back to `"element"` and be recorded. That is
    `roleOf`'s "I do not know what this is" answer, and since the observer only
    reports genuinely interactive targets, a report arriving without a role is
    malformed rather than merely unlabelled. Recording it would oblige the model
    to declare an action for a target nobody can identify, so it is discarded —
    still without failing, which is what this has always guarded. See
    `tests/test_walkthrough_interaction_fidelity.py` for the full junk-target
    rules.
    """
    recorder = recorder_at()
    recorder._on_action({"action": "click", "name": "Something"})
    assert recorder.observations == []


# --- 3. navigation observations ------------------------------------------------


def test_a_url_change_records_a_navigation_and_the_new_screen() -> None:
    recorder = walk_through_login()
    kinds = [o.kind for o in recorder.observations]
    assert kinds == ["screen", "action", "action", "action", "navigation", "screen"]

    navigation = recorder.observations[4]
    assert isinstance(navigation, NavigationObservation)
    assert navigation.from_url == LOGIN_URL
    assert navigation.to_url == DASHBOARD_URL
    assert navigation.from_screen_key == "login"
    assert navigation.to_screen_key == "dashboard"
    assert navigation.trigger_index == 3, "the click that caused it"


def test_a_navigation_with_no_preceding_action_has_no_trigger() -> None:
    """A redirect nobody clicked must not be attributed to an action."""
    recorder = recorder_at()
    recorder.observe_screen()
    recorder._page.url = DASHBOARD_URL  # type: ignore[union-attr]
    recorder._page.described = DASHBOARD_PAGE  # type: ignore[union-attr]
    recorder.poll()
    assert recorder.observations[1].trigger_index is None


def test_a_trigger_is_not_reused_by_a_later_navigation() -> None:
    recorder = walk_through_login()
    recorder._page.url = "https://shop.test/settings"  # type: ignore[union-attr]
    recorder.poll()
    second = [o for o in recorder.observations if o.kind == "navigation"][1]
    assert second.trigger_index is None


def test_polling_without_a_change_records_nothing() -> None:
    recorder = recorder_at()
    recorder.observe_screen()
    before = len(recorder.observations)
    recorder.poll()
    recorder.poll()
    assert len(recorder.observations) == before


def test_a_query_string_change_is_not_a_new_screen_identity() -> None:
    """`?tab=2` is the same screen, so the key must not change."""
    recorder = recorder_at(url="https://shop.test/orders?tab=1")
    recorder.observe_screen()
    recorder._page.url = "https://shop.test/orders?tab=2"  # type: ignore[union-attr]
    recorder.poll()

    navigation = recorder.observations[1]
    assert navigation.from_screen_key == navigation.to_screen_key == "orders"


def test_revisiting_a_screen_reuses_its_key() -> None:
    recorder = walk_through_login()
    recorder._page.url = LOGIN_URL  # type: ignore[union-attr]
    recorder._page.described = LOGIN_PAGE  # type: ignore[union-attr]
    recorder.poll()

    keys = [o.screen_key for o in recorder.observations if o.kind == "screen"]
    assert keys == ["login", "dashboard", "login"], "the same route, the same identity"


def test_a_record_id_in_the_path_does_not_fork_the_screen_identity() -> None:
    recorder = recorder_at(url="https://shop.test/orders/123")
    recorder.observe_screen()
    recorder._page.url = "https://shop.test/orders/456"  # type: ignore[union-attr]
    recorder.poll()

    navigation = recorder.observations[1]
    assert navigation.from_screen_key == navigation.to_screen_key == "orders/{id}"


# --- 4. ordering and serialization ---------------------------------------------


def test_observation_indexes_are_contiguous_and_ordered() -> None:
    recorder = walk_through_login()
    assert [o.index for o in recorder.observations] == list(range(len(recorder.observations)))


def test_the_capture_validates_and_is_versioned() -> None:
    capture = walk_through_login().capture()
    assert isinstance(capture, WalkthroughCapture)
    assert capture.capture_version == 1
    assert capture.start_url == LOGIN_URL
    assert capture.metadata["recorder"] == "playwright-chromium"
    assert capture.counts() == {"screen": 2, "action": 3, "navigation": 1}


def test_an_empty_recording_is_never_written(tmp_path: Path) -> None:
    recorder = recorder_at()
    with pytest.raises(RecorderError, match="nothing was observed"):
        recorder.write(tmp_path / "empty.walkthrough.json")
    assert list(tmp_path.iterdir()) == []


def test_the_written_file_round_trips_through_the_contract(tmp_path: Path) -> None:
    path = walk_through_login().write(tmp_path / "login.walkthrough.json")
    reloaded = WalkthroughCapture.model_validate(json.loads(path.read_text(encoding="utf-8")))
    assert [o.kind for o in reloaded.observations] == [
        "screen",
        "action",
        "action",
        "action",
        "navigation",
        "screen",
    ]


def test_the_written_file_is_readable_utf8(tmp_path: Path) -> None:
    """Non-ASCII page text must survive, unescaped."""
    page = dict(LOGIN_PAGE, title="உள்நுழைவு", text="வணக்கம்")
    recorder = recorder_at(described=page)
    recorder.observe_screen()
    path = recorder.write(tmp_path / "tamil.walkthrough.json")
    assert "உள்நுழைவு" in path.read_text(encoding="utf-8")


def test_writing_creates_the_parent_directory(tmp_path: Path) -> None:
    path = walk_through_login().write(tmp_path / "nested" / "dir" / "login.walkthrough.json")
    assert path.exists()


def test_serialization_is_deterministic(tmp_path: Path) -> None:
    first = walk_through_login().write(tmp_path / "a.walkthrough.json").read_text(encoding="utf-8")
    second = walk_through_login().write(tmp_path / "b.walkthrough.json").read_text(encoding="utf-8")
    assert first == second


# --- 5. privacy ----------------------------------------------------------------


def test_a_reported_value_is_never_recorded() -> None:
    """The observer script does not send one, and the contract has no field."""
    recorder = recorder_at()
    recorder._on_action(
        {"action": "change", "role": "textbox", "name": "Password", "value": "hunter2"}
    )
    action = recorder.observations[0]
    assert action.target.name == "Password"
    assert "hunter2" not in action.model_dump_json()
    assert not hasattr(action.target, "value")


def test_no_secret_reaches_the_written_capture(tmp_path: Path) -> None:
    recorder = recorder_at()
    recorder.observe_screen()
    recorder._on_action(
        {
            "action": "change",
            "role": "textbox",
            "name": "Password",
            "value": "hunter2",
            "cookies": "session=abc",
        }
    )
    body = recorder.write(tmp_path / "x.walkthrough.json").read_text(encoding="utf-8")
    for secret in ("hunter2", "session=abc", "cookie", "token"):
        assert secret not in body.lower()


def test_the_observer_script_never_reads_a_value() -> None:
    """Read the injected source directly: it must not touch `.value` on inputs."""
    from app.walkthrough import recorder as module

    script = module._OBSERVER_SCRIPT
    assert "__walkthroughAction" in script
    assert "document.cookie" not in script
    assert "localStorage" not in script
    assert "sessionStorage" not in script
    # `value` is read only after the element's *type* is confirmed to be a
    # button, so it can never pick up what somebody typed into a field. The
    # check lives in `nameFromValue`, which both injected scripts share.
    assert "if ((el.tagName || '').toLowerCase() !== 'input') return '';" in script
    assert "if (['submit', 'button', 'reset'].includes(type)) return el.value || '';" in script
    assert "e.target.value" not in script


def test_the_screen_script_captures_no_storage_or_cookies() -> None:
    from app.walkthrough import recorder as module

    script = module._SCREEN_SCRIPT
    assert "document.cookie" not in script
    assert "localStorage" not in script
    assert "sessionStorage" not in script
    # Hidden inputs are skipped: they commonly carry CSRF tokens and are not
    # something a user can see or act on.
    assert "hidden" in script
    # `value` is read only for a button's label, through the shared guard.
    assert "if (['submit', 'button', 'reset'].includes(type)) return el.value || '';" in script
    # The name a control is described under is the accessible name a browser
    # computes, never the element's text: see `_ACCESSIBLE_NAME_SCRIPT`.
    assert "let name = accessibleName(el);" in script
    assert "const name = accessibleName(el);" in script
    # Headings are page text and are still read as text; a *control's* name is
    # not, which is the distinction this guard keeps.
    assert "name = clean(el.textContent)" not in script


# --- 6. the CLI ----------------------------------------------------------------


def test_the_parser_requires_a_url_and_an_output_path() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args([])
    with pytest.raises(SystemExit):
        parser.parse_args(["--url", LOGIN_URL])


def test_the_parser_accepts_the_documented_invocation() -> None:
    args = build_parser().parse_args(["--url", LOGIN_URL, "--out", "login.walkthrough.json"])
    assert args.url == LOGIN_URL
    assert args.out == "login.walkthrough.json"
    assert args.headless is False


@pytest.mark.parametrize("url", ["https://a.test/login", "http://localhost:8000/login"])
def test_valid_urls_are_accepted(url: str) -> None:
    assert validate_url(url) == url


@pytest.mark.parametrize(
    ("url", "match"),
    [
        ("", "must not be empty"),
        ("   ", "must not be empty"),
        ("ftp://a.test", "must start with"),
        ("file:///etc/passwd", "must start with"),
        ("/just/a/path", "must start with"),
        ("https://", "no host"),
    ],
)
def test_invalid_urls_are_rejected(url: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        validate_url(url)


def test_an_output_directory_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="is a directory"):
        validate_out(str(tmp_path))


def test_an_empty_output_path_is_rejected() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        validate_out("  ")


def test_a_bad_url_exits_with_a_usage_code_and_launches_nothing(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = main(["--url", "ftp://nope", "--out", "a.walkthrough.json"], stop=stopped())
    assert code == EXIT_USAGE
    assert "must start with" in capsys.readouterr().err


def test_a_missing_browser_package_exits_with_a_readable_message(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The only `start()` path testable without Playwright installed."""
    from app.walkthrough import recorder as module

    def no_playwright(self: Recorder) -> None:
        raise RecorderError(
            "playwright is required to record a walkthrough. Install it with "
            '`pip install -e ".[walkthrough]"` and then '
            "`python -m playwright install chromium`."
        )

    monkeypatch.setattr(module.Recorder, "start", no_playwright)
    code = main(["--url", LOGIN_URL, "--out", str(tmp_path / "a.walkthrough.json")], stop=stopped())
    assert code == EXIT_FAILED
    err = capsys.readouterr().err
    assert "playwright install chromium" in err


def test_a_successful_run_writes_the_capture_and_reports_counts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from app.walkthrough import recorder as module

    def fake_start(self: Recorder) -> None:
        self._page = FakePage(LOGIN_URL, LOGIN_PAGE)  # type: ignore[assignment]
        self._last_url = LOGIN_URL
        self.observe_screen()
        self._on_action({"action": "click", "role": "button", "name": "Log in"})

    monkeypatch.setattr(module.Recorder, "start", fake_start)
    monkeypatch.setattr(module.Recorder, "close", lambda self: None)

    out = tmp_path / "login.walkthrough.json"
    code = main(["--url", LOGIN_URL, "--out", str(out)], stop=stopped())

    assert code == EXIT_OK
    assert out.exists()
    printed = capsys.readouterr().out
    assert "1 screens, 1 actions, 0 navigations" in printed
    assert "POST /demo/ingest/file" in printed
    WalkthroughCapture.model_validate(json.loads(out.read_text(encoding="utf-8")))


def test_an_unconventional_filename_warns_but_succeeds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from app.walkthrough import recorder as module

    def fake_start(self: Recorder) -> None:
        self._page = FakePage(LOGIN_URL, LOGIN_PAGE)  # type: ignore[assignment]
        self._last_url = LOGIN_URL
        self.observe_screen()

    monkeypatch.setattr(module.Recorder, "start", fake_start)
    monkeypatch.setattr(module.Recorder, "close", lambda self: None)

    code = main(["--url", LOGIN_URL, "--out", str(tmp_path / "capture.json")], stop=stopped())
    assert code == EXIT_OK
    assert WALKTHROUGH_SUFFIX in capsys.readouterr().err


def test_an_empty_recording_exits_failed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from app.walkthrough import recorder as module

    monkeypatch.setattr(module.Recorder, "start", lambda self: None)
    monkeypatch.setattr(module.Recorder, "close", lambda self: None)

    out = tmp_path / "empty.walkthrough.json"
    code = main(["--url", LOGIN_URL, "--out", str(out)], stop=stopped())
    assert code == EXIT_FAILED
    assert "nothing was observed" in capsys.readouterr().err
    assert not out.exists()


# --- 7. Playwright stays optional ----------------------------------------------


def test_importing_the_package_loads_no_browser_automation() -> None:
    import subprocess
    import sys

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, app.walkthrough, app.walkthrough.record;"
                "print('playwright' in sys.modules)"
            ),
        ],
        cwd=Path(__file__).resolve().parent.parent,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False"


def test_ingestion_never_imports_the_recorder() -> None:
    import subprocess
    import sys

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, app.ingestion.adapters.walkthrough;"
                "print('app.walkthrough.recorder' in sys.modules,"
                " 'playwright' in sys.modules)"
            ),
        ],
        cwd=Path(__file__).resolve().parent.parent,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False False"


# --- 8. the bug the fake-page tests used to miss --------------------------------
#
# The first real recording produced a capture with only the opening screen. Two
# causes: `input()` blocked the main thread, so Playwright never dispatched the
# exposed-binding calls the observer was making; and `poll()` ran once, after the
# walkthrough, so a round trip that ended where it started recorded no navigation
# at all. Every test below fails against that version.


class FakeContext:
    """Records the order of setup calls, so installation order is checkable."""

    def __init__(self, page: FakePage) -> None:
        self.page = page
        self.calls: list[str] = []
        self.bindings: dict[str, Any] = {}
        self.init_scripts: list[str] = []

    def expose_binding(self, name: str, callback: Any) -> None:
        self.calls.append("expose_binding")
        self.bindings[name] = callback

    def add_init_script(self, script: str) -> None:
        self.calls.append("add_init_script")
        self.init_scripts.append(script)

    def new_page(self) -> FakePage:
        self.calls.append("new_page")
        return self.page


class FakeBrowser:
    def __init__(self, context: FakeContext) -> None:
        self.context = context

    def new_context(self, **kwargs: Any) -> FakeContext:
        # `**kwargs` because the recorder now passes the window options from
        # `app.walkthrough.window`; the real `new_context` has always taken
        # them. Recorded so a test can assert them.
        self.context_kwargs = kwargs
        return self.context

    def close(self) -> None:
        pass


class FakeChromium:
    def __init__(self, browser: FakeBrowser) -> None:
        self.browser = browser
        self.launched: list[bool] = []

    def launch(self, headless: bool = False, **kwargs: Any) -> FakeBrowser:
        # Same reason as `new_context` above: the recorder passes
        # `--start-maximized` for a headed run.
        self.launched.append(headless)
        self.launch_kwargs = kwargs
        return self.browser


class FakePlaywright:
    def __init__(self, chromium: FakeChromium) -> None:
        self.chromium = chromium

    def stop(self) -> None:
        pass


class GotoPage(FakePage):
    """A fake page that also answers `goto`, so `start()` can run unmodified."""

    def __init__(self, url: str, described: dict[str, Any]) -> None:
        super().__init__(url, described)
        self.goto_calls: list[str] = []

    def goto(self, url: str, wait_until: str | None = None) -> None:
        self.goto_calls.append(url)
        self.url = url


def started_recorder(monkeypatch: pytest.MonkeyPatch) -> tuple[Recorder, FakeContext, GotoPage]:
    """Run the real `Recorder.start()` against a fake Playwright stack.

    Nothing is launched and no browser is needed, but every line of `start()`
    runs — which is where the installation order and the event wiring live.
    """
    from app.walkthrough import recorder as module

    page = GotoPage(LOGIN_URL, LOGIN_PAGE)
    context = FakeContext(page)
    playwright = FakePlaywright(FakeChromium(FakeBrowser(context)))

    monkeypatch.setattr(
        module,
        "sync_playwright",
        lambda: type("H", (), {"start": lambda _s: playwright})(),
        raising=False,
    )
    # `start()` imports the symbol locally, so patch where it looks it up.
    import sys
    import types as pytypes

    fake_module = pytypes.ModuleType("playwright.sync_api")
    fake_module.sync_playwright = lambda: type("H", (), {"start": lambda _s: playwright})()  # type: ignore[attr-defined]
    fake_pkg = pytypes.ModuleType("playwright")
    monkeypatch.setitem(sys.modules, "playwright", fake_pkg)
    monkeypatch.setitem(sys.modules, "playwright.sync_api", fake_module)

    recorder = Recorder(start_url=LOGIN_URL)
    recorder.start()
    return recorder, context, page


# 1. the observer must be installed before the page exists


def test_the_binding_and_init_script_are_installed_before_the_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An init script added after `new_page` would miss the first document."""
    _recorder, context, page = started_recorder(monkeypatch)

    assert context.calls.index("expose_binding") < context.calls.index("new_page")
    assert context.calls.index("add_init_script") < context.calls.index("new_page")
    assert "__walkthroughAction" in context.bindings
    assert page.goto_calls == [LOGIN_URL], "and the page is opened after all of it"


def test_the_binding_reaches_the_recorder(monkeypatch: pytest.MonkeyPatch) -> None:
    """Calling the exposed binding must append an observation."""
    recorder, context, _page = started_recorder(monkeypatch)
    before = len(recorder.observations)

    context.bindings["__walkthroughAction"](
        None, {"action": "click", "role": "button", "name": "Log in"}
    )
    assert len(recorder.observations) == before + 1
    assert recorder.observations[-1].kind == "action"


def test_navigation_and_console_handlers_are_registered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _recorder, _context, page = started_recorder(monkeypatch)
    assert "framenavigated" in page.handlers
    assert "console" in page.handlers


# 2, 3, 4. the recording loop polls repeatedly, pumps between polls, and
#          performs a final pass after the stop is requested


def test_the_recording_loop_polls_more_than_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The original flow polled exactly once, after the walkthrough."""
    from app.walkthrough import recorder as module

    polls: list[int] = []
    page = FakePage(LOGIN_URL, LOGIN_PAGE)

    def fake_start(self: Recorder) -> None:
        self._page = page  # type: ignore[assignment]
        self._last_url = LOGIN_URL
        self.observe_screen()

    monkeypatch.setattr(module.Recorder, "start", fake_start)
    monkeypatch.setattr(module.Recorder, "close", lambda self: None)
    original_poll = module.Recorder.poll
    monkeypatch.setattr(
        module.Recorder,
        "poll",
        lambda self: (polls.append(1), original_poll(self))[1],
    )

    code = main(
        ["--url", LOGIN_URL, "--out", str(tmp_path / "a.walkthrough.json")],
        stop=StopAfter(3),
    )
    assert code == EXIT_OK
    assert len(polls) >= 4, f"three loop passes plus the final poll, got {len(polls)}"


def test_pumping_is_interleaved_with_polling(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Without a pump between polls, Playwright delivers nothing."""
    from app.walkthrough import recorder as module

    page = FakePage(LOGIN_URL, LOGIN_PAGE)

    def fake_start(self: Recorder) -> None:
        self._page = page  # type: ignore[assignment]
        self._last_url = LOGIN_URL

    monkeypatch.setattr(module.Recorder, "start", fake_start)
    monkeypatch.setattr(module.Recorder, "close", lambda self: None)
    # Nothing to observe, so `evaluate` never runs and `calls` is pumps only.
    page.described = {"title": "Sign in", "headings": [], "controls": [], "links": [], "text": ""}

    main(["--url", LOGIN_URL, "--out", str(tmp_path / "a.walkthrough.json")], stop=StopAfter(3))

    assert page.pumps[:3] == [DEFAULT_PUMP_MS] * 3, "one pump per loop pass"
    assert page.pumps[-1] == FINAL_PUMP_MS, "and a longer final pump"


def test_a_final_poll_and_pump_run_after_the_stop_is_requested(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A transition made just before Enter must still be captured."""
    from app.walkthrough import recorder as module

    page = FakePage(LOGIN_URL, LOGIN_PAGE)

    def fake_start(self: Recorder) -> None:
        self._page = page  # type: ignore[assignment]
        self._last_url = LOGIN_URL
        self.observe_screen()
        # The operator navigates, then immediately presses Enter.
        page.url = DASHBOARD_URL
        page.described = DASHBOARD_PAGE

    monkeypatch.setattr(module.Recorder, "start", fake_start)
    monkeypatch.setattr(module.Recorder, "close", lambda self: None)

    out = tmp_path / "a.walkthrough.json"
    assert main(["--url", LOGIN_URL, "--out", str(out)], stop=stopped()) == EXIT_OK

    capture = WalkthroughCapture.model_validate(json.loads(out.read_text(encoding="utf-8")))
    kinds = [o.kind for o in capture.observations]
    assert "navigation" in kinds, "the loop body never ran, so only the final pass could catch it"
    assert page.pumps == [FINAL_PUMP_MS]


# 5. an action is attributed to the screen it happened on


def test_an_action_on_the_dashboard_is_attributed_to_the_dashboard() -> None:
    """Previously `_last_url` only advanced in `poll`, so this said "login"."""
    recorder = recorder_at()
    recorder.observe_screen()

    # The page moved but no poll has run yet — exactly the stale window.
    recorder._page.url = DASHBOARD_URL  # type: ignore[union-attr]
    recorder._on_action({"action": "click", "role": "button", "name": "Log out"})

    action = recorder.observations[-1]
    assert action.url == DASHBOARD_URL
    assert action.screen_key == "dashboard", "not the login screen it was on before"


def test_an_action_falls_back_to_the_last_known_url_without_a_page() -> None:
    recorder = Recorder(start_url=LOGIN_URL)
    recorder._on_action({"action": "click", "role": "button", "name": "Log in"})
    assert recorder.observations[0].url == LOGIN_URL


# 6. a round trip records both navigations


def test_navigating_away_and_back_records_two_navigations() -> None:
    """The reported symptom: a round trip ending where it started recorded none."""
    recorder = recorder_at()
    recorder.observe_screen()

    recorder._page.url = DASHBOARD_URL  # type: ignore[union-attr]
    recorder._page.described = DASHBOARD_PAGE  # type: ignore[union-attr]
    recorder.poll()

    recorder._page.url = LOGIN_URL  # type: ignore[union-attr]
    recorder._page.described = LOGIN_PAGE  # type: ignore[union-attr]
    recorder.poll()

    navigations = [o for o in recorder.observations if o.kind == "navigation"]
    assert len(navigations) == 2
    assert navigations[0].to_screen_key == "dashboard"
    assert navigations[1].to_screen_key == "login"
    assert [o.kind for o in recorder.observations] == [
        "screen",
        "navigation",
        "screen",
        "navigation",
        "screen",
    ]


def test_the_framenavigated_event_records_a_navigation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The event-driven path, independent of polling."""
    recorder, _context, page = started_recorder(monkeypatch)
    before = len(recorder.observations)

    frame = type("F", (), {"url": DASHBOARD_URL, "parent_frame": None})()
    page.handlers["framenavigated"](frame)

    assert len(recorder.observations) == before + 1
    assert recorder.observations[-1].kind == "navigation"
    assert recorder.observations[-1].to_url == DASHBOARD_URL


def test_an_iframe_navigation_is_not_a_screen_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder, _context, page = started_recorder(monkeypatch)
    before = len(recorder.observations)

    parent = type("F", (), {"url": LOGIN_URL, "parent_frame": None})()
    child = type("F", (), {"url": "https://ads.test/banner", "parent_frame": parent})()
    page.handlers["framenavigated"](child)

    assert len(recorder.observations) == before


def test_the_event_and_the_poll_do_not_double_record(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Whichever notices first wins; the other is a no-op."""
    recorder, _context, page = started_recorder(monkeypatch)

    page.url = DASHBOARD_URL
    page.described = DASHBOARD_PAGE
    frame = type("F", (), {"url": DASHBOARD_URL, "parent_frame": None})()
    page.handlers["framenavigated"](frame)
    recorder.poll()
    recorder.poll()

    navigations = [o for o in recorder.observations if o.kind == "navigation"]
    assert len(navigations) == 1
    screens = [o for o in recorder.observations if o.kind == "screen"]
    assert len(screens) == 2, "the new screen is described exactly once"


# 7. a full round trip produces more than the opening screen


def test_a_round_trip_capture_contains_the_whole_walkthrough(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """End to end against fake events: the exact walkthrough that returned one
    observation now returns the lot."""
    from app.walkthrough import recorder as module

    page = FakePage(LOGIN_URL, LOGIN_PAGE)
    script: list[Any] = []

    def fake_start(self: Recorder) -> None:
        self._page = page  # type: ignore[assignment]
        self._last_url = LOGIN_URL
        self.observe_screen()
        # What the browser would deliver, one item per pump.
        script.extend(
            [
                {"action": "change", "role": "textbox", "name": "Email"},
                {"action": "change", "role": "textbox", "name": "Password"},
                {"action": "click", "role": "button", "name": "Log in"},
                ("navigate", DASHBOARD_URL, DASHBOARD_PAGE),
                {"action": "click", "role": "button", "name": "Log out"},
                ("navigate", LOGIN_URL, LOGIN_PAGE),
            ]
        )

    def fake_pump(self: Recorder, ms: int = DEFAULT_PUMP_MS) -> None:
        """Deliver one scripted item, as a real pump delivers queued messages."""
        if not script:
            return
        item = script.pop(0)
        if isinstance(item, tuple):
            _kind, url, described = item
            page.url = url
            page.described = described
        else:
            self._on_action(item)

    monkeypatch.setattr(module.Recorder, "start", fake_start)
    monkeypatch.setattr(module.Recorder, "pump", fake_pump)
    monkeypatch.setattr(module.Recorder, "close", lambda self: None)

    out = tmp_path / "round-trip.walkthrough.json"
    code = main(["--url", LOGIN_URL, "--out", str(out)], stop=StopAfter(8))
    assert code == EXIT_OK

    capture = WalkthroughCapture.model_validate(json.loads(out.read_text(encoding="utf-8")))
    counts = capture.counts()
    assert len(capture.observations) > 1, "the reported bug produced exactly one"
    assert counts["action"] == 4, "two fills and two clicks"
    assert counts["navigation"] == 2, "there and back"
    assert counts["screen"] == 3, "login, dashboard, login again"

    # Ordering is still contiguous and the transitions are linked to their clicks.
    assert [o.index for o in capture.observations] == list(range(len(capture.observations)))
    navigations = [o for o in capture.observations if o.kind == "navigation"]
    assert navigations[0].trigger_index is not None, "the Log in click"
    assert navigations[1].trigger_index is not None, "the Log out click"


# 8. a failing binding is visible, and says nothing sensitive


def test_the_observer_warns_when_a_report_cannot_be_delivered() -> None:
    from app.walkthrough import recorder as module

    script = module._OBSERVER_SCRIPT
    assert "walkthrough recorder: an observation could not be delivered" in script
    assert "typeof window.__walkthroughAction !== 'function'" in script
    assert "delivered.catch(warn)" in script, "an async rejection is surfaced too"


def test_the_observer_warning_carries_no_payload() -> None:
    """The report is the one place a control's contents could leak."""
    from app.walkthrough import recorder as module

    script = module._OBSERVER_SCRIPT
    warn_body = script.split("const warn = () => {")[1].split("};")[0]
    for leak in ("payload", "value", "name", "JSON.stringify", "el."):
        assert leak not in warn_body


def test_a_console_warning_from_the_observer_is_logged(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _recorder, _context, page = started_recorder(monkeypatch)
    message = type(
        "M", (), {"text": "walkthrough recorder: an observation could not be delivered"}
    )()

    with caplog.at_level("WARNING", logger="app.walkthrough.recorder"):
        page.handlers["console"](message)

    assert "could not be delivered" in caplog.text


def test_unrelated_console_output_is_not_forwarded(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A site's own logging can contain anything, so only our prefix is relayed."""
    _recorder, _context, page = started_recorder(monkeypatch)
    message = type("M", (), {"text": "token=abc123 session=secret"})()

    with caplog.at_level("WARNING", logger="app.walkthrough.recorder"):
        page.handlers["console"](message)

    assert "abc123" not in caplog.text
    assert caplog.text.strip() == ""


def test_a_discarded_report_is_logged_without_its_payload(
    caplog: pytest.LogCaptureFixture,
) -> None:
    recorder = recorder_at()
    with caplog.at_level("WARNING", logger="app.walkthrough.recorder"):
        recorder._on_action({"action": "click", "role": "textbox", "value": "hunter2"})

    assert recorder.observations == []
    assert "no accessible name" in caplog.text
    assert "hunter2" not in caplog.text


# pump() itself


def test_pump_uses_a_real_playwright_call() -> None:
    """`wait_for_timeout` is what advances the dispatcher."""
    recorder = recorder_at()
    recorder.pump(120)
    assert recorder._page.pumps == [120]  # type: ignore[union-attr]


def test_pump_without_a_page_is_a_no_op() -> None:
    Recorder(start_url=LOGIN_URL).pump(10)


def test_pump_survives_a_closed_browser() -> None:
    class Closed(FakePage):
        def wait_for_timeout(self, ms: int) -> None:
            raise RuntimeError("target page has been closed")

    recorder = Recorder(start_url=LOGIN_URL)
    recorder._page = Closed(LOGIN_URL, LOGIN_PAGE)  # type: ignore[assignment]
    recorder.pump(10)
