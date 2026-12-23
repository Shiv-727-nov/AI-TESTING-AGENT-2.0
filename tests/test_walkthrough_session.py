"""Walkthrough sessions, driven against a real browser and a real website.

**Nothing here is mocked.** Every test launches Chromium through
`app.walkthrough.session.WalkthroughSessionManager`, which owns the real
`Recorder`, and drives it against the loopback site in `tests.walkthrough_site`.
That is deliberate: the recorder's whole job is to report what a browser
reports - accessible names Chromium computed, form submissions it decided to
make, history entries it pushed - and a fake page would let every one of those
be wrong while the suite stayed green.

The module skips, rather than failing, when Playwright or its Chromium is not
installed: that is an environment fact, not a defect, and the pure half of the
walkthrough pipeline is covered without a browser elsewhere.

What is pinned here:

* a started session is really recording, with the opening screen observed;
* a click and the navigation it caused are both recorded, in order, with the
  navigation pointing back at the act that caused it;
* **a typed passphrase reaches neither the capture nor the session state**,
  including through a `method="get"` form that puts it in the query string;
* paused means *not recorded* - acts performed while paused are discarded;
* finish produces a capture that validates, abort produces none;
* the browser is closed on every exit path, proven against Playwright's own
  `is_connected()` rather than inferred from a flag this code set;
* the bounds hold: one session per project, a host-wide limit, an idle
  timeout and a hard deadline, each closing the browser as it fires;
* a target that cannot be opened is a *failed* session, not a recording of
  nothing.
"""

from __future__ import annotations

import json
import socket
import time
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest

from app.walkthrough.session import (
    SessionLimitReached,
    SessionNotFound,
    SessionState,
    WalkthroughNoCapture,
    WalkthroughNotActive,
    WalkthroughSessionManager,
    WalkthroughUnavailable,
)
from tests.walkthrough_site import SECRET_PASSPHRASE

pytest.importorskip("playwright", reason="walkthrough recording needs playwright")

#: Every session in this module records without a window. A headed run is the
#: production default - a walkthrough is a person being shown an application -
#: but a suite that opened windows could not run unattended.
HEADLESS = True

#: How long a test waits for the recorder's thread to notice something. The
#: loop pumps in 200ms slices, so a few seconds is many iterations.
SETTLE_SECONDS = 6.0


@pytest.fixture
def manager() -> Iterator[WalkthroughSessionManager]:
    """A manager of its own, always drained.

    Not the module-level `session_manager`: these tests change the limit and
    leave failed sessions behind, and neither should leak into another module
    or into a process that is also serving requests. The teardown closes every
    browser whatever the test did, so a failing assertion cannot leak one.
    """
    created = WalkthroughSessionManager(max_sessions=4)
    try:
        yield created
    finally:
        created.shutdown(timeout=20.0)


@pytest.fixture
def evidence_root(tmp_path: Path) -> Path:
    return tmp_path / "walkthrough-evidence"


def _start(
    manager: WalkthroughSessionManager,
    url: str,
    evidence_root: Path,
    **kwargs: object,
):
    """Start a session with this module's defaults."""
    options: dict[str, object] = {
        "headless": HEADLESS,
        "screenshots": True,
        "idle_timeout_seconds": 300.0,
        "max_duration_seconds": 600.0,
    }
    options.update(kwargs)
    return manager.start(
        project_id=uuid.uuid4(),
        start_url=url,
        evidence_root=evidence_root,
        **options,  # type: ignore[arg-type]
    )


def _wait_for(predicate, *, timeout: float = SETTLE_SECONDS, interval: float = 0.15) -> bool:
    """Poll `predicate` until it is true or the timeout passes."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return False


def _act(session, action):
    """Do something to the page as the operator would, on the owning thread.

    Playwright's sync API refuses a call from a foreign thread - *Cannot switch
    to a different thread* - so a test cannot simply hold the page and click it.
    `run_in_session` hands the action to the thread that owns the browser,
    which is the same guarantee production relies on and the only way these
    tests can be real rather than mocked.
    """
    return session.run_in_session(action)


def _browser_of(session):
    """The live Playwright `Browser`, for asserting it is really closed later.

    Only ever read as an object and asked `is_connected()`, which is safe from
    any thread; no Playwright *call* is made on it from here.
    """
    recorder = session._recorder
    assert recorder is not None, "the session is not recording"
    browser = recorder._browser
    assert browser is not None, "the session has no browser"
    return browser


# --- starting ---------------------------------------------------------------------


def test_a_started_session_is_recording_the_opening_screen(
    manager: WalkthroughSessionManager, demo_site: str, evidence_root: Path
) -> None:
    """Scenario 1: start a walkthrough at a URL and get a live recording."""
    session = _start(manager, f"{demo_site}/login", evidence_root)

    snapshot = session.snapshot()
    assert snapshot["state"] == SessionState.RECORDING.value
    assert snapshot["active"] is True
    assert snapshot["error"] is None
    # `Recorder.start` observes the first screen before returning, so a session
    # reported as recording has already seen something.
    assert snapshot["counts"]["screens"] >= 1
    assert snapshot["current_url"] is None or demo_site in snapshot["current_url"]
    assert snapshot["has_capture"] is False
    assert snapshot["saved"] is False


def test_a_target_that_cannot_be_opened_is_a_failed_session(
    manager: WalkthroughSessionManager, evidence_root: Path
) -> None:
    """A browser that cannot reach the application records nothing and says so.

    The failure mode that matters: a walkthrough which could not open the
    target must never present itself as a recording of an empty application.
    """
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        dead_port = probe.getsockname()[1]

    with pytest.raises(WalkthroughUnavailable) as caught:
        _start(manager, f"http://127.0.0.1:{dead_port}/", evidence_root)

    assert caught.value.http_status == 503
    # Nothing is left recording, and no browser is left behind.
    live = [s for s in manager._sessions.values() if s.state not in {SessionState.FAILED}]
    assert live == []


def test_one_walkthrough_per_project(
    manager: WalkthroughSessionManager, demo_site: str, evidence_root: Path
) -> None:
    """Two browsers recording one project would interleave two people's acts."""
    project = uuid.uuid4()
    first = manager.start(
        project_id=project,
        start_url=f"{demo_site}/",
        evidence_root=evidence_root,
        headless=HEADLESS,
    )
    try:
        with pytest.raises(SessionLimitReached) as caught:
            manager.start(
                project_id=project,
                start_url=f"{demo_site}/login",
                evidence_root=evidence_root,
                headless=HEADLESS,
            )
        assert caught.value.http_status == 409
        assert str(first.session_id) in str(caught.value.details)
    finally:
        first.abort()


def test_the_host_limit_refuses_before_launching(demo_site: str, evidence_root: Path) -> None:
    """A web endpoint that launches browsers is bounded, or it is a weapon."""
    manager = WalkthroughSessionManager(max_sessions=1)
    try:
        manager.start(
            project_id=uuid.uuid4(),
            start_url=f"{demo_site}/",
            evidence_root=evidence_root,
            headless=HEADLESS,
        )
        with pytest.raises(SessionLimitReached) as caught:
            manager.start(
                project_id=uuid.uuid4(),
                start_url=f"{demo_site}/login",
                evidence_root=evidence_root,
                headless=HEADLESS,
            )
        assert caught.value.details == {"live": 1, "limit": 1}
    finally:
        manager.shutdown(timeout=20.0)


def test_a_session_is_not_visible_to_another_project(
    manager: WalkthroughSessionManager, demo_site: str, evidence_root: Path
) -> None:
    session = _start(manager, f"{demo_site}/", evidence_root)
    with pytest.raises(SessionNotFound):
        manager.get(session.session_id, project_id=uuid.uuid4())
    # And the same answer for one that never existed, so a probe cannot tell
    # "wrong project" from "no such session".
    with pytest.raises(SessionNotFound):
        manager.get(uuid.uuid4(), project_id=session.project_id)


# --- observing --------------------------------------------------------------------


def test_a_click_and_the_navigation_it_caused_are_both_recorded(
    manager: WalkthroughSessionManager, demo_site: str, evidence_root: Path
) -> None:
    """Scenarios 2-4: navigate, interact, and capture what happened, in order."""
    session = _start(manager, f"{demo_site}/", evidence_root)

    def sign_in(page):
        page.click("text=Sign in")
        page.wait_for_url("**/login")

    _act(session, sign_in)

    assert _wait_for(lambda: session.snapshot()["counts"]["actions"] >= 1), (
        f"the click was never observed: {session.snapshot()['counts']}"
    )
    assert _wait_for(lambda: session.snapshot()["counts"]["navigations"] >= 1), (
        f"the navigation was never observed: {session.snapshot()['counts']}"
    )

    session.finish()
    capture = WalkthroughSessionManager.capture_of(session)
    kinds = [o.kind for o in capture.observations]
    assert "action" in kinds and "navigation" in kinds

    action = next(o for o in capture.observations if o.kind == "action")
    navigation = next(o for o in capture.observations if o.kind == "navigation")
    # The link's accessible name, computed by Chromium rather than asserted by us.
    assert action.target.name == "Sign in"
    assert action.action == "click"
    # Order is the evidence's whole value: the navigation comes after the act
    # that caused it, and points back at it.
    assert navigation.index > action.index
    assert navigation.trigger_index == action.index
    assert navigation.to_screen_key == "login"


def test_a_typed_passphrase_reaches_neither_the_capture_nor_the_state(
    manager: WalkthroughSessionManager, demo_site: str, evidence_root: Path
) -> None:
    """A walkthrough must never record a secret. Proven against a real form.

    The login form is served with `method="get"`, so submitting it puts the
    passphrase in the query string and the browser navigates there. That is the
    hole `app.ingestion.walkthrough.safe_url` was written for, and this is the
    only way to prove it is closed end to end: a real browser really submits a
    real password field, and the secret is then looked for in everything this
    feature retains.
    """
    session = _start(manager, f"{demo_site}/login", evidence_root)

    def submit_credentials(page):
        page.fill("#email", "operator@example.test")
        page.fill("#passphrase", SECRET_PASSPHRASE)
        page.click("button[type=submit]")
        page.wait_for_url("**/dashboard**")
        return page.url

    landed_on = _act(session, submit_credentials)

    # The browser really did carry it: if this fails the test proves nothing.
    assert SECRET_PASSPHRASE in landed_on

    assert _wait_for(lambda: session.snapshot()["counts"]["navigations"] >= 1)
    session.finish()

    capture = WalkthroughSessionManager.capture_of(session)
    serialized = json.dumps(capture.model_dump(mode="json"))
    assert SECRET_PASSPHRASE not in serialized, "the passphrase is in the capture"
    assert "operator@example.test" not in serialized, "the typed email is in the capture"
    # And not in what the API would report about the session either. This is a
    # second surface, polled every second by a recording screen, and the first
    # version of the session leaked the live passphrase through `current_url`
    # because the contracts' rule was not applied to it.
    snapshot = session.snapshot()
    assert SECRET_PASSPHRASE not in json.dumps(snapshot)
    assert "?" not in (snapshot["current_url"] or ""), snapshot["current_url"]
    assert snapshot["current_url"].endswith("/dashboard")
    # The fill was still *observed* - the point is that the value was not.
    fills = [o for o in capture.observations if o.kind == "action" and o.action == "fill"]
    assert fills, "filling the form was not recorded at all"
    assert any(o.target.name == "Passphrase" for o in fills)


def test_what_happens_while_paused_is_discarded(
    manager: WalkthroughSessionManager, demo_site: str, evidence_root: Path
) -> None:
    """Scenario 5: paused means not recorded, not recorded-later.

    A pause that silently kept recording would be a lie told to an operator who
    paused precisely so that something would not be captured.
    """
    session = _start(manager, f"{demo_site}/", evidence_root)

    def sign_in(page):
        page.click("text=Sign in")
        page.wait_for_url("**/login")

    def go_back(page):
        page.click("text=Back")
        page.wait_for_url(lambda url: url.rstrip("/").endswith(str(session.start_url).rstrip("/")))

    session.pause()
    assert session.snapshot()["state"] == SessionState.PAUSED.value
    before = session.snapshot()["counts"]["observations"]

    _act(session, sign_in)
    # Give the loop many iterations to have recorded it, if it were going to.
    time.sleep(2.0)
    assert session.snapshot()["counts"]["observations"] == before

    session.resume()
    assert session.snapshot()["state"] == SessionState.RECORDING.value

    # Recording again: an act after the resume *is* captured.
    _act(session, go_back)
    assert _wait_for(lambda: session.snapshot()["counts"]["observations"] > before)

    session.finish()
    capture = WalkthroughSessionManager.capture_of(session)
    # The paused click is absent; the resumed one is present.
    clicked = [o.target.name for o in capture.observations if o.kind == "action"]
    assert "Sign in" not in clicked
    assert "Back" in clicked
    # And the capture still validates, so truncation left the indexes contiguous.
    assert [o.index for o in capture.observations] == list(range(len(capture.observations)))


def test_screenshots_are_captured_for_review_but_not_for_the_capture(
    manager: WalkthroughSessionManager, demo_site: str, evidence_root: Path
) -> None:
    """Screenshots are evidence a human looks at, never segment content."""
    session = _start(manager, f"{demo_site}/", evidence_root)

    def sign_in(page):
        page.click("text=Sign in")
        page.wait_for_url("**/login")

    _act(session, sign_in)
    assert _wait_for(lambda: len(session.snapshot()["screenshots"]) >= 2)
    session.finish()

    names = session.snapshot()["screenshots"]
    # Two screens were visited, so there are two images - not one per chance to
    # take one. Recording starting, the navigation and finishing can all be
    # looking at the same page, and an early version photographed a one-screen
    # walkthrough three times while the UI promised "one image per screen".
    assert names == ["screen_000.png", "screen_001.png"], names
    for name in names:
        written = session.evidence_dir / name
        assert written.is_file() and written.stat().st_size > 0

    capture = WalkthroughSessionManager.capture_of(session)
    serialized = json.dumps(capture.model_dump(mode="json"))
    for name in names:
        assert name not in serialized, "a screenshot is referenced from the capture"


def test_one_screen_is_photographed_once(
    manager: WalkthroughSessionManager, demo_site: str, evidence_root: Path
) -> None:
    """A walkthrough that never left the opening screen has one image."""
    session = _start(manager, f"{demo_site}/login", evidence_root)
    session.finish()

    assert session.snapshot()["screenshots"] == ["screen_000.png"]
    assert sorted(p.name for p in session.evidence_dir.glob("*.png")) == ["screen_000.png"]


def test_screenshots_can_be_turned_off(
    manager: WalkthroughSessionManager, demo_site: str, evidence_root: Path
) -> None:
    session = _start(manager, f"{demo_site}/", evidence_root, screenshots=False)
    try:
        assert session.snapshot()["screenshots"] == []
    finally:
        session.abort()
    assert list(session.evidence_dir.glob("*.png")) == []


# --- finishing, aborting, cleanup ----------------------------------------------------


def test_finish_produces_a_capture_and_closes_the_browser(
    manager: WalkthroughSessionManager, demo_site: str, evidence_root: Path
) -> None:
    """Scenario 6, and the cleanup requirement, in one.

    Closure is asserted against Playwright's own `is_connected()`, not against a
    flag this code set: a leaked headed Chromium is a window an operator has to
    find and kill, so "we called close" is not the claim worth proving.
    """
    session = _start(manager, f"{demo_site}/login", evidence_root)
    browser = _browser_of(session)
    assert browser.is_connected()

    session.finish()

    assert session.state is SessionState.FINISHED
    assert session.snapshot()["active"] is False
    assert session.snapshot()["has_capture"] is True
    assert _wait_for(lambda: not browser.is_connected(), timeout=20.0), (
        "the browser was still connected after finish"
    )
    assert _wait_for(lambda: not session._thread.is_alive(), timeout=20.0)
    assert session._recorder is None

    capture = WalkthroughSessionManager.capture_of(session)
    assert capture.capture_version == 1
    assert capture.metadata["session_id"] == str(session.session_id)
    assert capture.counts()["screen"] >= 1


def test_abort_discards_the_observations_and_closes_the_browser(
    manager: WalkthroughSessionManager, demo_site: str, evidence_root: Path
) -> None:
    """An aborted walkthrough has no capture, so nothing of it can be saved."""
    session = _start(manager, f"{demo_site}/", evidence_root)
    browser = _browser_of(session)

    session.abort()

    assert session.state is SessionState.ABORTED
    assert session.snapshot()["has_capture"] is False
    with pytest.raises(WalkthroughNoCapture) as caught:
        WalkthroughSessionManager.capture_of(session)
    assert caught.value.code == "walkthrough_no_capture"
    assert _wait_for(lambda: not browser.is_connected(), timeout=20.0)


def test_commands_are_refused_once_a_session_has_ended(
    manager: WalkthroughSessionManager, demo_site: str, evidence_root: Path
) -> None:
    session = _start(manager, f"{demo_site}/", evidence_root)
    session.finish()
    for command in (session.pause, session.resume, session.finish):
        with pytest.raises(WalkthroughNotActive) as caught:
            command()
        assert caught.value.code == "walkthrough_not_active"
    # Aborting something already finished is a no-op, not an error: a UI that
    # tidies up after itself must not have to know the order things happened in.
    session.abort()
    assert session.state is SessionState.FINISHED


def test_an_idle_walkthrough_is_collected_and_saves_nothing(
    manager: WalkthroughSessionManager, demo_site: str, evidence_root: Path
) -> None:
    """A recording left open holds a real browser, so it does not hold it forever."""
    session = _start(manager, f"{demo_site}/", evidence_root, idle_timeout_seconds=3.0)
    browser = _browser_of(session)

    assert _wait_for(lambda: session.state is SessionState.FAILED, timeout=30.0), (
        f"the idle session was never collected (state {session.state})"
    )
    assert "nothing happened" in (session.error or "")
    assert session.snapshot()["has_capture"] is False
    assert _wait_for(lambda: not browser.is_connected(), timeout=20.0)


def test_a_walkthrough_past_its_hard_deadline_is_collected(
    manager: WalkthroughSessionManager, demo_site: str, evidence_root: Path
) -> None:
    """The deadline collects a session a deliberate pause exempts from idling."""
    session = _start(
        manager,
        f"{demo_site}/",
        evidence_root,
        idle_timeout_seconds=300.0,
        max_duration_seconds=3.0,
    )
    browser = _browser_of(session)
    session_paused = False
    try:
        session.pause()
        session_paused = True
    except WalkthroughNotActive:
        # The deadline fired before the pause landed. That is a legitimate
        # outcome of the race this test exists to lose safely, not a failure:
        # the assertion below is about the session having been collected.
        pass

    assert _wait_for(lambda: session.state is SessionState.FAILED, timeout=30.0), (
        f"the session outlived its deadline (state {session.state}, paused={session_paused})"
    )
    assert "limit" in (session.error or "")
    assert _wait_for(lambda: not browser.is_connected(), timeout=20.0)


def test_shutdown_closes_every_live_browser(demo_site: str, evidence_root: Path) -> None:
    """What the application's lifespan calls when the process stops."""
    manager = WalkthroughSessionManager(max_sessions=4)
    browsers = []
    try:
        for path in ("/", "/login"):
            session = manager.start(
                project_id=uuid.uuid4(),
                start_url=f"{demo_site}{path}",
                evidence_root=evidence_root,
                headless=HEADLESS,
            )
            browsers.append(_browser_of(session))
        assert all(b.is_connected() for b in browsers)

        assert manager.shutdown(timeout=20.0) == 2
        for browser in browsers:
            assert _wait_for(lambda b=browser: not b.is_connected(), timeout=20.0)
    finally:
        manager.shutdown(timeout=20.0)
