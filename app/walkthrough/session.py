"""Live walkthrough sessions, owned by this process and driven over HTTP.

`app.walkthrough.recorder.Recorder` already does the hard part: it opens a
browser, observes what a human does, and produces a `WalkthroughCapture`. What
it has never had is a way to be driven by anything but
`python -m app.walkthrough.record`, which blocks a terminal on `input()`. This
module is that missing layer, and it adds **no second recorder** — every
observation still comes from the one in `recorder.py`.

**Why a thread per session.** `playwright-python`'s *sync* API is not
thread-safe and dispatches incoming protocol messages only while the caller is
inside a Playwright call (`Recorder.pump` exists for exactly that reason). So a
recorder cannot be driven from a FastAPI handler: the handler returns, the pump
stops, and every click the observer reports queues up undelivered. Each session
therefore owns **one dedicated thread** that does nothing but
`poll()`/`pump()`, and the HTTP handlers only ever post commands to it and read
a snapshot. This is the same arrangement `app.execution.local` uses to bound a
synchronous runner, for the same reason.

**What "paused" means, precisely.** The recorder has no pause of its own, and a
paused session that silently kept recording would be a lie. While paused the
loop keeps pumping — starving the dispatcher would wedge the browser — and
truncates the observation list back to the mark taken when the pause began. So
acts performed while paused are *discarded*, not deferred, and the capture
contains only what was observed while recording. Truncation is tail-only, so
the contiguous `index` sequence and every backward `trigger_index` stay valid.

**Cleanup is unconditional.** The thread closes the browser in a `finally`, on
every exit path: finish, abort, idle timeout, hard deadline, an exception, or
process shutdown via `shutdown_sessions()`. A leaked headed Chromium is a window
the operator has to find and kill, so the only acceptable number is zero.

**Screenshots are evidence, not segment content.** They are written to a
per-session directory and served for human review; they deliberately do **not**
enter `WalkthroughCapture`. The capture contracts cannot carry a secret *by
construction* (`app.ingestion.walkthrough` → Privacy), and adding a bitmap of
whatever was on screen to the model that becomes `source_segments` would quietly
undo that. A reviewer looking at a screenshot is making an informed choice; a
pipeline persisting one is not.

No database and no HTTP here: the API layer owns both. This module owns
browsers and threads.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from app.core.errors import AppError
from app.ingestion.walkthrough import (
    WALKTHROUGH_SUFFIX,
    ActionObservation,
    NavigationObservation,
    ScreenObservation,
    WalkthroughCapture,
    safe_url,
)

logger = logging.getLogger(__name__)

__all__ = [
    "SessionLimitReached",
    "SessionNotFound",
    "SessionState",
    "WalkthroughNoCapture",
    "WalkthroughNotActive",
    "WalkthroughSession",
    "WalkthroughSessionManager",
    "WalkthroughUnavailable",
    "WalkthroughUnresponsive",
    "session_manager",
    "shutdown_sessions",
]

#: How long the loop waits inside Playwright per iteration. The recorder's own
#: default; small enough that a finish is acted on promptly, large enough that
#: the loop is not a spin.
_LOOP_PUMP_MS = 200
#: A longer final pump, so an act made just before `finish` still arrives. The
#: CLI uses the same value for the same reason.
_FINAL_PUMP_MS = 500


class SessionState(StrEnum):
    """Where a session is. Reported to the UI verbatim.

    `FAILED` and `FINISHED` are both terminal and deliberately distinct: a
    finished session has a capture, a failed one does not, and a UI that
    conflated them would offer "use this evidence" for a session that produced
    none.
    """

    STARTING = "starting"
    RECORDING = "recording"
    PAUSED = "paused"
    FINISHING = "finishing"
    FINISHED = "finished"
    FAILED = "failed"
    ABORTED = "aborted"


#: States from which nothing more will be observed.
TERMINAL_STATES = frozenset({SessionState.FINISHED, SessionState.FAILED, SessionState.ABORTED})


class WalkthroughUnavailable(AppError):
    """The browser could not be started, so no walkthrough is possible.

    In practice: `playwright` is not installed, or its browser is not. Reported
    as 503 for the same reason `RunnerUnavailable` is — nothing was observed, so
    no evidence may be recorded either way.
    """

    code = "walkthrough_unavailable"
    http_status = 503


class SessionNotFound(AppError):
    """No session with that id, or it belongs to another project."""

    code = "walkthrough_session_not_found"
    http_status = 404


class SessionLimitReached(AppError):
    """Too many sessions are already open.

    Each one is a real browser on this host. The bound exists because a web
    endpoint that launches browsers is a denial-of-service primitive otherwise.
    """

    code = "walkthrough_session_limit"
    http_status = 409


class WalkthroughNotActive(AppError):
    """A command arrived for a session that has already ended."""

    code = "walkthrough_not_active"
    http_status = 409


class WalkthroughUnresponsive(AppError):
    """A session's thread did not act on a command in time.

    Its browser may be wedged. The session is left alone rather than forced,
    because tearing down a thread mid-Playwright-call is how a browser gets
    leaked; the idle timeout will collect it.
    """

    code = "walkthrough_unresponsive"
    http_status = 504


class WalkthroughNoCapture(AppError):
    """Evidence was asked of a session that never produced any."""

    code = "walkthrough_no_capture"
    http_status = 409


@dataclass
class _Command:
    """One instruction for a session's thread, with somewhere to put the answer."""

    name: str
    #: For `run`: what to do with the live page, on the thread that owns it.
    action: Callable[[Any], Any] | None = None
    result: Any = None
    done: threading.Event = field(default_factory=threading.Event)
    error: BaseException | None = None


@dataclass
class WalkthroughSession:
    """One live recording: its thread, its browser, and what it has seen.

    Every field the API reads is guarded by `_lock`, because the recording
    thread writes them while a handler may be reading.
    """

    session_id: uuid.UUID
    project_id: uuid.UUID
    #: Exactly what the operator asked for, because that is what the browser
    #: must navigate to. **Never reported or persisted as-is** - see
    #: `reported_start_url` and this class's URL rule.
    start_url: str
    headless: bool
    evidence_dir: Path
    idle_timeout_seconds: float
    max_duration_seconds: float
    screenshots: bool = True

    state: SessionState = SessionState.STARTING
    error: str | None = None
    started_at: float = field(default_factory=time.time)
    last_activity: float = field(default_factory=time.time)
    finished_at: float | None = None
    capture_json: str | None = None
    observation_count: int = 0
    screen_count: int = 0
    action_count: int = 0
    navigation_count: int = 0
    current_url: str | None = None
    screenshot_names: list[str] = field(default_factory=list)
    #: The document this session was saved as, once it has been. Set by the API
    #: layer after a successful ingest, so a retried save returns the document
    #: already written instead of ingesting the same observations twice.
    document_id: str | None = None
    #: The URL the most recent screenshot was taken at, so a screen visited
    #: once is photographed once.
    _last_shot_url: str | None = field(default=None, repr=False)

    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)
    _thread: threading.Thread | None = field(default=None, repr=False)
    _stop: threading.Event = field(default_factory=threading.Event, repr=False)
    _ready: threading.Event = field(default_factory=threading.Event, repr=False)
    _paused: threading.Event = field(default_factory=threading.Event, repr=False)
    _pause_mark: int = field(default=0, repr=False)
    _commands: list[_Command] = field(default_factory=list, repr=False)
    #: The `finish`/`abort` whose caller is waiting for this session to end.
    _terminal_command: _Command | None = field(default=None, repr=False)
    _recorder: Any = field(default=None, repr=False)

    # --- what the API reads ---------------------------------------------------

    @property
    def reported_start_url(self) -> str:
        """The start URL with anything that could carry a credential removed.

        **Every URL this class reports or persists goes through `safe_url`**,
        for the reason `app.ingestion.walkthrough` documents at length: a query
        string is where a `method="get"` form puts the fields it collected, and
        where OAuth puts `code`, a reset flow puts `token` and a session id
        travels. The capture contracts enforce that on their own fields, but a
        session is a second surface - a status endpoint a UI polls every second
        - and the first version of this class leaked a live passphrase through
        `current_url` because the rule was not applied here too. An integration
        test now asserts it against a real browser submitting a real form.

        The unsanitised value stays in `start_url`, used for exactly one thing:
        telling the browser where to go.
        """
        return safe_url(self.start_url)

    def snapshot(self) -> dict[str, Any]:
        """A consistent view of the session, safe to read from any thread."""
        with self._lock:
            elapsed = (self.finished_at or time.time()) - self.started_at
            return {
                "session_id": str(self.session_id),
                "project_id": str(self.project_id),
                "start_url": self.reported_start_url,
                "state": self.state.value,
                "active": self.state not in TERMINAL_STATES,
                "error": self.error,
                "headless": self.headless,
                "current_url": self.current_url,
                "elapsed_seconds": round(elapsed, 1),
                "max_duration_seconds": self.max_duration_seconds,
                "idle_timeout_seconds": self.idle_timeout_seconds,
                "counts": {
                    "observations": self.observation_count,
                    "screens": self.screen_count,
                    "actions": self.action_count,
                    "navigations": self.navigation_count,
                },
                "screenshots": list(self.screenshot_names),
                "has_capture": self.capture_json is not None,
                "document_id": self.document_id,
                "saved": self.document_id is not None,
            }

    def _set_state(self, state: SessionState, *, error: str | None = None) -> None:
        with self._lock:
            self.state = state
            if error is not None:
                self.error = error
            if state in TERMINAL_STATES and self.finished_at is None:
                self.finished_at = time.time()

    def _refresh_counts(self, recorder: Any) -> None:
        """Copy the recorder's tallies under the lock, for the UI to read."""
        observations = list(recorder.observations)
        screens = sum(1 for o in observations if isinstance(o, ScreenObservation))
        actions = sum(1 for o in observations if isinstance(o, ActionObservation))
        navigations = sum(1 for o in observations if isinstance(o, NavigationObservation))
        with self._lock:
            self.observation_count = len(observations)
            self.screen_count = screens
            self.action_count = actions
            self.navigation_count = navigations

    # --- commands, posted from a handler and executed on the thread -------------

    def _post(
        self,
        name: str,
        *,
        action: Callable[[Any], Any] | None = None,
        timeout: float = 30.0,
    ) -> Any:
        command = _Command(name=name, action=action)
        with self._lock:
            if self.state in TERMINAL_STATES:
                raise WalkthroughNotActive(
                    f"this walkthrough is already {self.state.value}",
                    details={"session_id": str(self.session_id), "state": self.state.value},
                )
            self._commands.append(command)
        if name in ("finish", "abort"):
            self._stop.set()
        if not command.done.wait(timeout):
            raise WalkthroughUnresponsive(
                f"the walkthrough did not respond to {name!r} in time",
                details={"session_id": str(self.session_id), "command": name},
            )
        if command.error is not None:
            raise command.error
        return command.result

    def run_in_session(self, action: Callable[[Any], Any], *, timeout: float = 60.0) -> Any:
        """Run `action(page)` on the thread that owns the browser, and return its result.

        **The only safe way for anything outside the recording loop to touch the
        page.** Playwright's sync API refuses a call from a foreign thread
        outright - `Cannot switch to a different thread` - so this is not a
        convenience over calling `page.click` directly; it is the difference
        between working and raising.

        Production recording needs none of it: a human drives the browser with
        a mouse and the loop only observes. It exists because the integration
        tests have no human, and because a scripted demonstration would need
        exactly this seam rather than a second way to own a browser.

        Anything the action raises is re-raised here, on the caller's thread.
        """
        return self._post("run", action=action, timeout=timeout)

    def pause(self) -> None:
        self._post("pause")

    def resume(self) -> None:
        self._post("resume")

    def finish(self) -> None:
        self._post("finish", timeout=60.0)

    def abort(self) -> None:
        try:
            self._post("abort", timeout=60.0)
        except AppError:
            # Aborting something already gone is not a failure.
            self._stop.set()

    def _release_commands(self, error: BaseException | None = None) -> None:
        """Wake anything still waiting, because this session's thread has ended.

        Belt and braces for the invariant that matters most about the command
        channel: a caller blocks on an event only the recording thread sets, so
        a thread that dies with work queued would leave an HTTP request hanging
        until its timeout. Called on every exit path.
        """
        with self._lock:
            pending, self._commands = self._commands, []
            terminal, self._terminal_command = self._terminal_command, None
        for command in pending:
            if command.error is None:
                command.error = error
            command.done.set()
        if terminal is not None:
            # No error: the session ended, which is what this caller asked for.
            terminal.done.set()

    def _drain_commands(self, recorder: Any) -> str | None:
        """Run whatever the API asked for. Returns a terminal command's name."""
        with self._lock:
            pending, self._commands = self._commands, []
        terminal: str | None = None
        for command in pending:
            if command.name in ("finish", "abort"):
                # **Not marked done here.** `finish` promises a built capture
                # and `abort` promises a closed browser, and neither has
                # happened yet: completing the command now would answer the
                # request with `finishing` and `has_capture: false`, which is
                # exactly what a UI must not have to poll around. It is
                # released by `_release_commands` once the session has
                # really ended and its browser is closed.
                with self._lock:
                    self._terminal_command = command
                terminal = command.name
                continue
            try:
                if command.name == "pause":
                    self._pause_mark = len(recorder.observations)
                    self._paused.set()
                    self._set_state(SessionState.PAUSED)
                elif command.name == "resume":
                    self._paused.clear()
                    self._set_state(SessionState.RECORDING)
                elif command.name == "run":
                    page = getattr(recorder, "_page", None)
                    if page is None:
                        raise WalkthroughNotActive(
                            "this walkthrough has no page to act on",
                            details={"session_id": str(self.session_id)},
                        )
                    assert command.action is not None
                    command.result = command.action(page)
            except BaseException as exc:  # noqa: BLE001 - reported to the caller
                command.error = exc
            finally:
                command.done.set()
        return terminal


class WalkthroughSessionManager:
    """Every live session in this process, bounded and cleaned up.

    One manager per process (`session_manager`). Sessions are held in memory on
    purpose: a browser cannot outlive the process that launched it, so
    persisting a session row would only ever describe one that is already gone.
    What *is* persisted is the finished capture, through the ordinary ingestion
    path.
    """

    def __init__(self, *, max_sessions: int = 2) -> None:
        self._sessions: dict[uuid.UUID, WalkthroughSession] = {}
        self._lock = threading.RLock()
        self.max_sessions = max_sessions

    # --- lookup ---------------------------------------------------------------

    def get(
        self, session_id: uuid.UUID, *, project_id: uuid.UUID | None = None
    ) -> WalkthroughSession:
        with self._lock:
            session = self._sessions.get(session_id)
        if session is None or (project_id is not None and session.project_id != project_id):
            # The same answer either way, so a probe cannot discover that a
            # session exists under another project.
            raise SessionNotFound(
                "no such walkthrough session",
                details={"session_id": str(session_id)},
            )
        return session

    def for_project(self, project_id: uuid.UUID) -> list[WalkthroughSession]:
        with self._lock:
            found = [s for s in self._sessions.values() if s.project_id == project_id]
        return sorted(found, key=lambda s: s.started_at, reverse=True)

    def active_for_project(self, project_id: uuid.UUID) -> WalkthroughSession | None:
        for session in self.for_project(project_id):
            if session.state not in TERMINAL_STATES:
                return session
        return None

    def forget(self, session_id: uuid.UUID) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)

    # --- starting -------------------------------------------------------------

    def start(
        self,
        *,
        project_id: uuid.UUID,
        start_url: str,
        evidence_root: Path,
        headless: bool = False,
        screenshots: bool = True,
        idle_timeout_seconds: float = 900.0,
        max_duration_seconds: float = 3600.0,
    ) -> WalkthroughSession:
        """Launch a browser and begin recording. Raises before any browser on refusal.

        A project may have only one live session: two browsers recording the
        same project at once would interleave two people's observations into one
        capture with no way to tell them apart.
        """
        with self._lock:
            existing = self.active_for_project(project_id)
            if existing is not None:
                raise SessionLimitReached(
                    "this project already has a walkthrough in progress",
                    details={"session_id": str(existing.session_id), "state": existing.state.value},
                )
            live = [s for s in self._sessions.values() if s.state not in TERMINAL_STATES]
            if len(live) >= self.max_sessions:
                raise SessionLimitReached(
                    f"at most {self.max_sessions} walkthroughs may run at once on this host",
                    details={"live": len(live), "limit": self.max_sessions},
                )
            session_id = uuid.uuid4()
            evidence_dir = evidence_root / str(session_id)
            session = WalkthroughSession(
                session_id=session_id,
                project_id=project_id,
                start_url=start_url,
                headless=headless,
                evidence_dir=evidence_dir,
                screenshots=screenshots,
                idle_timeout_seconds=idle_timeout_seconds,
                max_duration_seconds=max_duration_seconds,
            )
            self._sessions[session_id] = session

        evidence_dir.mkdir(parents=True, exist_ok=True)
        thread = threading.Thread(
            target=self._run,
            args=(session,),
            name=f"walkthrough-{session_id.hex[:8]}",
            daemon=True,
        )
        session._thread = thread
        thread.start()

        # Wait for the browser to be up (or to have failed), so the caller gets
        # a truthful state rather than `starting` on a session that cannot run.
        if not session._ready.wait(timeout=120.0):
            session.abort()
            raise WalkthroughUnavailable(
                "the browser did not start within 120 seconds",
                details={"session_id": str(session_id)},
            )
        if session.state is SessionState.FAILED:
            raise WalkthroughUnavailable(
                session.error or "the browser could not be started",
                details={"session_id": str(session_id), "start_url": start_url},
            )
        return session

    # --- the recording thread ---------------------------------------------------

    def _run(self, session: WalkthroughSession) -> None:
        """Own the browser for this session's whole life, and always close it."""
        recorder = None
        try:
            from app.walkthrough.recorder import Recorder, RecorderError

            recorder = Recorder(start_url=session.start_url, headless=session.headless)
            session._recorder = recorder
            try:
                recorder.start()
            except RecorderError as exc:
                session._set_state(SessionState.FAILED, error=exc.message)
                return
            except Exception as exc:  # noqa: BLE001 - any launch failure is a failed session
                session._set_state(SessionState.FAILED, error=f"{type(exc).__name__}: {exc}")
                return

            # Both clocks start here, not at construction: launching a browser
            # takes seconds, and charging that to the operator's idle timeout
            # would collect a session before they were handed a window.
            now = time.time()
            with session._lock:
                session.started_at = now
                session.last_activity = now
            session._set_state(SessionState.RECORDING)
            session._refresh_counts(recorder)
            self._capture_screenshot(session, recorder)
            self._loop(session, recorder)
        except ImportError as exc:
            session._set_state(
                SessionState.FAILED,
                error=(
                    "playwright is not installed, so no walkthrough can be recorded. "
                    'Install it with `pip install -e ".[walkthrough]"` and then '
                    "`python -m playwright install chromium`."
                ),
            )
            logger.warning("walkthrough unavailable: %s", exc)
        except BaseException as exc:
            session._set_state(SessionState.FAILED, error=f"{type(exc).__name__}: {exc}")
            logger.exception("walkthrough session %s failed", session.session_id)
        finally:
            session._ready.set()
            if recorder is not None:
                try:
                    recorder.close()
                except Exception:
                    logger.debug("could not close the walkthrough browser", exc_info=True)
            session._recorder = None
            # Last, so that a `finish` or `abort` which has returned means the
            # browser is *gone* rather than going, and so nothing is ever left
            # waiting on an event this thread can no longer set.
            session._release_commands(
                WalkthroughNotActive(
                    f"this walkthrough ended while the request was in flight "
                    f"({session.state.value})",
                    details={"session_id": str(session.session_id)},
                )
            )

    def _loop(self, session: WalkthroughSession, recorder: Any) -> None:
        """Poll, pump, obey commands, and enforce the two deadlines."""
        session._ready.set()
        last_url = session.current_url
        last_count = session.observation_count
        while True:
            terminal = session._drain_commands(recorder)
            if terminal == "abort":
                session._set_state(SessionState.ABORTED)
                return
            if terminal == "finish":
                break
            if self._expired(session):
                return

            if session._paused.is_set():
                recorder.pump(_LOOP_PUMP_MS)
                # Paused means not recorded: discard anything that arrived.
                del recorder.observations[session._pause_mark :]
                # A deliberate pause is not idleness. The hard deadline still
                # applies, so a session paused and forgotten is still collected.
                with session._lock:
                    session.last_activity = time.time()
                continue

            recorder.poll()
            recorder.pump(_LOOP_PUMP_MS)
            session._refresh_counts(recorder)

            try:
                url = recorder._current_url()
            except Exception:  # noqa: BLE001 - a closed browser ends the session below
                url = None

            navigated = bool(url) and url != last_url
            # Activity is a *change*: comparing against the running total would
            # mean one click kept a session alive for as long as the process ran.
            observed = session.observation_count != last_count
            if navigated or observed:
                with session._lock:
                    if url:
                        # Sanitised on the way in, not on the way out: a raw URL
                        # held on the session is one a future reader would ship.
                        session.current_url = safe_url(url)
                    session.last_activity = time.time()
                last_count = session.observation_count
                if navigated:
                    last_url = url
                    self._capture_screenshot(session, recorder)

            if session._stop.is_set():
                # Either `shutdown()`, or a `finish`/`abort` whose command was
                # posted after this iteration's drain. Draining again is what
                # releases that caller: breaking straight out would finish the
                # session correctly and leave whoever asked for it waiting on an
                # event nothing would ever set.
                terminal = session._drain_commands(recorder)
                if terminal == "abort":
                    session._set_state(SessionState.ABORTED)
                    return
                break

        self._finish(session, recorder)

    def _expired(self, session: WalkthroughSession) -> bool:
        """End a session that has run too long or been left open."""
        now = time.time()
        with session._lock:
            idle = now - session.last_activity
            total = now - session.started_at
        if total > session.max_duration_seconds:
            session._set_state(
                SessionState.FAILED,
                error=(
                    f"the walkthrough passed its {session.max_duration_seconds:g}s limit and was "
                    "stopped; nothing was saved"
                ),
            )
            return True
        if idle > session.idle_timeout_seconds:
            session._set_state(
                SessionState.FAILED,
                error=(
                    f"nothing happened for {session.idle_timeout_seconds:g}s, so the browser was "
                    "closed; nothing was saved"
                ),
            )
            return True
        return False

    def _finish(self, session: WalkthroughSession, recorder: Any) -> None:
        """Collect the last acts and build the capture."""
        session._set_state(SessionState.FINISHING)
        try:
            recorder.pump(_FINAL_PUMP_MS)
            recorder.poll()
            session._refresh_counts(recorder)
            self._capture_screenshot(session, recorder)
            capture = recorder.capture(
                metadata={
                    # `WalkthroughCapture.metadata` is a free dict, so no field
                    # validator sanitises it. The rule is applied here instead.
                    "start_url": session.reported_start_url,
                    "session_id": str(session.session_id),
                    "captured_by": "walkthrough_session",
                }
            )
        except Exception as exc:  # noqa: BLE001 - a capture that cannot be built is a failure
            session._set_state(
                SessionState.FAILED,
                error=(
                    f"the walkthrough could not be turned into a capture: "
                    f"{type(exc).__name__}: {exc}"
                ),
            )
            return

        with session._lock:
            session.capture_json = capture.model_dump_json()
        session._set_state(SessionState.FINISHED)

    # --- screenshots ------------------------------------------------------------

    def _capture_screenshot(self, session: WalkthroughSession, recorder: Any) -> None:
        """One screenshot per screen *visited*, for human review only.

        **Not one per opportunity.** The three points that call this — recording
        starting, a navigation, finishing — can all be looking at the same page,
        and an early version produced three identical images of a single-screen
        walkthrough while the UI promised "one image per screen". The URL last
        photographed is remembered and an unchanged one is skipped, so the
        promise is true.

        Never part of `WalkthroughCapture`: see this module's docstring. A
        failure here is logged and ignored — a missing screenshot must not cost
        an operator their recording.
        """
        if not session.screenshots:
            return
        page = getattr(recorder, "_page", None)
        if page is None:
            return
        try:
            here = recorder._current_url()
        except Exception:  # noqa: BLE001 - any unreadable URL means "photograph it"
            # Skipping on uncertainty would lose a screen rather than a
            # duplicate of one, which is the wrong way round.
            here = None
        with session._lock:
            if here is not None and here == session._last_shot_url:
                return
            index = len(session.screenshot_names)
        name = f"screen_{index:03d}.png"
        try:
            page.screenshot(path=str(session.evidence_dir / name), full_page=False)
        except Exception:
            logger.debug("could not capture a walkthrough screenshot", exc_info=True)
            return
        with session._lock:
            session.screenshot_names.append(name)
            session._last_shot_url = here

    # --- the finished capture ------------------------------------------------------

    @staticmethod
    def capture_of(session: WalkthroughSession) -> WalkthroughCapture:
        """The validated capture of a finished session."""
        with session._lock:
            payload = session.capture_json
        if payload is None:
            raise WalkthroughNoCapture(
                f"this walkthrough is {session.state.value} and produced no capture",
                details={"session_id": str(session.session_id), "state": session.state.value},
            )
        return WalkthroughCapture.model_validate_json(payload)

    @staticmethod
    def capture_filename(session: WalkthroughSession) -> str:
        """The name the capture is ingested under.

        Ends with `.walkthrough.json` so `WalkthroughAdapter.can_handle` claims
        it on the filename alone — the same route an uploaded capture file
        takes, rather than a second ingestion path.
        """
        return f"walkthrough-{session.session_id.hex[:8]}{WALKTHROUGH_SUFFIX}"

    @staticmethod
    def capture_bytes(session: WalkthroughSession) -> bytes:
        """The capture as the bytes an adapter would read from a file."""
        capture = WalkthroughSessionManager.capture_of(session)
        return json.dumps(capture.model_dump(mode="json"), indent=2).encode("utf-8")

    # --- shutdown -------------------------------------------------------------------

    def shutdown(self, *, timeout: float = 10.0) -> int:
        """Close every live browser. Returns how many were stopped."""
        with self._lock:
            live = [s for s in self._sessions.values() if s.state not in TERMINAL_STATES]
        for session in live:
            session._stop.set()
            session._paused.clear()
        for session in live:
            thread = session._thread
            if thread is not None:
                thread.join(timeout=timeout)
        return len(live)


#: The one manager for this process.
session_manager = WalkthroughSessionManager()


def shutdown_sessions() -> int:
    """Close every live walkthrough browser, for application shutdown."""
    return session_manager.shutdown()
