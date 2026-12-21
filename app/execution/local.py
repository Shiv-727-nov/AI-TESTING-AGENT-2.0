"""The in-process seam to the Phase 2 runner.

`HttpTransport` reaches the execution service over HTTP, which is how it is
reached in production. `LocalTransport` calls the *same* engine in this process
instead, by importing the vendored copy described in
`app/execution/runner/playwright_runner_README.md`.

**Why it exists.** Two reasons, and neither is "to avoid running the service".

* The integration's central claim - that an approved Phase 1 suite really does
  execute through the real Phase 2 engine - cannot be checked offline through a
  transport that needs a second process listening. With this transport the
  end-to-end test drives the actual runner against a local HTML fixture, so
  what passes is the engine that ships.
* A single-machine deployment can run execution without standing up a second
  service, on the same engine, with the same results.

**What it is not.** It is not a second execution engine. Every action,
assertion, locator rule and failure classification comes from the vendored
runner; this module launches nothing and judges nothing. It sets the evidence
directory, bounds the call in time, and hands the result back in the shape
`/execute/functional` returns it so `ExecutionClient` cannot tell the
difference.

Nothing here decides a verdict. `app.execution.mapping` does that, from the
runner's own words, for both transports alike.
"""

from __future__ import annotations

import ctypes
import functools
import inspect
import logging
import os
import signal
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.execution.runner import load_runner

__all__ = ["LocalTransport"]

_log = logging.getLogger(__name__)

#: Local cases in flight in this process, so a timeout only kills processes it
#: can be sure belong to the case that timed out (2026-12-08 review: hung browsers leaked).
_in_flight = 0
_in_flight_lock = threading.Lock()

#: The failure a case gets when it outlives `timeout_seconds`.
#:
#: Written in the runner's own vocabulary - `environment_error` /
#: `wait_timeout` - because that is what happened: the browser did not finish
#: in the time allowed, so nothing was learned about the application.
#: `app.execution.mapping` reads it as `ENVIRONMENT_ERROR`, which is the one
#: thing that must be true here: a case that timed out is never a pass.
_TIMEOUT_KIND = "environment_error"
_TIMEOUT_CODE = "wait_timeout"

#: The stop sent to a timed-out case's processes. `SIGKILL` where it exists;
#: on Windows it does not, and `os.kill` there calls TerminateProcess for any
#: signal that is not a console control event, so `SIGTERM` is the same
#: unconditional stop rather than a politer one.
_KILL_SIGNAL = getattr(signal, "SIGKILL", signal.SIGTERM)


@dataclass(frozen=True)
class LocalTransport:
    """Runs one case in this process, on the vendored Phase 2 engine.

    `evidence_dir` is where screenshots and network logs are written. It is
    passed to the runner as an argument; the process environment is never
    changed (R-R3).
    """

    evidence_dir: str
    timeout_seconds: float = 120.0

    def post_case(self, payload: dict[str, Any]) -> dict[str, Any]:
        """One case, bounded in time, wrapped as the HTTP endpoint wraps it.

        The runner catches its own browser failures and reports them as a
        classified result, so an exception escaping it is a defect in the
        runner rather than a test outcome - and is therefore reported as a
        result the mapping reads as an environment error, never as a pass.

        The call runs on a worker thread so the timeout can be enforced:
        `sync_playwright` blocks, and a blocked call cannot be interrupted from
        the thread it is on. A case that outlives the timeout leaves that
        thread running - the pool is not waited on - which the runner's own
        navigation and action timeouts bound in practice.
        """
        runner = load_runner()
        test_id = str(payload.get("id") or payload.get("test_id") or "")

        root = Path(self.evidence_dir)
        root.mkdir(parents=True, exist_ok=True)

        global _in_flight
        with _in_flight_lock:
            _in_flight += 1
            alone = _in_flight == 1
        before = _descendants(os.getpid())
        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="execution-runner")
        try:
            future = pool.submit(self._run, runner, payload, str(root.resolve()))
            try:
                result = future.result(timeout=self.timeout_seconds)
            except FutureTimeout:
                with _in_flight_lock:
                    alone = alone and _in_flight == 1
                _stop_case_processes(before, alone=alone, test_id=test_id)
                return {"result": self._timed_out(payload, test_id)}
            except Exception as exc:  # noqa: BLE001 - see the docstring
                # Deliberately broad. The runner catches its own browser
                # failures, so anything arriving here is unexpected - and an
                # unexpected exception must become a result the mapping reads
                # as "nothing was verified", never an aborted run and never a
                # pass. Narrowing this would let one bad case kill the others.
                return {"result": self._crashed(payload, test_id, exc)}
        finally:
            # `wait=False` so a hung browser thread cannot hold the request
            # open past the timeout this method exists to enforce.
            pool.shutdown(wait=False)
            with _in_flight_lock:
                _in_flight -= 1

        return {"result": result}

    # --- the call -----------------------------------------------------------

    @staticmethod
    def _run(runner: Any, payload: dict[str, Any], evidence_dir: str) -> dict[str, Any]:
        """`execute_playwright_test`, told where to write its evidence (R-R3).

        Passed as an argument, never through `os.environ`: the environment is
        process-wide, so setting it per case raced between concurrent cases
        and leaked into everything else in the process. A runner too old to
        take the argument is called as before and writes to its own default.
        """
        if _accepts_evidence_dir(runner.execute_playwright_test):
            return runner.execute_playwright_test(payload, evidence_dir=evidence_dir)
        return runner.execute_playwright_test(payload)

    # --- failures that are not the application's --------------------------

    def _timed_out(self, payload: dict[str, Any], test_id: str) -> dict[str, Any]:
        return self._environment_failure(
            payload,
            test_id,
            f"the case did not finish within {self.timeout_seconds:g}s, so the "
            "application was not judged",
        )

    @staticmethod
    def _crashed(payload: dict[str, Any], test_id: str, exc: Exception) -> dict[str, Any]:
        return LocalTransport._environment_failure(
            payload,
            test_id,
            f"the runner raised {type(exc).__name__}: {exc}",
        )

    @staticmethod
    def _environment_failure(payload: dict[str, Any], test_id: str, detail: str) -> dict[str, Any]:
        """A result in the runner's contract saying nothing was verified."""
        runner = load_runner()
        return {
            "test_id": test_id,
            "name": str(payload.get("name") or test_id),
            "status": "failed",
            "steps": [],
            "screenshots": [],
            "evidence_dir": "",
            "error": detail,
            "failure": {"kind": _TIMEOUT_KIND, "code": _TIMEOUT_CODE, "detail": detail},
            "runner_contract_version": runner.RUNNER_CONTRACT_VERSION,
        }


# --- a timed-out case's browser is stopped, not left running ---------------------


def _parent_map() -> dict[int, list[int]] | None:
    """Parent pid -> its children, from whichever listing this platform has.

    `None` means this platform has no listing here, which is reported as such
    rather than as "no children": the two look identical to a caller that only
    sees an empty set, and that is how the hung-browser cleanup below silently
    did nothing on Windows for every timed-out case. One leaked Chromium per
    hung case, with no log line to say so, because `/proc` is Linux's and the
    reader returned `set()` on anything else.
    """
    posix = _parent_map_proc()
    if posix is not None:
        return posix
    return _parent_map_windows()


def _parent_map_proc() -> dict[int, list[int]] | None:
    """`/proc/<pid>/stat` field 4, the parent pid. Linux and friends."""
    proc = Path("/proc")
    if not proc.is_dir():
        return None
    children: dict[int, list[int]] = {}
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text()
        except OSError:
            continue
        # The command name sits in parentheses and may itself contain spaces.
        fields = stat.rsplit(")", 1)[-1].split()
        if len(fields) < 2:
            continue
        children.setdefault(int(fields[1]), []).append(int(entry.name))
    return children


#: `TH32CS_SNAPPROCESS`: the snapshot flag that asks for the process list.
_TH32CS_SNAPPROCESS = 0x00000002
_INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value


class _PROCESSENTRY32(ctypes.Structure):
    """`PROCESSENTRY32` from tlhelp32.h, truncated after the field we read.

    `szExeFile` is kept because `dwSize` must be the size of the *whole*
    structure or `Process32First` fails with `ERROR_BAD_LENGTH`; the name
    itself is never read.
    """

    _fields_ = [
        ("dwSize", ctypes.c_ulong),
        ("cntUsage", ctypes.c_ulong),
        ("th32ProcessID", ctypes.c_ulong),
        ("th32DefaultHeapID", ctypes.POINTER(ctypes.c_ulong)),
        ("th32ModuleID", ctypes.c_ulong),
        ("cntThreads", ctypes.c_ulong),
        ("th32ParentProcessID", ctypes.c_ulong),
        ("pcPriClassBase", ctypes.c_long),
        ("dwFlags", ctypes.c_ulong),
        ("szExeFile", ctypes.c_char * 260),
    ]


def _parent_map_windows() -> dict[int, list[int]] | None:
    """The same listing from the Win32 ToolHelp snapshot API.

    `ctypes` against `kernel32` rather than a new dependency or a subprocess:
    this runs once per dispatched case, so `psutil` would be a runtime
    dependency for one call and a `Get-CimInstance` subprocess would add about
    a second to every case. The snapshot costs milliseconds.

    `th32ParentProcessID` can name a pid that has already exited and been
    reused, so a stale parent can over-report children. It is only ever used
    as a *difference* between two snapshots taken seconds apart around one
    case, and only when that case is the sole one in flight.
    """
    if sys.platform != "win32":
        return None
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    kernel32.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
    kernel32.CreateToolhelp32Snapshot.argtypes = [ctypes.c_ulong, ctypes.c_ulong]
    kernel32.Process32First.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PROCESSENTRY32)]
    kernel32.Process32Next.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PROCESSENTRY32)]
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]

    snapshot = kernel32.CreateToolhelp32Snapshot(_TH32CS_SNAPPROCESS, 0)
    if not snapshot or snapshot == _INVALID_HANDLE_VALUE:
        _log.warning("could not list processes: CreateToolhelp32Snapshot failed")
        return None
    children: dict[int, list[int]] = {}
    try:
        entry = _PROCESSENTRY32()
        entry.dwSize = ctypes.sizeof(_PROCESSENTRY32)
        if not kernel32.Process32First(snapshot, ctypes.byref(entry)):
            return children
        while True:
            children.setdefault(int(entry.th32ParentProcessID), []).append(
                int(entry.th32ProcessID)
            )
            if not kernel32.Process32Next(snapshot, ctypes.byref(entry)):
                break
    finally:
        kernel32.CloseHandle(snapshot)
    return children


def _descendants(pid: int) -> set[int]:
    """Every process below `pid`. Empty where the platform cannot say."""
    children = _parent_map()
    if children is None:
        return set()
    found: set[int] = set()
    pending = [pid]
    while pending:
        for child in children.get(pending.pop(), []):
            if child not in found:
                found.add(child)
                pending.append(child)
    return found


def _stop_case_processes(before: set[int], *, alone: bool, test_id: str) -> None:
    """Kill the processes the timed-out case started: its driver and browser.

    Before this, a case that outlived the timeout returned a result while its
    Chromium kept running - one leaked browser per hung case, until the
    machine ran out of memory. Killing the Playwright driver also ends the
    blocked call on the worker thread, so the thread finishes too.

    Only done when this was the only local case in flight: with two running,
    a new browser could be the other case's, and killing it would turn a good
    case into an environment error. That case is logged instead.
    """
    if not alone:
        _log.warning(
            "case %s timed out while other local cases were running; its browser "
            "was not stopped because it cannot be told apart from theirs",
            test_id,
        )
        return
    if _parent_map() is None:
        # Said out loud rather than returning quietly: the browser is still
        # running and this process cannot find it, which an operator watching
        # memory climb needs to be told.
        _log.warning(
            "case %s timed out; its browser could not be stopped because this "
            "platform offers no process listing",
            test_id,
        )
        return
    started = _descendants(os.getpid()) - before
    for pid in started:
        try:
            # Windows has no SIGKILL; `os.kill` there ignores the signal number
            # and calls TerminateProcess, which is the same unconditional stop.
            os.kill(pid, _KILL_SIGNAL)
        except (ProcessLookupError, PermissionError, OSError):
            continue
    if started:
        _log.warning("case %s timed out; stopped %d runner process(es)", test_id, len(started))


@functools.lru_cache(maxsize=8)
def _accepts_evidence_dir(function: Any) -> bool:
    """Whether the runner takes `evidence_dir`. Read once per runner function,
    not once per case: the runner module is loaded once and never changes."""
    try:
        return "evidence_dir" in inspect.signature(function).parameters
    except (TypeError, ValueError):
        return False
