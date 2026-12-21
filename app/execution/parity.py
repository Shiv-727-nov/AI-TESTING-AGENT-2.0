"""What the two execution engines can each do, and where they differ.

`EXECUTION_MODE` picks between two engines that are **not the same code**:

* **`http`** (the default, and the production path) — the Phase 2 service in
  `backend-execution/`. Drives Chromium, Firefox and WebKit, resolves locators
  from several signals, pauses for a human on an auth challenge, and persists
  evidence and runs to its own database.
* **`local`** — the single-file runner vendored at
  `app/execution/runner/playwright_runner.py`, driven in this process. Chromium
  only, declared selectors only, no human-in-the-loop, evidence to a directory.

The vendored file was copied from an **earlier generation** of the Phase 2
engine and the two have since diverged: the current engine is four packages
(`contracts/`, `storage/`, `db/`, `hitl/`), not a file, so it cannot be vendored
by copying and re-copying is not the remedy it once was.

**Why that is safe today, and what makes it stay safe.** Local is a strict
*subset* of the service, never a variant: both report
`RUNNER_CONTRACT_VERSION = 2` and the same three failure kinds, and
`app.testgen.phase2.capabilities.PLAYWRIGHT_RUNNER` — the profile the conversion
emits against — is built on the narrower vocabulary. So a converted case runs
the same way through either transport, because nothing is ever emitted that only
the service can do.

Two things keep that true rather than merely currently true:

1. `PINNED_VENDORED_DIGEST` fixes the bytes of the vendored file. Editing it in
   place is the failure mode this module exists to catch — the copy is not a
   place to fix the runner — and `tests/test_execution_parity.py` fails by name
   when the digest moves.
2. `local_mode_gaps()` states what the service can do and the vendored copy
   cannot, so the gap is *declared* rather than discovered when a case fails.
   `app.execution.configuration.runner_capabilities` reports it per mode, which
   is how the Execution Setup screen stops claiming "Chromium only" about a
   service that drives three browsers.

Pure: reads two contracts and one file's bytes. No provider, no database, no
browser, and no import of `playwright`.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.execution.contract import (
    RUNNER_ACTIONS,
    RUNNER_CONTRACT_VERSION,
    RUNNER_EXPECTED_TYPES,
)

__all__ = [
    "LOCAL_ENGINE",
    "PINNED_VENDORED_DIGEST",
    "SERVICE_ENGINE",
    "EngineProfile",
    "engine_for_mode",
    "local_mode_gaps",
    "vendored_runner_digest",
]

#: SHA-256 of `app/execution/runner/playwright_runner.py` as vendored. Pinned so
#: an edit to the copy is a failing test rather than a quiet behaviour change in
#: `local` mode only. Re-vendoring is a deliberate act: change the Phase 2
#: source, copy it here, and update this digest in the same change.
PINNED_VENDORED_DIGEST = "dea95bd992d84dbf5adb500a094dfc85d7eee987dc1ea1fed68c8a85a39744f1"

_VENDORED = Path(__file__).with_name("runner") / "playwright_runner.py"


def vendored_runner_digest() -> str:
    """SHA-256 of the vendored runner's bytes, normalized for line endings.

    Newlines are normalized because the file crosses platforms and a checkout
    that rewrote them would otherwise look like a code change. Everything else
    is hashed exactly.
    """
    data = _VENDORED.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class EngineProfile:
    """One engine's fixed facts, as an operator needs to read them."""

    mode: str
    name: str
    #: Browsers this engine can actually launch.
    browsers: tuple[str, ...]
    #: True where the engine owns a human-in-the-loop channel.
    human_in_the_loop: bool
    #: True where results and evidence are persisted by the engine itself.
    persists_runs: bool
    #: How a locator is resolved: the declared selector only, or several signals.
    locator_resolution: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "engine": self.name,
            "browsers": list(self.browsers),
            "human_in_the_loop": self.human_in_the_loop,
            "persists_runs": self.persists_runs,
            "locator_resolution": self.locator_resolution,
        }


SERVICE_ENGINE = EngineProfile(
    mode="http",
    name="Phase 2 execution service (backend-execution/)",
    browsers=("chromium", "firefox", "webkit"),
    human_in_the_loop=True,
    persists_runs=True,
    locator_resolution="multi-signal (declared selector, test id, ARIA role and name, label, placeholder, text)",
)

LOCAL_ENGINE = EngineProfile(
    mode="local",
    name="vendored single-file runner (app/execution/runner/)",
    browsers=("chromium",),
    human_in_the_loop=False,
    persists_runs=False,
    locator_resolution="the declared selector only, which must resolve to exactly one element",
)


def engine_for_mode(mode: str) -> EngineProfile:
    """The engine `EXECUTION_MODE` selects. Unknown modes read as the service.

    An unrecognised value cannot reach here from `Settings`, which types the
    field as a `Literal`; it is the service rather than an error so that a
    caller reading a stored run's mode from an older row still gets an answer.
    """
    return LOCAL_ENGINE if mode == "local" else SERVICE_ENGINE


def local_mode_gaps() -> tuple[dict[str, str], ...]:
    """What `http` can do that `local` cannot, each with its consequence.

    Stated rather than discovered. None of these makes a *converted* case behave
    differently — the conversion profile never emits an operation the vendored
    runner lacks — so each is about what `local` mode cannot be *asked* for, not
    about a case silently running wrong.
    """
    return (
        {
            "capability": "browsers",
            "service": "chromium, firefox and webkit",
            "local": "chromium only",
            "consequence": (
                "a cross-browser run is not available in local mode; every case "
                "runs on Chromium whatever a request asks for."
            ),
        },
        {
            "capability": "human-in-the-loop",
            "service": "pauses on a login or CAPTCHA and waits for a person",
            "local": "none",
            "consequence": (
                "a case that meets an auth challenge fails as an environment "
                "error instead of waiting. It is never reported as passed."
            ),
        },
        {
            "capability": "locator resolution",
            "service": SERVICE_ENGINE.locator_resolution,
            "local": LOCAL_ENGINE.locator_resolution,
            "consequence": (
                "a selector that resolves to zero or several elements is a "
                "locator failure in local mode rather than being retried from "
                "another signal. The verdict is an automation error, not a "
                "statement about the application."
            ),
        },
        {
            "capability": "run persistence",
            "service": "its own database and evidence store, with retry and lease recovery",
            "local": "an evidence directory; the run record is Phase 1's own",
            "consequence": (
                "a local run cannot be resumed or retried by a worker, and its "
                "evidence is served by this API rather than the service."
            ),
        },
        {
            "capability": "load and security testing",
            "service": "k6 and OWASP ZAP, through the service's own endpoints",
            "local": "none",
            "consequence": (
                "local mode runs functional cases only. k6 and ZAP are reached "
                "through the execution service whatever EXECUTION_MODE says."
            ),
        },
    )


def local_vocabulary() -> dict[str, frozenset[str]]:
    """The vendored runner's action and assertion vocabulary.

    Read from `app.execution.contract`, which `tests/test_execution_contract.py`
    checks against the runner's own source, so this is the runner's vocabulary
    and not a second opinion about it.
    """
    return {
        "actions": frozenset(RUNNER_ACTIONS),
        "assertions": frozenset(RUNNER_EXPECTED_TYPES),
        "contract_version": frozenset({str(RUNNER_CONTRACT_VERSION)}),
    }
