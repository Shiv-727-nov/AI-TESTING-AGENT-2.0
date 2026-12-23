"""The execution service's request and result contract, named once.

The runner lives in another repository (`backend-execution` on
`dev-c-execution`) and is reached over HTTP. This module is the only place its
vocabulary is written down on our side: the endpoint, the request shape, the
result keys, the failure kinds and the action and assertion names it
dispatches.

**Why name it rather than import it.** Vendoring 500 lines we do not own would
fork them; importing them would make `playwright` a hard dependency of a
backend that never drives a browser. Naming the contract and *testing the
name against the runner's own source* keeps both repositories honest -
`tests/test_execution_contract.py` reads the runner through git and fails with
the drifted name, exactly as `tests/test_testgen_phase2_capabilities.py`
already does for the conversion profile.

Nothing here performs I/O, so the contract can be asserted against in a test
that touches neither the network nor a browser.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any
from urllib.parse import urlsplit

from app.contracts.assertions import LOCAL_ENGINE_NAME, aliases_of, executable_by

__all__ = [
    "EXECUTE_FUNCTIONAL_PATH",
    "RUNNER_ACTIONS",
    "RUNNER_ASSERT_ACTIONS",
    "RUNNER_CLICK_ACTIONS",
    "RUNNER_CONTRACT_VERSION",
    "RUNNER_EXPECTED_TYPES",
    "RUNNER_FILL_ACTIONS",
    "RUNNER_HOVER_ACTIONS",
    "RUNNER_NAVIGATE_ACTIONS",
    "RUNNER_PRESS_ACTIONS",
    "RUNNER_SCROLL_ACTIONS",
    "RUNNER_SELECT_ACTIONS",
    "RUNNER_WAIT_ACTIONS",
    "CaseResult",
    "FailureKind",
    "StepResult",
]

#: The one endpoint we use. `/execute/full` also runs k6, a ZAP scan and
#: auto-generated API tests, none of which this integration asks for.
EXECUTE_FUNCTIONAL_PATH = "/execute/functional"

#: The runner's own `RUNNER_CONTRACT_VERSION`. A response carrying a different
#: one is reported rather than interpreted: the keys below may have moved.
RUNNER_CONTRACT_VERSION = 2

# --- the action families, one named set each ----------------------------------
#
# **Named, not inlined, because a family is a thing other modules ask about.**
# The vendored runner publishes `NAVIGATE_ACTIONS`, `FILL_ACTIONS` and the rest
# as module constants and says why in its own comment: "so an integrating
# backend can import them and detect drift instead of parsing this file". These
# mirror those names one for one.
#
# Before this, `frozenset({"navigate", "goto", "open", "url"})` was written out
# by hand in `app/execution/configuration.py` and `app/execution/diagnosis.py`
# as well as here - four copies of one fact, three of which could drift from
# the runner silently, because only this module's copy is checked against it.

#: Actions that open a page. Asked about by configuration (a case whose first
#: step navigates needs no base URL) and by diagnosis (a failure on a
#: navigation is a different diagnosis from one on an interaction).
RUNNER_NAVIGATE_ACTIONS = frozenset({"navigate", "goto", "open", "url"})
RUNNER_FILL_ACTIONS = frozenset({"fill", "type", "input", "write", "enter"})
RUNNER_CLICK_ACTIONS = frozenset({"click", "press_button", "tap", "submit"})
RUNNER_WAIT_ACTIONS = frozenset({"wait", "wait_for", "delay", "sleep"})

#: The runner's own `ASSERT_ACTIONS`: the action names whose *step* is itself a
#: verification. Asked about separately because the result mapping has to tell
#: a step that checked something from a step that did something - a case can
#: carry its whole verification in such a step, and a passing one is a verified
#: assertion even though it is not labelled `Expected N`.
RUNNER_ASSERT_ACTIONS = frozenset({"assert", "verify", "expect", "check_text"})
RUNNER_SELECT_ACTIONS = frozenset({"select", "choose"})
RUNNER_PRESS_ACTIONS = frozenset({"press", "keypress", "keydown"})
RUNNER_HOVER_ACTIONS = frozenset({"hover"})
RUNNER_SCROLL_ACTIONS = frozenset({"scroll"})

#: Every action name the runner dispatches, including the synonyms. Phase 2
#: emits a subset (see `app.testgen.phase2.capabilities.PLAYWRIGHT_RUNNER`);
#: this is the whole set so drift in *either* direction is visible.
#:
#: **Composed from the families** rather than re-listed, so a synonym cannot be
#: in a family and absent from the whole set, or the reverse.
#: `tests/test_execution_contract.py` asserts this equals what the runner
#: actually dispatches, which is what makes the composition trustworthy rather
#: than merely tidy.
RUNNER_ACTIONS = (
    RUNNER_NAVIGATE_ACTIONS
    | RUNNER_FILL_ACTIONS
    | RUNNER_CLICK_ACTIONS
    | RUNNER_WAIT_ACTIONS
    | RUNNER_ASSERT_ACTIONS
    | RUNNER_SELECT_ACTIONS
    | RUNNER_PRESS_ACTIONS
    | RUNNER_HOVER_ACTIONS
    | RUNNER_SCROLL_ACTIONS
)

#: Every assertion type the *vendored local* runner evaluates, synonyms
#: included.
#:
#: **Derived from `app.contracts.assertions`, not re-listed.** It used to be a
#: literal set, and a literal set is how a vocabulary acquires a hole: the
#: registry, this set and the conversion profile were three lists of the same
#: fact, so a claim the registry knew about and this set did not was quietly
#: expressed as its nearest neighbour. One declaration, read in every stage,
#: is what makes that impossible rather than merely unlikely.
#:
#: The local engine is a strict subset of the service engine - see
#: `app.execution.parity` - so this is the narrower of the two vocabularies and
#: the one a `local` run may emit.
RUNNER_EXPECTED_TYPES = frozenset(
    alias for name in executable_by(LOCAL_ENGINE_NAME) for alias in aliases_of(name)
)


class FailureKind(StrEnum):
    """Whose problem a failed case is, in the runner's own words.

    The runner classifies each failure, which is what lets a result be mapped
    without guessing from an error string. A response that carries no kind -
    an older runner - is `UNCLASSIFIED`, and
    `app.execution.mapping` refuses to call such a case passed or failed.
    """

    #: The application disagreed with the test: the assertion is the finding.
    ASSERTION_FAILED = "assertion_failed"
    #: The test could not find or act on what it named. Not a defect in the
    #: application, and never reported as one.
    AUTOMATION_ERROR = "automation_error"
    #: Neither: navigation, the browser or the network.
    ENVIRONMENT_ERROR = "environment_error"
    #: The runner reported a failure without saying what kind.
    UNCLASSIFIED = "unclassified"

    @classmethod
    def read(cls, value: Any) -> FailureKind:
        try:
            return cls(str(value))
        except ValueError:
            return cls.UNCLASSIFIED


#: Failure codes the runner emits that mean "the automation could not identify
#: the element the case named". Kept as data because the mapping distinguishes
#: them from an application defect and the report explains them to a human.
LOCATOR_CODES = frozenset(
    {"locator_not_found", "locator_ambiguous", "missing_target", "selector_invalid"}
)

#: Codes meaning the runner was asked for something it does not implement.
UNSUPPORTED_CODES = frozenset({"unsupported_action", "unsupported_assertion"})


@dataclass(frozen=True)
class StepResult:
    """One step or assertion as the runner reported it."""

    #: `1`-based for a step, `"Expected 1"` for an assertion - the runner's own
    #: labels, kept verbatim so a diagnostic points at what it describes.
    step: str
    action: str
    status: str
    error: str | None = None
    kind: str | None = None
    code: str | None = None
    selector: str | None = None
    candidates: int | None = None

    @property
    def passed(self) -> bool:
        return self.status == "passed"

    @classmethod
    def read(cls, payload: Any) -> StepResult:
        data = payload if isinstance(payload, dict) else {}
        candidates = data.get("candidates")
        return cls(
            step=str(data.get("step", "")),
            action=str(data.get("action", "")),
            status=str(data.get("status", "")),
            error=_text(data.get("error")),
            kind=_text(data.get("kind")),
            code=_text(data.get("code")),
            selector=_text(data.get("selector")),
            candidates=candidates if _is_count(candidates) else None,
        )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "step": self.step,
            "action": self.action,
            "status": self.status,
        }
        for key in ("error", "kind", "code", "selector", "candidates"):
            value = getattr(self, key)
            if value is not None:
                payload[key] = value
        return payload


@dataclass(frozen=True)
class CaseResult:
    """One case as the runner reported it, read into our own types.

    Parsed defensively: a field the runner stops sending becomes `None` rather
    than raising, because a changed contract must be *reported* by the mapping
    and not crash the run that discovered it.
    """

    test_id: str
    status: str
    name: str = ""
    steps: tuple[StepResult, ...] = ()
    screenshots: tuple[str, ...] = ()
    evidence_dir: str = ""
    error: str | None = None
    failure_kind: FailureKind | None = None
    failure_code: str | None = None
    failure_step: str | None = None
    failure_selector: str | None = None
    failure_candidates: int | None = None
    #: Where the runner serves this case's evidence (R-R4): trace, network
    #: and console logs and stored artifacts, by name. URLs, not the runner
    #: host's directory, so they mean something on another machine.
    evidence_links: tuple[tuple[str, str], ...] = ()
    contract_version: int | None = None
    #: Anything the response carried that this contract does not name. Kept so
    #: an unexpected key is visible in a diagnostic rather than dropped.
    unknown_keys: tuple[str, ...] = field(default_factory=tuple)

    KNOWN_KEYS = frozenset(
        {
            "test_id",
            "id",
            "name",
            "status",
            "steps",
            "screenshots",
            "evidence_dir",
            "error",
            "failure",
            "video_url",
            "runner_contract_version",
            "trace_url",
            "network_logs_url",
            "console_errors_url",
            "artifacts",
        }
    )

    @property
    def reported_passed(self) -> bool:
        """What the runner said. Never on its own a reason to record a pass."""
        return self.status == "passed"

    @property
    def failed_steps(self) -> tuple[StepResult, ...]:
        return tuple(step for step in self.steps if not step.passed)

    @classmethod
    def read(cls, payload: Any, *, fallback_test_id: str = "") -> CaseResult:
        data = payload if isinstance(payload, dict) else {}
        failure = data.get("failure") if isinstance(data.get("failure"), dict) else {}
        steps = data.get("steps")
        screenshots = data.get("screenshots")
        version = data.get("runner_contract_version")
        candidates = failure.get("candidates")
        return cls(
            test_id=str(data.get("test_id") or data.get("id") or fallback_test_id),
            status=str(data.get("status", "")),
            name=str(data.get("name", "")),
            steps=tuple(
                StepResult.read(step) for step in (steps if isinstance(steps, list) else [])
            ),
            screenshots=tuple(
                str(shot) for shot in (screenshots if isinstance(screenshots, list) else [])
            ),
            evidence_dir=str(data.get("evidence_dir", "")),
            error=_text(data.get("error")),
            failure_kind=FailureKind.read(failure["kind"]) if "kind" in failure else None,
            failure_code=_text(failure.get("code")),
            failure_step=_text(failure.get("step")),
            failure_selector=_text(failure.get("selector")),
            failure_candidates=(
                candidates if _is_count(candidates) else _step_candidates(data.get("steps"))
            ),
            evidence_links=_evidence_links(data),
            contract_version=version if _is_count(version) else None,
            unknown_keys=tuple(sorted(set(data) - cls.KNOWN_KEYS)),
        )


def _is_count(value: Any) -> bool:
    """A match count: an int, not a bool (JSON `true` is an `int` in Python)."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _step_candidates(steps: Any) -> int | None:
    """A failed step's own match count, for a runner that put it there (R-R4)."""
    for step in steps if isinstance(steps, list) else []:
        if isinstance(step, dict) and step.get("status") == "failed":
            value = step.get("candidates")
            if _is_count(value):
                return value
    return None


_MAX_LINKS = 20
_MAX_LINK_NAME = 64
_MAX_LINK_URL = 2048


def _safe_link(url: str) -> bool:
    """An absolute http(s) URL, or a path on the execution service itself.

    `//host/x` and `/\\host/x` are refused: a browser reads both as another
    origin, so a "service-relative" link must start with exactly one `/`.
    Whitespace and control characters are refused outright.
    """
    if len(url) > _MAX_LINK_URL or any(ch.isspace() or ord(ch) < 32 for ch in url):
        return False
    if url.startswith(("http://", "https://")):
        return bool(urlsplit(url).netloc)
    return url.startswith("/") and not url.startswith(("//", "/\\"))


def _evidence_links(data: dict[str, Any]) -> tuple[tuple[str, str], ...]:
    """Named evidence URLs from a result, http(s) or service-relative only."""
    links: list[tuple[str, str]] = []

    def add(name: str, url: Any) -> None:
        text = _text(url)
        if not text or not _safe_link(text) or len(links) >= _MAX_LINKS:
            return
        name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)[:_MAX_LINK_NAME] or "artifact"
        names = {existing for existing, _ in links}
        unique, n = name, 2
        while unique in names:
            unique, n = f"{name}_{n}", n + 1
        links.append((unique, text))

    for key in ("trace_url", "network_logs_url", "console_errors_url", "video_url"):
        add(key.removesuffix("_url"), data.get(key))
    artifacts = data.get("artifacts")
    for artifact in artifacts if isinstance(artifacts, list) else []:
        if isinstance(artifact, dict) and artifact.get("kind") != "screenshot":
            add(
                str(artifact.get("kind") or artifact.get("name") or "artifact"),
                artifact.get("public_url"),
            )
    return tuple(links)


def _text(value: Any) -> str | None:
    """A non-empty string, or `None`. Never the string `"None"`."""
    if value is None:
        return None
    text = str(value).strip()
    return text or None
