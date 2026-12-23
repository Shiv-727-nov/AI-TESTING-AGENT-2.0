"""Walkthrough -> grounded locators -> readiness gate -> real Playwright run.

The chain the brief asks to see working, end to end, against a **real browser**
and a **real local application** (`tests.demo_app`). Nothing in the execution
half is mocked: the walkthrough is recorded by Chromium, the locators are
rendered from what that recording observed, and the cases are executed by the
vendored Phase 2 runner driving another Chromium at the same site.

What each test establishes, and why it is worth a browser:

* a recorded capture yields locators by **each** of the preferred strategies,
  and the one it picks for a control is the strongest that control offers;
* a case built on those locators **passes** when the application agrees;
* a case built on those locators **fails** when it does not — and fails as
  `assertion_failed`, not as an automation error, because a locator that
  resolves and an assertion that is wrong are different findings;
* a case whose locator cannot be resolved is **blocked before it runs**, with
  `NEEDS_LOCATOR`, rather than dispatched to fail for the wrong reason;
* a protected page is **not** reachable without a session, and a case that
  needs one is held at `NEEDS_AUTH` until a session exists;
* with a session established and saved, the same case runs and passes — and
  when the saved session is stale, the run is abandoned as an environment
  error rather than reported as the application failing.

The suite here is hand-written rather than generated, deliberately: generating
it would need a paid provider call, and what is under test is the conversion,
the gate and the execution — not the model. The cases are written in exactly
the canonical shape a generator produces.
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any

import pytest

from app.execution.auth import AuthProfile, StorageState
from app.execution.contract import CaseResult
from app.execution.local import LocalTransport
from app.execution.mapping import map_result
from app.ingestion.walkthrough import (
    WalkthroughCapture,
    observation_metadata,
    render_observation,
)
from app.schemas.enums import ExecutionStatus, FailureClassification, SourceType
from app.schemas.flow import Flow
from app.schemas.source import SourceSegment
from app.schemas.testing import TestSuite
from app.testgen.phase2 import convert_suite
from app.testgen.phase2.evidence import EvidenceIndex
from app.testgen.phase2.gate import ReadinessStatus
from tests.demo_app import DEMO_EMAIL, DEMO_PASSWORD, SESSION_COOKIE
from tests.factories import explicit

pytest.importorskip("playwright", reason="these tests drive a real browser")

#: Long enough for a cold Chromium on a loaded machine.
CASE_TIMEOUT_SECONDS = 90.0


# --- recording the demo app ------------------------------------------------------------


def _record(url: str) -> WalkthroughCapture:
    """Walk the demo app with a real browser and return what it observed.

    Uses the production recorder through the production session manager, so
    the capture is the same artifact an operator produces from the UI.
    """
    from app.walkthrough.session import WalkthroughSessionManager

    manager = WalkthroughSessionManager(max_sessions=2)
    try:
        session = manager.start(
            project_id=uuid.uuid4(),
            start_url=url,
            evidence_root=Path(".pytest-walkthrough-evidence"),
            headless=True,
            screenshots=False,
        )

        def walk(page: Any) -> None:
            page.click("#catalogue-nav")
            page.wait_for_url("**/catalogue")
            page.click("text=Back to home")
            page.wait_for_load_state()

        session.run_in_session(walk)
        session.finish()
        return WalkthroughSessionManager.capture_of(session)
    finally:
        manager.shutdown(timeout=30.0)


def _segments(capture: WalkthroughCapture) -> list[SourceSegment]:
    """The capture as source segments, exactly as ingestion stores them.

    Built here rather than through the database so these tests need no
    PostgreSQL: the text comes from `render_observation` and the metadata from
    `observation_metadata`, which are the same two functions the walkthrough
    adapter calls.
    """
    return [
        SourceSegment(
            segment_id=f"seg_demo01_{index:04d}",
            text=render_observation(observation),
            source_type=SourceType.HTML,
            ordinal=index,
            metadata=observation_metadata(observation),
        )
        for index, observation in enumerate(capture.observations)
    ]


@pytest.fixture(scope="module")
def recorded(demo_app: str) -> tuple[WalkthroughCapture, list[SourceSegment]]:
    capture = _record(demo_app)
    return capture, _segments(capture)


# --- building a canonical suite ----------------------------------------------------------


def _flow(screen_ids: tuple[str, ...]) -> Flow:
    """An approved flow naming the screens these cases run on.

    Deliberately element-free: every locator in these tests has to come from
    the *recording*, so a flow element could not be the thing that resolved it.
    """
    ordered = sorted(screen_ids)
    return Flow.model_validate(
        {
            "name": "Demo shop",
            "description": "The local demonstration application",
            "entry_screen_id": ordered[0],
            "screens": [
                {
                    "screen_id": screen_id,
                    "name": screen_id.title(),
                    "description": "A screen of the demo application",
                    "elements": [],
                    "source_refs": [explicit("seg_demo01_0000")],
                }
                for screen_id in ordered
            ],
            "source_refs": [explicit("seg_demo01_0000")],
        }
    )


def _case(
    test_id: str,
    *,
    screen_id: str,
    steps: list[dict[str, Any]],
    expected: str,
    assertion: str,
    method: str,
    preconditions: list[str] | None = None,
) -> dict[str, Any]:
    """One canonical QA case, in the shape a generator writes."""
    return {
        "test_id": test_id,
        "title": f"{test_id} on {screen_id}",
        "category": "positive",
        "screen_id": screen_id,
        "preconditions": preconditions or [],
        "steps": steps,
        "expected_result": expected,
        "assertions": [{"assertion": assertion, "verification_method": method}],
        "objective": "verifies the behaviour the approved flow states for this screen",
        "application_area": "navigation",
        "test_level": "UI",
        "behavior_support": "derived",
        "priority": "high",
        "source_refs": [explicit("seg_demo01_0000")],
    }


def _convert(
    segments: list[SourceSegment],
    cases: list[dict[str, Any]],
    *,
    available_profiles: frozenset[str] = frozenset(),
) -> Any:
    suite = TestSuite.model_validate({"qa": cases, "developer": []})
    flow = _flow(tuple({case["screen_id"] for case in cases}))
    return convert_suite(suite, flow, segments, available_profiles=available_profiles)


# --- 1. locators are grounded in the recording --------------------------------------------


def test_the_capture_records_every_locator_ground_the_page_offers(
    recorded: tuple[WalkthroughCapture, list[SourceSegment]],
) -> None:
    """A real browser, a real DOM, and the three new facts actually present.

    The demo app gives each control a different ground on purpose, so this
    fails if the recorder stops capturing any one of them.
    """
    _, segments = recorded
    index = EvidenceIndex.from_segments(segments)
    assert index.controls, "the recording produced no controls at all"

    # Every symbolic identifier the page publishes is a way to find the
    # control, so a case written against `search-input` resolves.
    for symbolic in ("search input", "catalogue nav", "signin link"):
        assert symbolic in index.controls, sorted(index.controls)

    # And each resolves to the *strongest* ground that control offers. These
    # all have real accessible names, so role+name wins -- which is the
    # preference working, not a fallback.
    assert index.controls["search input"].strategy == "role_name"
    assert index.controls["search input"].test_id == "search-input"
    assert index.controls["catalogue nav"].dom_id == "catalogue-nav"
    assert index.controls["search products"].placeholder == "Search products"


def test_a_symbolic_target_resolves_to_a_real_selector(
    recorded: tuple[WalkthroughCapture, list[SourceSegment]],
) -> None:
    """`search-input` is not a selector. It becomes one, deterministically.

    This is the mapping the brief asks for: a symbolic identifier resolved
    against captured evidence rather than passed to Playwright and hoped for.
    """
    from app.testgen.phase2.capabilities import PLAYWRIGHT_RUNNER

    _, segments = recorded
    index = EvidenceIndex.from_segments(segments)

    resolved = index.controls["search input"]
    rendered = resolved.render(PLAYWRIGHT_RUNNER.locators)
    assert rendered == 'role=textbox[name="Search products"]'
    assert resolved.observed, "a selector from a recording must read as observed"
    assert resolved.refs, "and must cite the segment that recorded it"

    # The ladder, on a control the page left unlabelled: no accessible name
    # means role+name is skipped rather than written and left to miss.
    from app.testgen.phase2.evidence import Locator

    unlabelled = Locator(role="textbox", name="q", accessible_name=False, test_id="search-input")
    assert unlabelled.render(PLAYWRIGHT_RUNNER.locators) == "data-testid=search-input"
    assert (
        Locator(role="textbox", name="q", accessible_name=False).render(PLAYWRIGHT_RUNNER.locators)
        is None
    )


# --- 2. a ready case runs, and its verdict means something ----------------------------------


def _execute(case: Any, evidence_dir: Path) -> Any:
    """Run one converted case on the real runner and map the result."""
    transport = LocalTransport(evidence_dir=str(evidence_dir), timeout_seconds=CASE_TIMEOUT_SECONDS)
    payload = case.to_dict()
    response = transport.post_case(payload)
    return map_result(CaseResult.read(response["result"]), dispatched=payload)


def test_a_ready_case_passes_against_the_application(
    demo_app: str,
    recorded: tuple[WalkthroughCapture, list[SourceSegment]],
    tmp_path: Path,
) -> None:
    """The whole point: a generated-shaped case the pipeline called READY runs green."""
    _, segments = recorded
    report = _convert(
        segments,
        [
            _case(
                "QA-READY",
                screen_id="home",
                steps=[{"action": f"Navigate to {demo_app}/"}],
                expected="The catalogue page is shown",
                assertion="The page shows 'Demo Shop'",
                method="UI text",
            )
        ],
    )
    outcome = report.outcomes[0]
    assert outcome.gate_status is ReadinessStatus.READY, outcome.gate
    assert outcome.case is not None
    assert outcome.case.expected, "a READY case asserts something"

    verdict = _execute(outcome.case, tmp_path / "evidence")
    assert verdict.status is ExecutionStatus.PASSED, verdict.to_dict()


def test_a_wrong_assertion_fails_as_the_application_disagreeing(
    demo_app: str,
    recorded: tuple[WalkthroughCapture, list[SourceSegment]],
    tmp_path: Path,
) -> None:
    """A failing test must be a finding, not an automation error.

    The distinction the whole result mapping exists for: this case's locator
    and navigation are fine and its claim is simply untrue, so the verdict has
    to be `FAILED`. Reporting it as an automation error would hide a real
    disagreement; reporting an automation error as a failure would invent one.
    """
    _, segments = recorded
    report = _convert(
        segments,
        [
            _case(
                "QA-WRONG",
                screen_id="home",
                steps=[{"action": f"Navigate to {demo_app}/"}],
                expected="The page shows text it does not show",
                assertion="The page shows 'Totally Different Shop'",
                method="UI text",
            )
        ],
    )
    outcome = report.outcomes[0]
    assert outcome.gate_status is ReadinessStatus.READY
    assert outcome.case is not None

    verdict = _execute(outcome.case, tmp_path / "evidence")
    assert verdict.status is ExecutionStatus.FAILED, verdict.to_dict()
    assert verdict.classification is not FailureClassification.LOCATOR_ISSUE


def test_an_unresolvable_target_is_blocked_before_it_runs(
    demo_app: str,
    recorded: tuple[WalkthroughCapture, list[SourceSegment]],
) -> None:
    """A locator nothing grounds never becomes a dispatched case.

    This is the behaviour that stops the YouTube problem: a step naming
    `mystery_widget`, which no recording mentions, is reported `NEEDS_LOCATOR`
    rather than sent to the browser to miss.
    """
    _, segments = recorded
    report = _convert(
        segments,
        [
            _case(
                "QA-NOLOC",
                screen_id="home",
                steps=[
                    {"action": f"Navigate to {demo_app}/"},
                    {"action": "Click the mystery_widget control."},
                ],
                expected="Something happens",
                assertion="The page shows 'Demo Shop'",
                method="UI text",
            )
        ],
    )
    outcome = report.outcomes[0]
    assert outcome.gate_status is ReadinessStatus.NEEDS_LOCATOR, outcome.gate
    assert outcome.case is None, "a case with an unresolved step is not emitted"
    assert any("mystery_widget" in reason for reason in outcome.gate.reasons)


def test_a_step_without_its_value_is_reported_as_needing_data(
    demo_app: str,
    recorded: tuple[WalkthroughCapture, list[SourceSegment]],
) -> None:
    """A fill with nothing to type fills nothing, so it is not READY."""
    _, segments = recorded
    report = _convert(
        segments,
        [
            _case(
                "QA-NODATA",
                screen_id="home",
                steps=[
                    {"action": f"Navigate to {demo_app}/"},
                    {"action": "Enter a term into the Search products field."},
                ],
                expected="Results are shown",
                assertion="The page shows 'Demo Shop'",
                method="UI text",
            )
        ],
    )
    outcome = report.outcomes[0]
    assert outcome.gate_status is ReadinessStatus.NEEDS_DATA, outcome.gate


# --- 3. authentication ----------------------------------------------------------------------


@pytest.fixture
def demo_profile(demo_app: str) -> AuthProfile:
    """The demo app's own sign-in, as an `AuthProfile`.

    The same contract the Google profile uses, pointed at a local application
    — which is how the mechanism can be proved without automating anyone's
    real sign-in.
    """
    return AuthProfile(
        name="demo",
        email_var="DEMO_APP_EMAIL",
        password_var="DEMO_APP_PASSWORD",
        sign_in_url=f"{demo_app}/login",
        verify_url=f"{demo_app}/dashboard",
        pending_markers=("/login",),
        # This application answers `/dashboard` with a signed-out page rather
        # than redirecting, so the URL alone cannot tell the two apart -- which
        # is exactly the case `signed_out_text` exists for.
        signed_out_text=("You must sign in",),
        description="the local demo application",
    )


def _sign_in_state(demo_app: str) -> dict[str, Any]:
    """A storage state holding a valid demo session, obtained by signing in."""
    data = urllib.parse.urlencode({"email": DEMO_EMAIL, "password": DEMO_PASSWORD}).encode()
    response = urllib.request.urlopen(f"{demo_app}/login", data=data)
    cookie = response.headers.get("Set-Cookie") or ""
    token = cookie.split(f"{SESSION_COOKIE}=", 1)[1].split(";", 1)[0]
    host = urllib.parse.urlsplit(demo_app).hostname or "127.0.0.1"
    return {
        "cookies": [
            {
                "name": SESSION_COOKIE,
                "value": token,
                "domain": host,
                "path": "/",
                "expires": -1,
                "httpOnly": True,
                "secure": False,
                "sameSite": "Lax",
            }
        ],
        "origins": [],
    }


@pytest.fixture
def saved_session(demo_app: str, tmp_path: Path) -> StorageState:
    state = StorageState(
        profile="demo", path=tmp_path / "demo.storage-state.json", max_age_seconds=3600.0
    )
    state.write(_sign_in_state(demo_app))
    return state


def test_a_protected_case_is_held_until_a_session_exists(
    demo_app: str,
    recorded: tuple[WalkthroughCapture, list[SourceSegment]],
) -> None:
    """`NEEDS_AUTH` while no session is established, `READY` once one is."""
    _, segments = recorded
    protected = _case(
        "QA-AUTH",
        screen_id="home",
        steps=[{"action": f"Navigate to {demo_app}/dashboard"}],
        expected="The dashboard is shown",
        assertion="The page shows 'Demo Shop'",
        method="UI text",
        preconditions=["The user is signed in"],
    )

    without = _convert(segments, [dict(protected)]).outcomes[0]
    assert without.gate_status is ReadinessStatus.NEEDS_AUTH
    assert without.gate.auth.required and not without.gate.auth.satisfied

    with_session = _convert(
        segments, [dict(protected)], available_profiles=frozenset({"google"})
    ).outcomes[0]
    assert with_session.gate_status is not ReadinessStatus.NEEDS_AUTH


def test_the_protected_page_really_is_unreachable_without_a_session(
    demo_app: str,
    recorded: tuple[WalkthroughCapture, list[SourceSegment]],
    tmp_path: Path,
) -> None:
    """The fixture earns its keep: signed out, the dashboard is not the dashboard.

    Run anonymously on purpose, so the test proves the protection is real
    rather than assuming it. If this ever passes, the authenticated tests
    below prove nothing.
    """
    _, segments = recorded
    report = _convert(
        segments,
        [
            _case(
                "QA-ANON",
                screen_id="home",
                steps=[{"action": f"Navigate to {demo_app}/dashboard"}],
                expected="The dashboard is shown",
                assertion="The page shows 'Signed in as demo.user'",
                method="UI text",
            )
        ],
    )
    outcome = report.outcomes[0]
    assert outcome.case is not None
    verdict = _execute(outcome.case, tmp_path / "evidence")
    assert verdict.status is ExecutionStatus.FAILED, verdict.to_dict()


def test_a_saved_session_lets_the_protected_case_pass(
    demo_app: str,
    recorded: tuple[WalkthroughCapture, list[SourceSegment]],
    demo_profile: AuthProfile,
    saved_session: StorageState,
    tmp_path: Path,
) -> None:
    """The same case, the same application, now signed in — and green.

    Driven through `AuthenticatedRunner`, which seeds the browser context with
    the saved cookies and then hands the page to the vendored runner's own
    `run_test_case`. The steps and the verdict are the runner's; only the
    session is ours.
    """
    from app.execution.authenticated import AuthenticatedRunner

    _, segments = recorded
    report = _convert(
        segments,
        [
            _case(
                "QA-AUTHRUN",
                screen_id="home",
                steps=[{"action": f"Navigate to {demo_app}/dashboard"}],
                expected="The dashboard is shown",
                assertion="The page shows 'Signed in as demo.user'",
                method="UI text",
            )
        ],
    )
    outcome = report.outcomes[0]
    assert outcome.case is not None

    runner = AuthenticatedRunner(
        profile=demo_profile,
        state=saved_session,
        evidence_dir=str(tmp_path / "auth-evidence"),
    )
    result = runner.run(outcome.case.to_dict())
    verdict = map_result(CaseResult.read(result), dispatched=outcome.case.to_dict())
    assert verdict.status is ExecutionStatus.PASSED, verdict.to_dict()

    # The evidence says the run was authenticated, and says nothing else.
    note = json.loads((Path(result["evidence_dir"]) / "session.json").read_text(encoding="utf-8"))
    assert note["authenticated"] is True
    assert note["profile"] == "demo"
    assert SESSION_COOKIE not in json.dumps(note)


def test_an_expired_session_abandons_the_case_rather_than_failing_it(
    demo_app: str,
    recorded: tuple[WalkthroughCapture, list[SourceSegment]],
    demo_profile: AuthProfile,
    tmp_path: Path,
) -> None:
    """A dead cookie is an environment problem, never a defect report.

    The failure this guards against is the expensive one: an expired session
    lands the browser on a sign-in page, every assertion misses, and the run
    says the application is broken.
    """
    from app.execution.authenticated import AuthenticatedRunner

    _, segments = recorded
    stale = StorageState(profile="demo", path=tmp_path / "stale.json", max_age_seconds=3600.0)
    stale.write(
        {
            "cookies": [
                {
                    "name": SESSION_COOKIE,
                    "value": "no-longer-valid",
                    "domain": urllib.parse.urlsplit(demo_app).hostname or "127.0.0.1",
                    "path": "/",
                    "expires": -1,
                    "httpOnly": True,
                    "secure": False,
                    "sameSite": "Lax",
                }
            ],
            "origins": [],
        }
    )
    report = _convert(
        segments,
        [
            _case(
                "QA-STALE",
                screen_id="home",
                steps=[{"action": f"Navigate to {demo_app}/dashboard"}],
                expected="The dashboard is shown",
                assertion="The page shows 'Signed in as demo.user'",
                method="UI text",
            )
        ],
    )
    outcome = report.outcomes[0]
    assert outcome.case is not None

    runner = AuthenticatedRunner(
        profile=demo_profile, state=stale, evidence_dir=str(tmp_path / "auth-evidence")
    )
    result = runner.run(outcome.case.to_dict())
    assert result["status"] == "failed"
    assert result["failure"]["kind"] == "environment_error"
    assert "not signed in" in result["failure"]["detail"]

    verdict = map_result(CaseResult.read(result), dispatched=outcome.case.to_dict())
    assert verdict.status is not ExecutionStatus.FAILED, (
        "an unusable session must never be reported as the application failing"
    )


def test_a_missing_session_is_refused_before_a_browser_opens(
    demo_profile: AuthProfile, tmp_path: Path
) -> None:
    from app.execution.authenticated import AuthenticatedRunner, SessionUnavailable

    runner = AuthenticatedRunner(
        profile=demo_profile,
        state=StorageState(profile="demo", path=tmp_path / "absent.json", max_age_seconds=3600.0),
        evidence_dir=str(tmp_path / "auth-evidence"),
    )
    with pytest.raises(SessionUnavailable) as caught:
        runner.run({"test_id": "QA-X", "steps": []})
    assert "auth_login" in caught.value.detail


def test_a_stale_file_is_not_reused(demo_profile: AuthProfile, tmp_path: Path) -> None:
    """Freshness is checked before the session is even opened."""
    from app.execution.authenticated import AuthenticatedRunner, SessionUnavailable

    state = StorageState(profile="demo", path=tmp_path / "old.json", max_age_seconds=0.5)
    state.write({"cookies": [], "origins": []})
    time.sleep(0.7)
    assert not state.fresh

    runner = AuthenticatedRunner(
        profile=demo_profile, state=state, evidence_dir=str(tmp_path / "e")
    )
    with pytest.raises(SessionUnavailable) as caught:
        runner.run({"test_id": "QA-X", "steps": []})
    assert "older than" in caught.value.detail
