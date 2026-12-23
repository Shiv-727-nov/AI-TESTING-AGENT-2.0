"""A control resolves on its own screen, and an outcome on the destination.

Two defects, one shape: the conversion built **one** locator index, for the
screen a case starts on, and consulted a capture-wide name index to describe
it.

* **Screen scoping.** `EvidenceIndex.controls` is keyed by accessible name
  across the whole capture, with no screen in the key. An application with a
  "Sign in" link on the landing page and a "Sign in" button on the form had one
  entry under `sign in`, and whichever won the key was appended to *every*
  screen declaring an element of that name. The login screen - which has
  exactly one "Sign in", the button - acquired the link as well, and its own
  unambiguous name became `ambiguous_locator`.
* **Navigation context.** The runner evaluates a case's `expected` entries
  after all its steps, against whatever screen they left the browser on. They
  were resolved against the screen the case *started* on, so a case that
  clicked "Sign in" asserted that the link it had just left was still visible.

The fixture below is built to collide on purpose: "Sign in", "Home" and
"Submit" each appear on two screens with two different roles, which is what
real applications do. Nothing here is specific to the fixture that found the
defect.
"""

from __future__ import annotations

import pytest

from app.schemas.flow import Flow
from app.schemas.source import SourceSegment
from app.schemas.testing import TestSuite
from app.testgen.phase2 import convert_suite
from app.testgen.phase2.convert import FallbackTarget
from app.testgen.phase2.evidence import EvidenceIndex, LocatorIndex
from app.testgen.phase2.problems import ProblemKind

HOST = "https://collide.test"
PREFIX = "seg_collide_"


def _ref(segment_id: str) -> dict:
    return {"segment_id": segment_id, "confidence": "explicit", "inference_reason": None}


def _screen_segment(ordinal: int, key: str, title: str, controls, links, path: str) -> dict:
    """A walkthrough screen observation, in the shape the adapter writes."""
    field_text = ", ".join(
        f"{name} ({input_type})" for role, name, input_type in controls if input_type
    )
    button_text = ", ".join(name for role, name, _ in controls if role == "button")
    link_text = ", ".join(links)
    return {
        "segment_id": f"{PREFIX}{ordinal:04d}",
        "text": (
            f'Screen "{title}" at {path}. Headings: {title}.'
            + (f" Fields: {field_text}." if field_text else "")
            + (f" Buttons: {button_text}." if button_text else "")
            + (f" Links: {link_text}." if link_text else "")
        ),
        "source_type": "html",
        "ordinal": ordinal,
        "metadata": {
            "input_format": "walkthrough",
            "observation_kind": "screen",
            "observation_index": ordinal,
            "url": f"{HOST}{path}",
            "screen_key": key,
            "control_count": len(controls),
            "controls": [
                {"role": role, "name": name, **({"input_type": t} if t else {})}
                for role, name, t in controls
            ],
            "links": [{"role": "link", "name": name} for name in links],
        },
    }


#: Three screens. "Sign in" is a *link* on `home` and a *button* on `login`;
#: "Submit" is a button on `login` and a link on `done`. Both collisions are
#: ordinary: an application routinely labels a navigation and the action it
#: leads to with the same words.
SEGMENTS = [
    _screen_segment(0, "home", "Welcome", [], ["Sign in", "Help"], "/"),
    _screen_segment(
        1,
        "login",
        "Sign in",
        [
            ("textbox", "Email", "email"),
            ("textbox", "Password", "password"),
            ("button", "Sign in", ""),
            ("button", "Submit", ""),
        ],
        ["Help"],
        "/login",
    ),
    _screen_segment(2, "done", "Welcome back", [], ["Submit", "Sign out"], "/dashboard"),
]


def _flow() -> Flow:
    def element(role: str, name: str, element_type: str, segment: str) -> dict:
        return {
            "element_id": f"{role}-{name.lower().replace(' ', '-')}",
            "label": name,
            "element_type": element_type,
            "required": None,
            "validations": [],
            "source_refs": [_ref(segment)],
        }

    return Flow.model_validate(
        {
            "schema_version": 1,
            "name": "Colliding names",
            "entry_screen_id": "home",
            "screens": [
                {
                    "screen_id": "home",
                    "name": "Welcome",
                    "elements": [
                        element("link", "Sign in", "link", f"{PREFIX}0000"),
                        element("link", "Help", "link", f"{PREFIX}0000"),
                    ],
                    "actions": [
                        {
                            "action_id": "click-sign-in",
                            "element_id": "link-sign-in",
                            "description": 'On screen "home" the user clicks the "Sign in" link.',
                            "outcome": None,
                            "source_refs": [_ref(f"{PREFIX}0000")],
                        }
                    ],
                    "rules": [],
                    "source_refs": [_ref(f"{PREFIX}0000")],
                },
                {
                    "screen_id": "login",
                    "name": "Sign in",
                    "elements": [
                        element("textbox", "Email", "email_input", f"{PREFIX}0001"),
                        element("textbox", "Password", "password_input", f"{PREFIX}0001"),
                        element("button", "Sign in", "button", f"{PREFIX}0001"),
                        element("button", "Submit", "button", f"{PREFIX}0001"),
                    ],
                    "actions": [
                        {
                            "action_id": "click-submit",
                            "element_id": "button-submit",
                            "description": 'On screen "login" the user clicks the "Submit" button.',
                            "outcome": None,
                            "source_refs": [_ref(f"{PREFIX}0001")],
                        }
                    ],
                    "rules": [],
                    "source_refs": [_ref(f"{PREFIX}0001")],
                },
                {
                    "screen_id": "done",
                    "name": "Welcome back",
                    "elements": [
                        element("link", "Submit", "link", f"{PREFIX}0002"),
                        element("link", "Sign out", "link", f"{PREFIX}0002"),
                    ],
                    "actions": [],
                    "rules": [],
                    "source_refs": [_ref(f"{PREFIX}0002")],
                },
            ],
            "navigation": [
                {
                    "from_screen_id": "home",
                    "to_screen_id": "login",
                    "action_id": "click-sign-in",
                    "condition": None,
                    "source_refs": [_ref(f"{PREFIX}0000")],
                },
                {
                    "from_screen_id": "login",
                    "to_screen_id": "done",
                    "action_id": "click-submit",
                    "condition": None,
                    "source_refs": [_ref(f"{PREFIX}0001")],
                },
            ],
            "rules": [],
            "source_refs": [_ref(f"{PREFIX}{i:04d}") for i in range(3)],
        }
    )


@pytest.fixture
def segments() -> list[SourceSegment]:
    return [SourceSegment.model_validate(entry) for entry in SEGMENTS]


@pytest.fixture
def flow() -> Flow:
    return _flow()


def _index(flow: Flow, segments: list[SourceSegment], screen_id: str) -> LocatorIndex:
    screen = next(s for s in flow.screens if s.screen_id == screen_id)
    return LocatorIndex.build(screen, flow, EvidenceIndex.from_segments(segments))


# --- 1. a screen's controls come from that screen ------------------------------


@pytest.mark.parametrize(
    ("screen_id", "name", "role"),
    [
        ("home", "Sign in", "link"),
        ("login", "Sign in", "button"),
        ("login", "Submit", "button"),
        ("done", "Submit", "link"),
    ],
)
def test_a_colliding_name_resolves_to_its_own_screens_control(
    flow, segments, screen_id, name, role
) -> None:
    """The defect, in both directions.

    Each of these resolved to whichever control happened to hold the
    capture-wide key, and the screen that lost acquired a second control of the
    same name with the wrong role - which made its own name ambiguous.
    """
    locator, ambiguous = _index(flow, segments, screen_id).declared(name)
    assert not ambiguous, f"{name!r} on {screen_id!r} is not ambiguous in the evidence"
    assert locator is not None
    assert (locator.role, locator.name) == (role, name)


def test_a_screen_does_not_acquire_another_screens_control(flow, segments) -> None:
    """Stated on the index itself, so the mechanism is pinned and not only
    its consequence."""
    scoped = {(locator.role, locator.name) for locator in _index(flow, segments, "login").scoped}
    assert ("button", "Sign in") in scoped
    assert ("link", "Sign in") not in scoped, "the landing page's link reached the login screen"


def test_a_flow_element_does_not_duplicate_a_recorded_control(flow, segments) -> None:
    """The screen records "Sign in" and the flow declares it; that is one
    control, and two entries is what made a unique name resolve to two."""
    names = [locator.key for locator in _index(flow, segments, "login").scoped]
    assert names.count("sign in") == 1, names


def test_the_capture_wide_index_still_answers_about_the_whole_capture(segments) -> None:
    """`controls` is not wrong, it was being asked the wrong question. It still
    answers "was a control of this name ever recorded"."""
    evidence = EvidenceIndex.from_segments(segments)
    assert "sign in" in evidence.controls
    assert set(evidence.controls_by_screen_key) == {"home", "login", "done"}
    # Links are controls for locator purposes - a case may click one the
    # operator never did - so the screen's own list carries its `Help` link too.
    assert {
        (locator.role, locator.name) for locator in evidence.controls_by_screen_key["login"]
    } == {
        ("textbox", "Email"),
        ("textbox", "Password"),
        ("button", "Sign in"),
        ("button", "Submit"),
        ("link", "Help"),
    }


def test_the_recorded_input_type_travels_with_the_control(segments) -> None:
    """Which control holds a secret is what the authentication classifier
    reads, so it has to survive indexing."""
    evidence = EvidenceIndex.from_segments(segments)
    by_name = {locator.name: locator for locator in evidence.controls_by_screen_key["login"]}
    assert by_name["Password"].input_type == "password"
    assert by_name["Email"].input_type == "email"
    assert by_name["Sign in"].input_type == ""


# --- 2. an outcome is about the destination -------------------------------------


def _suite(case: dict) -> TestSuite:
    return TestSuite.model_validate(
        {
            "qa": [
                {
                    "test_id": "QA-001",
                    "title": "A case",
                    "objective": "verify the thing",
                    "screen_id": case["screen_id"],
                    "category": "positive",
                    "priority": "high",
                    "test_level": "UI",
                    "test_type": ["positive"],
                    "steps": case["steps"],
                    "expected_result": case["expected_result"],
                    "assertions": case.get("assertions", []),
                    "preconditions": [],
                    "source_refs": [_ref(segment) for segment in case["refs"]],
                    "behavior_support": "explicit",
                }
            ],
            "developer": [
                {
                    "test_id": "UT-001",
                    "title": "A unit case",
                    "assertions": ["something"],
                    "source_refs": [_ref(f"{PREFIX}0001")],
                    "grounding": "discovery_required",
                }
            ],
        }
    )


def _convert(flow, segments, case):
    return convert_suite(
        _suite(case),
        flow,
        segments,
        fallback_target=FallbackTarget(url=f"{HOST}/", detail="the project's target"),
    ).outcomes[0]


def test_an_outcome_after_a_navigation_resolves_on_the_destination(flow, segments) -> None:
    """The exact defect: click "Sign in" on `home`, then assert "Sign in".

    On `home` that is the link the case has just left. On `login`, where the
    case now is, it is the button - and that is what the assertion must be
    about.
    """
    outcome = _convert(
        flow,
        segments,
        {
            "screen_id": "home",
            "steps": [{"step_number": 1, "action": "Click the Sign in link", "target": "Sign in"}],
            "expected_result": "The Sign in button is visible",
            "assertions": [
                {
                    "assertion": "The Sign in button is visible",
                    "verification_method": "element state",
                }
            ],
            "refs": [f"{PREFIX}0000", f"{PREFIX}0001"],
        },
    )

    assert outcome.case is not None
    assert [step.selector for step in outcome.case.steps if step.selector] == [
        'role=link[name="Sign in"]'
    ], "the step acts on the screen it is performed on"
    visibility = [e for e in outcome.case.expected if e.type == "element_visible"]
    assert visibility, outcome.case.expected
    assert visibility[0].selector == 'role=button[name="Sign in"]', (
        "the assertion is about the destination, not the link the case clicked away from"
    )


def test_a_case_that_does_not_navigate_keeps_its_own_screen(flow, segments) -> None:
    """The control: the boundary only moves a case that crosses one."""
    outcome = _convert(
        flow,
        segments,
        {
            "screen_id": "login",
            "steps": [
                {
                    "step_number": 1,
                    "action": "Enter the address in Email",
                    "target": "Email",
                    "test_data": "a@b.test",
                }
            ],
            "expected_result": "The Sign in button is visible",
            "assertions": [
                {
                    "assertion": "The Sign in button is visible",
                    "verification_method": "element state",
                }
            ],
            "refs": [f"{PREFIX}0001"],
        },
    )
    assert outcome.case is not None
    visibility = [e for e in outcome.case.expected if e.type == "element_visible"]
    assert visibility[0].selector == 'role=button[name="Sign in"]'


def test_two_navigations_are_followed_to_the_last_screen(flow, segments) -> None:
    """A case that crosses two boundaries ends on the second destination.

    "Submit" is a button on `login` and a link on `done`; the case clicks the
    button and must then assert about the link.
    """
    outcome = _convert(
        flow,
        segments,
        {
            "screen_id": "home",
            "steps": [
                {"step_number": 1, "action": "Click the Sign in link", "target": "Sign in"},
                {"step_number": 2, "action": "Click the Submit button", "target": "Submit"},
            ],
            "expected_result": "The Submit link is visible",
            "assertions": [
                {"assertion": "The Submit link is visible", "verification_method": "element state"}
            ],
            "refs": [f"{PREFIX}0000", f"{PREFIX}0001", f"{PREFIX}0002"],
        },
    )
    assert outcome.case is not None
    visibility = [e for e in outcome.case.expected if e.type == "element_visible"]
    assert visibility, outcome.case.expected
    assert visibility[0].selector == 'role=link[name="Submit"]'


def test_typing_does_not_cross_a_boundary(flow, segments) -> None:
    """Only an act that the flow says causes a navigation moves the screen."""
    outcome = _convert(
        flow,
        segments,
        {
            "screen_id": "login",
            "steps": [
                {
                    "step_number": 1,
                    "action": "Enter the address in Email",
                    "target": "Email",
                    "test_data": "a@b.test",
                },
                {
                    "step_number": 2,
                    "action": "Enter the secret in Password",
                    "target": "Password",
                    "test_data": "pw",
                },
            ],
            "expected_result": "The Submit button is visible",
            "assertions": [
                {
                    "assertion": "The Submit button is visible",
                    "verification_method": "element state",
                }
            ],
            "refs": [f"{PREFIX}0001"],
        },
    )
    assert outcome.case is not None
    visibility = [e for e in outcome.case.expected if e.type == "element_visible"]
    assert visibility[0].selector == 'role=button[name="Submit"]'


def test_a_case_naming_a_control_from_another_screen_is_still_reported(flow, segments) -> None:
    """Screen scoping must not become a way to resolve anything anywhere.

    "Sign out" is on `done` and the case runs on `login`, so nothing on that
    screen answers to it and the conversion says so rather than reaching across.
    """
    outcome = _convert(
        flow,
        segments,
        {
            "screen_id": "login",
            "steps": [
                {"step_number": 1, "action": "Click the Sign out link", "target": "Sign out"}
            ],
            "expected_result": "The user is signed out",
            "refs": [f"{PREFIX}0001"],
        },
    )
    assert outcome.case is None
    kinds = {problem.kind for problem in outcome.problems}
    assert ProblemKind.MISSING_LOCATOR in kinds, kinds
    detail = " ".join(problem.detail for problem in outcome.problems)
    assert "done" in detail, "the report says which screen does declare it"
