"""Every exported case carries every field an executor needs.

The defect: a suite exported from the UI had empty preconditions on all 30
cases, null test data on all 30, no target URL on any, no structured selector
on any step, prose action descriptions, and string expected results rather than
typed assertions.

None of it was a generation failure. The export served
`GET /tests/approved`, which is the **authoring** contract - prose actions, a
control's name, a prose expected result - and is deliberately not executable.
The executable form existed, split across the runner payload and the conversion
report, and nothing serialised the two together. So "does a case have a
selector?" had three answers depending on which artifact you read, and the one
the download button served answered *no* by design.

These tests pin the fourth shape: one object per case, every required field
present whatever the case's readiness, actions drawn from the runner's own
vocabulary, assertions drawn from the registry, and `missing_execution_fields`
naming anything absent. They are mostly invariants over *every* case of a
generated suite, so a field cannot quietly stop being emitted for one of them.
"""

from __future__ import annotations

import pytest

from app.contracts.assertions import ASSERTION_REGISTRY, spec_for
from app.contracts.authentication import AuthenticationPolicy, AuthProfile
from app.execution.contract import RUNNER_ACTIONS
from app.schemas.flow import Flow
from app.schemas.source import SourceSegment
from app.schemas.testing import TestSuite
from app.testgen.phase2 import convert_suite
from app.testgen.phase2.convert import FallbackTarget
from app.testgen.phase2.export_contract import (
    EXPORT_SCHEMA_VERSION,
    REQUIRED_CASE_FIELDS,
    REQUIRED_STEP_FIELDS,
    developer_export,
    export_case,
    export_suite,
    missing_execution_fields,
)
from app.testgen.phase2.gate import ReadinessStatus

HOST = "https://acme.test"
PREFIX = "seg_export_"


def _ref(segment_id: str) -> dict:
    return {"segment_id": segment_id, "confidence": "explicit", "inference_reason": None}


SEGMENTS = [
    {
        "segment_id": f"{PREFIX}0000",
        "text": (
            'Screen "Sign in" at /login. Headings: Sign in. '
            "Fields: Email (email, required), Password (password, required). "
            "Buttons: Sign in. Links: Help."
        ),
        "source_type": "html",
        "ordinal": 0,
        "metadata": {
            "input_format": "walkthrough",
            "observation_kind": "screen",
            "observation_index": 0,
            "url": f"{HOST}/login",
            "screen_key": "login",
            "control_count": 3,
            "controls": [
                {"role": "textbox", "name": "Email", "input_type": "email", "dom_id": "email"},
                {
                    "role": "textbox",
                    "name": "Password",
                    "input_type": "password",
                    "dom_id": "password",
                },
                {"role": "button", "name": "Sign in"},
            ],
            "links": [{"role": "link", "name": "Help"}],
        },
    },
    {
        "segment_id": f"{PREFIX}0001",
        "text": 'On screen "login" the user clicks the "Sign in" button.',
        "source_type": "html",
        "ordinal": 1,
        "metadata": {
            "input_format": "walkthrough",
            "observation_kind": "action",
            "observation_index": 1,
            "url": f"{HOST}/login",
            "screen_key": "login",
            "action": "click",
            "target_role": "button",
            "target_name": "Sign in",
        },
    },
    {
        "segment_id": f"{PREFIX}0002",
        "text": 'Screen "login" navigates to screen "account" at /account.',
        "source_type": "html",
        "ordinal": 2,
        "metadata": {
            "input_format": "walkthrough",
            "observation_kind": "navigation",
            "observation_index": 2,
            "url": f"{HOST}/account",
            "screen_key": "account",
            "from_screen_key": "login",
            "trigger_index": 1,
        },
    },
    {
        "segment_id": f"{PREFIX}0003",
        "text": (
            'Screen "Account" at /account. Headings: Account. '
            "Fields: Notify me (checkbox). Links: Sign out."
        ),
        "source_type": "html",
        "ordinal": 3,
        "metadata": {
            "input_format": "walkthrough",
            "observation_kind": "screen",
            "observation_index": 3,
            "url": f"{HOST}/account",
            "screen_key": "account",
            "control_count": 1,
            "controls": [{"role": "checkbox", "name": "Notify me", "dom_id": "notify"}],
            "links": [{"role": "link", "name": "Sign out"}],
        },
    },
]


def _element(role: str, name: str, element_type: str, segment: str) -> dict:
    return {
        "element_id": f"{role}-{name.lower().replace(' ', '-')}",
        "label": name,
        "element_type": element_type,
        "required": None,
        "validations": [],
        "source_refs": [_ref(segment)],
    }


FLOW = {
    "schema_version": 1,
    "name": "Acme",
    "entry_screen_id": "login",
    "screens": [
        {
            "screen_id": "login",
            "name": "Sign in",
            "elements": [
                _element("textbox", "Email", "email_input", f"{PREFIX}0000"),
                _element("textbox", "Password", "password_input", f"{PREFIX}0000"),
                _element("button", "Sign in", "button", f"{PREFIX}0000"),
                _element("link", "Help", "link", f"{PREFIX}0000"),
            ],
            "actions": [
                {
                    "action_id": "click-sign-in",
                    "element_id": "button-sign-in",
                    "description": 'On screen "login" the user clicks the "Sign in" button.',
                    "outcome": None,
                    "source_refs": [_ref(f"{PREFIX}0001")],
                }
            ],
            "rules": [],
            "source_refs": [_ref(f"{PREFIX}0000"), _ref(f"{PREFIX}0001")],
        },
        {
            "screen_id": "account",
            "name": "Account",
            "elements": [
                _element("checkbox", "Notify me", "checkbox", f"{PREFIX}0003"),
                _element("link", "Sign out", "link", f"{PREFIX}0003"),
            ],
            "actions": [],
            "rules": [],
            "source_refs": [_ref(f"{PREFIX}0003")],
        },
    ],
    "navigation": [
        {
            "from_screen_id": "login",
            "to_screen_id": "account",
            "action_id": "click-sign-in",
            "condition": None,
            "source_refs": [_ref(f"{PREFIX}0002")],
        }
    ],
    "rules": [],
    "source_refs": [_ref(f"{PREFIX}{i:04d}") for i in range(4)],
}


def _case(**overrides) -> dict:
    case = {
        "test_id": "QA-001",
        "title": "Sign in reaches the account page",
        "objective": "Verify that valid credentials reach the account page",
        "screen_id": "login",
        "category": "positive",
        "priority": "high",
        "test_level": "UI",
        "test_type": ["positive"],
        "preconditions": [],
        "test_data": None,
        "steps": [
            {
                "step_number": 1,
                "action": "Enter the address in Email",
                "target": "Email",
                "test_data": "user@acme.test",
            },
            {
                "step_number": 2,
                "action": "Enter the secret in Password",
                "target": "Password",
                "test_data": "a-password",
            },
            {"step_number": 3, "action": "Click the Sign in button", "target": "Sign in"},
        ],
        "expected_result": "The user reaches /account.",
        "assertions": [
            {"assertion": "The URL is /account", "verification_method": "URL"},
        ],
        "source_refs": [_ref(f"{PREFIX}{i:04d}") for i in range(4)],
        "behavior_support": "explicit",
    }
    case.update(overrides)
    return case


def _suite(*cases: dict) -> TestSuite:
    return TestSuite.model_validate(
        {
            "qa": list(cases) or [_case()],
            "developer": [
                {
                    "test_id": "UT-001",
                    "title": "Credential validation",
                    "assertions": ["assertThat(validate('')).isFalse()"],
                    "source_refs": [_ref(f"{PREFIX}0000")],
                    "grounding": "discovery_required",
                }
            ],
        }
    )


@pytest.fixture
def segments() -> list[SourceSegment]:
    return [SourceSegment.model_validate(entry) for entry in SEGMENTS]


@pytest.fixture
def flow() -> Flow:
    return Flow.model_validate(FLOW)


def _report(flow, segments, suite, **kwargs):
    return convert_suite(
        suite,
        flow,
        segments,
        fallback_target=FallbackTarget(url=f"{HOST}/", detail="the project's own URL"),
        **kwargs,
    )


def _export(flow, segments, suite=None, **kwargs) -> dict:
    suite = suite or _suite()
    return export_suite(
        _report(flow, segments, suite, **kwargs),
        developer_cases=suite.developer,
        project_id="project-1",
        suite_version_no=3,
        flow_version_no=2,
    )


# --- 1. the mandatory structure, on every case ---------------------------------


def test_every_required_case_field_is_present(flow, segments) -> None:
    """The nine the brief names, plus the two that say where a case stands."""
    payload = _export(flow, segments)
    assert payload["export_schema_version"] == EXPORT_SCHEMA_VERSION
    for case in payload["qa"]:
        for field in REQUIRED_CASE_FIELDS:
            assert field in case, f"{case['id']} has no {field}"


def test_every_required_step_field_is_present(flow, segments) -> None:
    """Including the keys whose value is legitimately null.

    A consumer must not have to tell "absent" from "not applicable" by whether
    a key exists: a `goto` has no element and a `click` has no value, and both
    carry `selector` and `value` keys.
    """
    payload = _export(flow, segments)
    for case in payload["qa"]:
        for index, step in enumerate(case["steps"], start=1):
            for field in REQUIRED_STEP_FIELDS:
                assert field in step, f"{case['id']} step {index} has no {field}"


def test_a_case_has_a_target_url_derived_from_the_evidence(flow, segments) -> None:
    """Never invented: the screen's recorded route, or the project's own URL."""
    case = _export(flow, segments)["qa"][0]
    assert case["url"] == f"{HOST}/login"
    assert case["url_origin"] == "evidence"
    assert case["screen_id"] == "login"


def test_steps_use_canonical_actions_and_not_prose(flow, segments) -> None:
    """`Click the Sign in button` is the canonical case's wording.

    What the export carries is the action the runner dispatches.
    """
    case = _export(flow, segments)["qa"][0]
    actions = [step["action"] for step in case["steps"]]
    assert actions == ["goto", "fill", "fill", "click"]
    for action in actions:
        assert action in RUNNER_ACTIONS, action


def test_a_step_that_acts_on_an_element_carries_a_playwright_selector(
    flow, segments
) -> None:
    """Not a control's name. A name is what the canonical case states."""
    case = _export(flow, segments)["qa"][0]
    acting = [step for step in case["steps"] if step["action"] != "goto"]
    assert [step["selector"] for step in acting] == [
        'role=textbox[name="Email"]',
        'role=textbox[name="Password"]',
        'role=button[name="Sign in"]',
    ]
    assert all(step["locator_strategy"] == "role_name" for step in acting)
    assert all(step["modality"] == "browser_observed" for step in acting)
    assert all(step["source_refs"] for step in acting)


def test_a_step_that_needs_no_element_says_so_with_a_navigation(flow, segments) -> None:
    """`selector: null` on a `goto` is the explicit navigation the brief asks
    for, not a missing locator - and `missing_execution_fields` agrees."""
    case = _export(flow, segments)["qa"][0]
    opening = case["steps"][0]
    assert opening["action"] == "goto"
    assert opening["selector"] is None
    assert opening["value"] == f"{HOST}/login"
    assert case["missing_execution_fields"] == []


def test_each_step_names_the_screen_it_runs_on(flow, segments) -> None:
    """And a case that navigates does not claim its steps all run on one.

    The click crosses the flow's `login -> account` edge, so the assertion
    that follows belongs to `account` while every step belongs to `login`.
    """
    case = _export(flow, segments)["qa"][0]
    assert {step["screen_id"] for step in case["steps"]} == {"login"}
    assert {e["screen_id"] for e in case["expected"]} == {"account"}


def test_expected_results_are_typed_assertions_from_the_registry(flow, segments) -> None:
    case = _export(flow, segments)["qa"][0]
    assert case["expected"], "a READY case must assert something"
    for expectation in case["expected"]:
        spec = spec_for(expectation["type"])
        assert spec is not None, expectation["type"]
        assert expectation["type"] in ASSERTION_REGISTRY
        # Described by the registry rather than by the export, so the two
        # cannot disagree about what a type needs.
        assert expectation["value_kind"] == spec.value.value
        assert expectation["requires_selector"] is spec.needs_selector


def test_source_references_survive_the_export(flow, segments) -> None:
    """At the case level and on every part of it."""
    case = _export(flow, segments)["qa"][0]
    assert set(case["source_refs"]) == {f"{PREFIX}{i:04d}" for i in range(4)}
    assert all(step["source_refs"] for step in case["steps"])
    assert all(e["source_refs"] for e in case["expected"])


def test_case_and_step_test_data_are_both_reported(flow, segments) -> None:
    """They answer different questions: what the author stated, and what
    will actually be typed."""
    case = _export(flow, segments)["qa"][0]
    assert case["test_data"]["case"] is None, "this case states none at the case level"
    values = {entry["value"] for entry in case["test_data"]["values"]}
    assert {"user@acme.test", "a-password"} <= values


def test_authoring_metadata_is_carried_rather_than_dropped(flow, segments) -> None:
    case = _export(flow, segments)["qa"][0]
    assert case["metadata"]["priority"] == "high"
    assert case["metadata"]["category"] == "positive"
    assert case["metadata"]["behavior_support"] == "explicit"
    # Carried, not filled: the source named no requirement.
    assert case["metadata"]["requirement_reference"] is None


# --- 2. nothing is fabricated ----------------------------------------------------


def test_a_missing_value_is_reported_rather_than_invented(flow, segments) -> None:
    """A `fill` with no `test_data` is NEEDS_DATA, not a made-up string."""
    payload = _export(
        flow,
        segments,
        _suite(
            _case(
                steps=[
                    {"step_number": 1, "action": "Enter the address in Email", "target": "Email"}
                ]
            )
        ),
    )
    case = payload["qa"][0]
    assert case["execution_readiness"]["status"] == ReadinessStatus.NEEDS_DATA.value
    assert case["executable"] is False
    assert not any(
        entry["value"] for entry in case["test_data"]["values"] if entry["action"] == "fill"
    )


def test_an_unresolvable_target_is_exported_with_the_gap_named(flow, segments) -> None:
    """The case is present, not omitted: a consumer has to see *what* is
    missing, which it cannot do if such cases are left out."""
    payload = _export(
        flow,
        segments,
        _suite(
            _case(
                steps=[
                    {"step_number": 1, "action": "Click the Delete account button",
                     "target": "Delete account"}
                ]
            )
        ),
    )
    case = payload["qa"][0]
    assert case["id"] == "QA-001"
    for field in REQUIRED_CASE_FIELDS:
        assert field in case
    assert case["execution_readiness"]["status"] == ReadinessStatus.NEEDS_LOCATOR.value
    assert case["executable"] is False
    assert case["missing_execution_fields"]


def test_a_case_with_no_runner_payload_still_exports_its_shape(flow, segments) -> None:
    payload = _export(
        flow,
        segments,
        _suite(
            _case(
                steps=[{"step_number": 1, "action": "Admire the layout"}],
                assertions=[],
                expected_result="It looks nice.",
            )
        ),
    )
    case = payload["qa"][0]
    for field in REQUIRED_CASE_FIELDS:
        assert field in case
    assert case["steps"] == []
    assert case["expected"] == []
    assert case["executable"] is False
    assert set(case["missing_execution_fields"]) >= {"steps", "expected", "url"}


# --- 3. readiness is not weakened by the export ------------------------------------


def test_executable_is_the_gates_verdict_and_nothing_else(flow, segments) -> None:
    """The export states the gate's decision; it does not take one."""
    payload = _export(flow, segments)
    for case in payload["qa"]:
        status = ReadinessStatus(case["execution_readiness"]["status"])
        assert case["executable"] is (not status.blocks_dispatch and bool(case["steps"]))


def test_a_case_missing_a_required_field_is_never_ready(flow, segments) -> None:
    """The brief's rule, asserted across every case a conversion produces."""
    payload = _export(
        flow,
        segments,
        _suite(
            _case(),
            _case(
                test_id="QA-002",
                steps=[{"step_number": 1, "action": "Enter the address in Email", "target": "Email"}],
            ),
            _case(
                test_id="QA-003",
                steps=[{"step_number": 1, "action": "Click the Ghost button", "target": "Ghost"}],
            ),
        ),
    )
    for case in payload["qa"]:
        if case["execution_readiness"]["status"] == ReadinessStatus.READY.value:
            assert case["url"], case["id"]
            assert case["steps"], case["id"]
            assert case["expected"], case["id"]
            assert case["missing_execution_fields"] == [], case["id"]


def test_the_counts_are_the_gates_own(flow, segments) -> None:
    payload = _export(flow, segments)
    assert payload["counts"]["qa_total"] == len(payload["qa"])
    assert payload["counts"]["executable"] == sum(
        1 for case in payload["qa"] if case["executable"]
    )
    assert sum(payload["counts"]["readiness"].values()) == len(payload["qa"])


# --- 4. authentication is the project's own -----------------------------------------


def test_a_project_declaring_nothing_exports_no_profile(flow, segments) -> None:
    """Not Google, and not any other provider assumed on its behalf."""
    case = _export(flow, segments)["qa"][0]
    auth = case["authentication"]
    assert auth["required"] is False
    assert auth["profile"] is None
    assert auth["decided_by"] == "none"


def test_a_declared_profile_and_route_reach_the_export(flow, segments) -> None:
    policy = AuthenticationPolicy(
        project_id="project-1",
        profiles={
            "member": AuthProfile(
                name="member", provider="acme-sso", protected_routes=("/account*",)
            )
        },
        default_profile="member",
    )
    payload = _export(
        flow,
        segments,
        _suite(_case(screen_id="account", steps=[
            {"step_number": 1, "action": "Check the Notify me checkbox", "target": "Notify me"}
        ])),
        policy=policy,
    )
    auth = payload["qa"][0]["authentication"]
    assert auth["required"] is True
    assert auth["profile"] == "member"
    assert auth["decided_by"] == "protected_route"
    assert any("/account*" in line for line in auth["evidence"])


def test_no_credential_appears_anywhere_in_the_export(flow, segments) -> None:
    """A policy names a profile; the secret lives in the environment."""
    policy = AuthenticationPolicy(
        project_id="project-1",
        profiles={"member": AuthProfile(name="member", provider="acme-sso")},
        default_profile="member",
    )
    import json

    text = json.dumps(_export(flow, segments, policy=policy))
    for forbidden in ("password=", "E2E_GOOGLE_PASSWORD", "storage_state", "cookie"):
        assert forbidden not in text, forbidden


# --- 5. developer cases ---------------------------------------------------------------


def test_a_developer_case_is_never_executable_and_says_why(flow, segments) -> None:
    payload = _export(flow, segments)
    developer = payload["developer"][0]
    assert developer["executable"] is False
    assert developer["execution_readiness"]["status"] == "UNSUPPORTED"
    assert "targets a function" in developer["execution_readiness"]["reasons"][0]


def test_an_ungrounded_developer_case_names_what_is_unknown(flow, segments) -> None:
    """The nulls are a finding - somebody has to read the code - and listing
    them beats filling them with a plausible class name."""
    developer = _export(flow, segments)["developer"][0]
    assert developer["grounding"] == "discovery_required"
    assert set(developer["missing_execution_fields"]) == {
        "component",
        "function_under_test",
        "file_path_hint",
        "framework",
    }
    assert developer["established_fields"] == []
    assert developer["assertions"], "what it checks is still carried"
    assert developer["source_refs"], "and its evidence"


def test_a_grounded_developer_case_reports_what_it_knows() -> None:
    class Case:
        test_id = "UT-002"
        title = "Cart total"
        component = "CartSummary"
        function_under_test = "CartSummary.total"
        file_path_hint = "src/cart/summary.ts"
        framework = "vitest"
        setup = ()
        assertions = ("assertThat(total([])).isEqualTo(0)",)
        mocks_needed = ()
        source_refs = ()
        grounding = "code_referenced"

    exported = developer_export(Case())
    assert exported["missing_execution_fields"] == []
    assert set(exported["established_fields"]) == {
        "component",
        "function_under_test",
        "file_path_hint",
        "framework",
    }
    # Still not executable: a UI engine drives a browser.
    assert exported["executable"] is False


# --- 6. the helper that names the gaps ---------------------------------------------------


def test_missing_execution_fields_is_empty_for_a_ready_case(flow, segments) -> None:
    report = _report(flow, segments, _suite())
    assert missing_execution_fields(report.outcomes[0], runner=report.runner) == []


def test_an_action_that_needs_no_target_is_not_reported_as_missing_one(
    flow, segments
) -> None:
    """Found by measuring every stored suite rather than a fixture.

    `scroll` is performed on the window and takes neither a selector nor a
    value. Assuming every action needs one of the two reported a READY case as
    missing a field - the invariant two tests above would then contradict.
    """
    payload = _export(
        flow,
        segments,
        _suite(
            _case(
                steps=[{"step_number": 1, "action": "Scroll down the page"}],
                assertions=[{"assertion": "The URL is /login", "verification_method": "URL"}],
                expected_result="The user stays on /login.",
            )
        ),
    )
    case = payload["qa"][0]
    assert [step["action"] for step in case["steps"]] == ["goto", "scroll"]
    assert case["steps"][1]["selector"] is None
    assert case["steps"][1]["value"] is None
    assert case["missing_execution_fields"] == []


def test_missing_execution_fields_does_not_census_optional_metadata(
    flow, segments
) -> None:
    """A null `requirement_reference` is a source that said nothing.

    Listing it would make the field a to-do list and the real gaps unreadable.
    """
    report = _report(flow, segments, _suite())
    case = export_case(report.outcomes[0], runner=report.runner)
    assert case["metadata"]["requirement_reference"] is None
    assert case["metadata"]["cleanup"] in (None, [])
    assert case["missing_execution_fields"] == []
