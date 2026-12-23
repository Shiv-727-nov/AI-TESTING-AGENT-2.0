"""The vocabulary the generator is offered is the vocabulary the resolver resolves.

**The loop this closes, and the measurement behind it.** Rule 28 forbade
inventing a `target` identifier from the beginning, and the prompt never said
which names existed. The stored YouTube suite answered with 42 invented targets
out of 73 — `search-input`, `shorts_nav`, `premium_nav` — while the recording
held 240 controls under their real accessible names. Every one of those 42 was
a step no browser could perform.

`app.testgen.targets` builds the catalogue the prompt offers from the **same**
`EvidenceIndex` that `app.testgen.phase2.convert` resolves targets against. The
test that matters here is therefore not "is the list non-empty" but
`test_every_offered_control_actually_resolves`: whatever is offered must come
back as a selector. That is the property that stops the generator and the
resolver drifting, and it is checked by running the real conversion.

Equally load-bearing is the other direction: a project whose evidence records
no control gets **no section at all**, and its prompt is byte-identical to the
one it built before any of this existed. The contract is shared; the catalogue
is only as full as the evidence.

Pure: no browser, no database, no provider.
"""

from __future__ import annotations

from typing import Any

import pytest

from app.flow.prompt import FlowPromptContext
from app.schemas.enums import SourceType
from app.schemas.flow import Flow
from app.schemas.source import SourceSegment
from app.schemas.testing import TestSuite
from app.testgen.phase2 import convert_suite
from app.testgen.phase2.convert import FallbackTarget
from app.testgen.prompt import CONTROLS_HEADING, SYSTEM_PROMPT, build_test_suite_prompt
from app.testgen.targets import (
    MAX_CONTROLS_PER_SCREEN,
    MAX_PER_FAMILY,
    addressable_controls,
    render_addressable_controls,
)

CONTEXT = FlowPromptContext(
    project_name="Demo", website_name="Demo", website_base_url="https://demo.test"
)


def _ref(segment_id: str) -> dict[str, Any]:
    return {"segment_id": segment_id, "confidence": "explicit"}


def _screen_segment(
    segment_id: str,
    *,
    ordinal: int,
    screen_key: str,
    controls: list[dict[str, Any]],
    links: list[dict[str, Any]] | None = None,
) -> SourceSegment:
    """One recorded screen, exactly as the walkthrough adapter writes it."""
    return SourceSegment(
        segment_id=segment_id,
        text=f'Screen "{screen_key}" at /{screen_key}.',
        source_type=SourceType.HTML,
        ordinal=ordinal,
        metadata={
            "input_format": "walkthrough",
            "capture_version": 1,
            "observation_index": ordinal,
            "observation_kind": "screen",
            "screen_key": screen_key,
            "url": f"https://demo.test/{screen_key}",
            "control_count": len(controls),
            "controls": controls,
            "links": links or [],
        },
    )


def _action_segment(segment_id: str, *, ordinal: int, screen_key: str, name: str) -> SourceSegment:
    """One recorded interaction, which is what marks a control as used."""
    return SourceSegment(
        segment_id=segment_id,
        text=f'On screen "{screen_key}" the user clicks the "{name}" button.',
        source_type=SourceType.HTML,
        ordinal=ordinal,
        metadata={
            "input_format": "walkthrough",
            "capture_version": 1,
            "observation_index": ordinal,
            "observation_kind": "action",
            "screen_key": screen_key,
            "url": f"https://demo.test/{screen_key}",
            "action": "click",
            "target_role": "button",
            "target_name": name,
        },
    )


def _document_segment(segment_id: str, *, ordinal: int, text: str) -> SourceSegment:
    """A specification paragraph: no observation metadata of any kind."""
    return SourceSegment(
        segment_id=segment_id,
        text=text,
        source_type=SourceType.PDF,
        ordinal=ordinal,
        metadata={"page": 1},
    )


@pytest.fixture
def recording() -> list[SourceSegment]:
    return [
        _screen_segment(
            "seg_cap001_0000",
            ordinal=0,
            screen_key="home",
            controls=[
                {"role": "button", "name": "Sign in"},
                {"role": "textbox", "name": "Search products"},
                {"role": "button", "name": "Search"},
            ],
            links=[{"role": "link", "name": "Catalogue"}],
        ),
        _action_segment("seg_cap001_0001", ordinal=1, screen_key="home", name="Search"),
        _screen_segment(
            "seg_cap001_0002",
            ordinal=2,
            screen_key="catalogue",
            controls=[{"role": "button", "name": "Add to basket"}],
        ),
    ]


def _flow(screen_ids: tuple[str, ...], segment_id: str) -> Flow:
    return Flow.model_validate(
        {
            "name": "Demo",
            "description": "A demo application",
            "entry_screen_id": screen_ids[0],
            "screens": [
                {
                    "screen_id": screen_id,
                    "name": screen_id.title(),
                    "description": "A screen",
                    "elements": [],
                    "source_refs": [_ref(segment_id)],
                }
                for screen_id in screen_ids
            ],
            "source_refs": [_ref(segment_id)],
        }
    )


# --- what the catalogue contains ------------------------------------------------------


def test_the_catalogue_lists_what_the_recording_observed(
    recording: list[SourceSegment],
) -> None:
    controls = addressable_controls(recording)
    found = {(c.screen_key, c.role, c.name) for c in controls}

    assert ("home", "button", "Sign in") in found
    assert ("home", "textbox", "Search products") in found
    assert ("home", "link", "Catalogue") in found
    assert ("catalogue", "button", "Add to basket") in found


def test_a_control_the_walkthrough_used_is_marked_as_used(
    recording: list[SourceSegment],
) -> None:
    """Ranked above the rest, because an interaction is evidence it does something."""
    by_name = {c.name: c for c in addressable_controls(recording)}
    assert by_name["Search"].interacted is True
    assert by_name["Sign in"].interacted is False


def test_the_catalogue_is_deterministic(recording: list[SourceSegment]) -> None:
    """Two runs of one project must build byte-identical prompts."""
    assert addressable_controls(recording) == addressable_controls(recording)
    once = render_addressable_controls(addressable_controls(recording))
    again = render_addressable_controls(addressable_controls(recording))
    assert once == again


# --- the property that closes the loop ----------------------------------------------------


def test_every_offered_control_actually_resolves(recording: list[SourceSegment]) -> None:
    """**The point of the module.** What the prompt offers, the converter resolves.

    Each catalogue entry becomes a step's `target` in a real case, and the real
    conversion has to emit a selector for it. A name that is offered and cannot
    be resolved is the exact failure this work exists to remove, so it is
    checked by running the conversion rather than by inspecting the catalogue.
    """
    controls = addressable_controls(recording)
    assert controls, "nothing to check"

    cases = [
        {
            "test_id": f"QA-{index:03d}",
            "title": f"Act on {control.name}",
            "category": "positive",
            "screen_id": control.screen_key,
            "steps": [
                {"action": f"Navigate to https://demo.test/{control.screen_key}"},
                {"action": f"Click the {control.name} control.", "target": control.name},
            ],
            "expected_result": f"The {control.name} control responds.",
            "assertions": [
                {
                    "assertion": f"The {control.name} control is visible.",
                    "verification_method": "element state",
                }
            ],
            "objective": "verifies the behaviour the approved flow states for this screen",
            "application_area": "demo",
            "test_level": "UI",
            "behavior_support": "derived",
            "priority": "medium",
            "source_refs": [_ref("seg_cap001_0000")],
        }
        for index, control in enumerate(controls, start=1)
    ]
    suite = TestSuite.model_validate({"qa": cases, "developer": []})
    flow = _flow(tuple(sorted({c.screen_key for c in controls})), "seg_cap001_0000")

    report = convert_suite(suite, flow, recording)
    unresolved = [
        (outcome.test_id, [p.kind.value for p in outcome.problems])
        for outcome in report.outcomes
        if outcome.case is None or not any(step.selector for step in outcome.case.steps)
    ]
    assert unresolved == [], unresolved

    # And each resolved from a recorded ground, not from a guess.
    for outcome in report.outcomes:
        assert outcome.case is not None
        targeted = [step for step in outcome.case.steps if step.selector]
        assert targeted
        for step in targeted:
            assert step.strategy in {"role_name", "test_id", "placeholder", "dom_id"}
            assert step.modality.value == "browser_observed"


def test_an_invented_identifier_still_resolves_to_nothing(
    recording: list[SourceSegment],
) -> None:
    """The catalogue is a closed set, not a hint. Outside it, nothing is found.

    The control for the test above: if everything resolved, that one would
    prove nothing.
    """
    suite = TestSuite.model_validate(
        {
            "qa": [
                {
                    "test_id": "QA-001",
                    "title": "Act on an invented target",
                    "category": "positive",
                    "screen_id": "home",
                    "steps": [
                        {"action": "Navigate to https://demo.test/home"},
                        {"action": "Click the search-input control.", "target": "search-input"},
                    ],
                    "expected_result": "Something happens.",
                    "assertions": [
                        {
                            "assertion": "The Search button is visible.",
                            "verification_method": "element state",
                        }
                    ],
                    "objective": "verifies the behaviour the approved flow states",
                    "application_area": "demo",
                    "test_level": "UI",
                    "behavior_support": "derived",
                    "priority": "medium",
                    "source_refs": [_ref("seg_cap001_0000")],
                }
            ],
            "developer": [],
        }
    )
    outcome = convert_suite(suite, _flow(("home",), "seg_cap001_0000"), recording).outcomes[0]
    assert outcome.case is None
    assert any(problem.kind.value == "missing_locator" for problem in outcome.problems)
    assert outcome.gate_status.value == "NEEDS_LOCATOR"


# --- bounds and noise -----------------------------------------------------------------------


def test_a_name_that_states_a_quantity_is_not_offered() -> None:
    """ "10 replies" and "0 minutes 3 seconds of 2 minutes 33 seconds" are values.

    They are real recorded controls and useless as targets: the number changes
    on every run, so a case naming one breaks tomorrow.
    """
    segments = [
        _screen_segment(
            "seg_noise_0000",
            ordinal=0,
            screen_key="watch",
            controls=[
                {"role": "button", "name": "10 replies"},
                {"role": "button", "name": "0 minutes 3 seconds of 2 minutes 33 seconds"},
                {"role": "button", "name": "Like"},
            ],
        )
    ]
    offered = {c.name for c in addressable_controls(segments)}
    assert offered == {"Like"}


def test_a_name_too_long_to_be_a_label_is_not_offered() -> None:
    sentence = "This paragraph of page text happened to be computed as an accessible name"
    segments = [
        _screen_segment(
            "seg_long_0000",
            ordinal=0,
            screen_key="home",
            controls=[
                {"role": "button", "name": sentence},
                {"role": "button", "name": "Save"},
            ],
        )
    ]
    assert {c.name for c in addressable_controls(segments)} == {"Save"}


def test_one_repeated_family_cannot_fill_a_screens_allowance() -> None:
    """A page repeats a control per row; the catalogue shows the shape, not the rows."""
    segments = [
        _screen_segment(
            "seg_rows_0000",
            ordinal=0,
            screen_key="home",
            controls=[
                *(
                    {"role": "button", "name": f"Go to channel Number {index}"}
                    for index in range(20)
                ),
                {"role": "button", "name": "Search"},
                {"role": "button", "name": "Guide"},
            ],
        )
    ]
    offered = addressable_controls(segments)
    family = [c for c in offered if c.name.startswith("Go to channel")]
    assert len(family) <= MAX_PER_FAMILY
    # And the controls that would otherwise have been crowded out survive.
    assert {"Search", "Guide"} <= {c.name for c in offered}


def test_a_screen_contributes_no_more_than_its_allowance() -> None:
    segments = [
        _screen_segment(
            "seg_many_0000",
            ordinal=0,
            screen_key="home",
            controls=[
                {"role": "button", "name": f"Action {chr(ord('A') + index)}"} for index in range(26)
            ],
        )
    ]
    assert len(addressable_controls(segments)) <= MAX_CONTROLS_PER_SCREEN


# --- the prompt ------------------------------------------------------------------------------


def test_the_prompt_carries_the_catalogue_for_a_recorded_project(
    recording: list[SourceSegment],
) -> None:
    built = build_test_suite_prompt(
        CONTEXT, _flow(("home", "catalogue"), "seg_cap001_0000"), recording
    )
    assert CONTROLS_HEADING in built.user
    assert 'button: "Sign in"' in built.user
    assert "copy the name from it verbatim" in built.system


def test_a_document_only_project_gets_no_catalogue_section() -> None:
    """Absent evidence is a real answer, and the prompt says nothing instead.

    This is what keeps a specification-sourced project building the prompt it
    always built: the shared contract is the same, and the catalogue is only as
    full as the evidence.
    """
    segments = [
        _document_segment(
            "seg_doc001_0000",
            ordinal=0,
            text="The sign-in screen collects an email address and a password.",
        ),
        _document_segment(
            "seg_doc001_0001",
            ordinal=1,
            text="A customer who signs in successfully is taken to their dashboard.",
        ),
    ]
    assert addressable_controls(segments) == ()

    built = build_test_suite_prompt(CONTEXT, _flow(("login",), "seg_doc001_0000"), segments)
    assert CONTROLS_HEADING not in built.user
    # The rules still state the contract; only the catalogue is absent.
    assert "copy the name from it verbatim" in built.system


def test_the_authentication_rule_asks_for_the_words_the_classifier_reads() -> None:
    """The prompt and the classifier have to agree on the phrasing.

    A case's `preconditions` are now the *only* sentence the classifier reads -
    see `app.testgen.phase2.authentication`, which decides from the project's
    policy, the protected routes and this one field, and never from a case's
    title, objective, outcome or step text. So the words the prompt asks for
    have to be words that field's pattern matches: if they diverged, every case
    that genuinely needs a session would be run signed out.
    """
    from app.contracts.authentication import (
        AuthenticationPolicy,
        AuthProfile,
    )
    from app.testgen.phase2.authentication import classify_authentication

    assert "The user is signed in" in SYSTEM_PROMPT

    class Case:
        preconditions = ("The user is signed in",)
        title = "A case"
        objective = "something"
        expected_result = "something"
        steps = ()

    policy = AuthenticationPolicy(
        project_id="p",
        profiles={"member": AuthProfile(name="member", provider="acme-sso")},
        default_profile="member",
    )
    decision = classify_authentication(Case(), policy=policy)
    assert decision.signal == "case_precondition"
    assert decision.requirement.required is True
    assert decision.requirement.satisfied is False
    assert decision.requirement.profile == "member"

    # And with the session established, the same case is satisfied - the
    # requirement is about this host, not about the case.
    established = classify_authentication(
        Case(), policy=policy, established_profiles=frozenset({"member"})
    )
    assert established.requirement.satisfied is True


def test_a_target_naming_a_kind_is_not_matched_to_a_different_kind(
    recording: list[SourceSegment],
) -> None:
    """The qualifier is not noise, and ignoring it is how a test passes wrongly.

    `search-input` folds to "search input"; "search" is a whole phrase inside
    it, and before this the `Search` **button** won over the `Search products`
    **textbox**. The case then clicked the button, passed, and tested nothing.
    Where the target names a kind of control, the match has to be that kind.
    """
    from app.testgen.phase2.evidence import EvidenceIndex, LocatorIndex

    flow = _flow(("home",), "seg_cap001_0000")
    index = LocatorIndex.build(flow.screens[0], flow, EvidenceIndex.from_segments(recording))

    found, ambiguous = index.declared("search-input")
    assert found is None and not ambiguous

    # The same words without the kind still resolve, and to the right control.
    exact, _ = index.declared("Search products")
    assert exact is not None and exact.role == "textbox"
    button, _ = index.declared("Search")
    assert button is not None and button.role == "button"


def test_a_description_that_names_a_kind_still_resolves(
    recording: list[SourceSegment],
) -> None:
    """The guard narrows a match; it does not forbid describing a control."""
    from app.testgen.phase2.evidence import EvidenceIndex, LocatorIndex

    flow = _flow(("home",), "seg_cap001_0000")
    index = LocatorIndex.build(flow.screens[0], flow, EvidenceIndex.from_segments(recording))
    found, _ = index.declared("the Search products field on the home screen")
    assert found is not None
    assert found.role == "textbox"


def test_an_action_opening_with_a_verb_is_not_read_as_a_kind(
    recording: list[SourceSegment],
) -> None:
    """ "Select the Email" chooses *in* a control; it does not name a `<select>`.

    The guard applies to a declared `target`, which is a noun phrase, and never
    to an action, which is a sentence whose first word is a verb. Applying it
    to both refused the textbox that "Select the Email" means.
    """
    from app.testgen.phase2.evidence import EvidenceIndex, LocatorIndex

    flow = _flow(("home",), "seg_cap001_0000")
    index = LocatorIndex.build(flow.screens[0], flow, EvidenceIndex.from_segments(recording))
    found, ambiguous = index.in_prose("Select the Search products")
    assert not ambiguous
    assert found is not None and found.role == "textbox"


# --- the same contract, whatever the evidence is -------------------------------------------


def _document_flow() -> Flow:
    """A flow reconstructed from a specification: elements, no recording."""
    return Flow.model_validate(
        {
            "name": "Parcels",
            "description": "A shipping application",
            "entry_screen_id": "create",
            "screens": [
                {
                    "screen_id": "create",
                    "name": "Create shipment",
                    "description": "The shipment form",
                    "elements": [
                        {
                            "element_id": "sender-name",
                            "label": "Sender name",
                            "element_type": "text_input",
                            "required": True,
                            "source_refs": [_ref("seg_doc001_0000")],
                        },
                        {
                            "element_id": "submit-shipment",
                            "label": "Create shipment",
                            "element_type": "button",
                            "source_refs": [_ref("seg_doc001_0000")],
                        },
                    ],
                    "source_refs": [_ref("seg_doc001_0000")],
                }
            ],
            "source_refs": [_ref("seg_doc001_0000")],
        }
    )


def _document_case(target: str, assertion: str) -> dict[str, Any]:
    return {
        "test_id": "QA-001",
        "title": "A specification-sourced case",
        "category": "positive",
        "screen_id": "create",
        "steps": [
            {"action": "Navigate to https://parcels.test/create"},
            {"action": f"Click the {target} control.", "target": target},
        ],
        "expected_result": assertion,
        "assertions": [{"assertion": assertion, "verification_method": "element state"}],
        "objective": "verifies the behaviour the approved flow states for this screen",
        "application_area": "shipping",
        "test_level": "UI",
        "behavior_support": "derived",
        "priority": "high",
        "source_refs": [_ref("seg_doc001_0000")],
    }


def test_a_document_only_project_resolves_targets_from_its_approved_flow() -> None:
    """Rule 28's other half: with no capture, the flow's own labels are the names.

    A specification records no DOM, so there is no catalogue — and a case must
    still be executable. The element ids a reviewer approved are the closed set
    instead, which is what `LocatorIndex.declared` resolves against.
    """
    segments = [
        _document_segment(
            "seg_doc001_0000",
            ordinal=0,
            text="The Create shipment screen collects a Sender name and submits it.",
        )
    ]
    outcome = convert_suite(
        TestSuite.model_validate(
            {
                "qa": [_document_case("submit-shipment", "The Create shipment button is visible.")],
                "developer": [],
            }
        ),
        _document_flow(),
        segments,
        # The project's own URL, which every production endpoint supplies for a
        # source that records none. Without it the case is `missing_url` and
        # this test would be measuring the harness.
        fallback_target=FallbackTarget(
            url="https://parcels.test/", detail="the website URL this project was created against"
        ),
    ).outcomes[0]

    assert outcome.case is not None, [p.detail for p in outcome.problems]
    targeted = [step for step in outcome.case.steps if step.selector]
    assert targeted and targeted[0].selector == 'role=button[name="Create shipment"]'


def test_a_document_sourced_state_claim_is_emitted_but_not_as_an_observation() -> None:
    """The contract is shared; the *warrant* is not, and the artifact says so.

    A specification establishes that a control exists; it is not evidence a
    browser rendered it. The assertion is therefore emitted — otherwise a
    document project could state no element-state outcome at all — and carries
    the weaker modality, so nothing downstream can mistake it for a recording.
    """
    segments = [
        _document_segment(
            "seg_doc001_0000",
            ordinal=0,
            text="The Create shipment screen collects a Sender name and submits it.",
        )
    ]
    outcome = convert_suite(
        TestSuite.model_validate(
            {
                "qa": [_document_case("submit-shipment", "The Create shipment button is visible.")],
                "developer": [],
            }
        ),
        _document_flow(),
        segments,
        # The project's own URL, which every production endpoint supplies for a
        # source that records none. Without it the case is `missing_url` and
        # this test would be measuring the harness.
        fallback_target=FallbackTarget(
            url="https://parcels.test/", detail="the website URL this project was created against"
        ),
    ).outcomes[0]

    assert outcome.case is not None
    assert outcome.case.expected, "a document project could state no outcome at all"
    expectation = outcome.case.expected[0]
    assert expectation.type == "element_visible"
    # `inferred`, exactly: `LocatorIndex` gives a flow-declared element the
    # capture never recorded that modality because its *role* was derived from
    # the declared element type, not read from a browser. Pinned to the value
    # rather than to "not observed" so a later change that promoted it to
    # `document_specified` would have to say so here.
    assert expectation.modality.value == "inferred"


def test_a_recorded_state_claim_is_still_reported_as_observed(
    recording: list[SourceSegment],
) -> None:
    """The control for the test above: a capture still grounds an observation."""
    suite = TestSuite.model_validate(
        {
            "qa": [
                {
                    "test_id": "QA-001",
                    "title": "A recorded case",
                    "category": "positive",
                    "screen_id": "home",
                    "steps": [
                        {"action": "Navigate to https://demo.test/home"},
                        {"action": "Click the Sign in control.", "target": "Sign in"},
                    ],
                    "expected_result": "The Sign in button is visible.",
                    "assertions": [
                        {
                            "assertion": "The Sign in button is visible.",
                            "verification_method": "element state",
                        }
                    ],
                    "objective": "verifies the behaviour the approved flow states",
                    "application_area": "demo",
                    "test_level": "UI",
                    "behavior_support": "derived",
                    "priority": "high",
                    "source_refs": [_ref("seg_cap001_0000")],
                }
            ],
            "developer": [],
        }
    )
    outcome = convert_suite(suite, _flow(("home",), "seg_cap001_0000"), recording).outcomes[0]
    assert outcome.case is not None
    assert outcome.case.expected[0].modality.value == "browser_observed"
