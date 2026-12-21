"""Does the emitted step *mean* what the canonical step said?

Two live cases converted into runner steps that were structurally perfect and
semantically wrong:

* **QA-006** `Click the 'Add to cart' link`, target `add-to-cart-link`, came
  out as a click on `role=link[name="Cart"]` - the navigation link beside it.
* **QA-014** `Check top navigation links in cart`, a presence check, came out
  as a click on that same link: an inspection turned into a state change.

One mechanism behind both: **meaning was being decided by incidental word
overlap.** `check` was mapped to a single operation for every case, and a
control's name was accepted whenever it appeared anywhere inside a step's
prose - so `cart` matched inside `add-to-cart-link` and a shorter name won for
being found first. Serialising cleanly and resolving a locator are not
evidence that a conversion happened.

What the fix makes explicit, and what this module pins:

* an **operation registry**: unambiguous verbs map to one operation; `check`,
  `select` and `press` declare the operations they could mean and are settled
  from the case's own value, target role and expected result; where that fails
  the reading falls back to the meaning that *cannot* silently emit an
  interaction, and reports what it needs;
* a **declared target is resolved as a declared target**, by element identity,
  exact name, or the longest whole phrase it contains - and never by reading
  the step's prose instead, which is how a named control became a different
  one;
* **specificity before proximity**: the longest control name wins within a
  scope, and the case's own screen only breaks ties;
* **role compatibility**: an operation is refused on a kind of control it
  cannot be performed on, rather than emitted.

The fixture in `tests/fixtures/phase2_semantic_mapping/` is that project's
approved suite and flow, exported read-only. Everything else here is written
against the general rule, because the next suite will name other controls.
Offline throughout: no provider, no browser, no database.
"""

import json
from pathlib import Path
from typing import Any

import pytest

from app.schemas.flow import Flow
from app.schemas.source import SourceSegment
from app.schemas.testing import TestSuite
from app.testgen.phase2 import (
    ConversionStatus,
    ExportTier,
    ProblemKind,
    Readiness,
    convert_suite,
)
from app.testgen.phase2.capabilities import PLAYWRIGHT_RUNNER, RunnerProfile
from app.testgen.phase2.evidence import EvidenceIndex, LocatorIndex, match_key
from app.testgen.phase2.intent import (
    AMBIGUOUS_VERBS,
    OPERATION_ROLES,
    VERB_OPERATIONS,
    Operation,
    operation_suits_role,
    read_operation,
    read_operation_in_context,
)
from tests.test_testgen_phase2 import (
    REF,
    flow_with,
    qa_case,
    ref,
    segment,
    suite_with,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"
SEMANTIC = FIXTURES / "phase2_semantic_mapping"
CAPTURE = FIXTURES / "walkthrough_omitted_controls" / "segments.json"


# --- the reported corpus ------------------------------------------------------


def reported_suite() -> TestSuite:
    return TestSuite.model_validate(json.loads((SEMANTIC / "suite.json").read_text("utf-8")))


def reported_flow() -> Flow:
    return Flow.model_validate(json.loads((SEMANTIC / "flow.json").read_text("utf-8")))


def reported_segments() -> list[SourceSegment]:
    return [
        SourceSegment.model_validate(row) for row in json.loads(CAPTURE.read_text(encoding="utf-8"))
    ]


@pytest.fixture(scope="module")
def reported() -> Any:
    return convert_suite(reported_suite(), reported_flow(), reported_segments())


def outcome_of(report: Any, test_id: str) -> Any:
    return next(outcome for outcome in report.outcomes if outcome.test_id == test_id)


def selectors_of(outcome: Any) -> list[str]:
    return [step.selector for step in outcome.case.steps if step.selector]


def test_the_corpus_is_the_reported_inputs() -> None:
    """Guards the fixture: the approved suite and flow of the real project."""
    suite, flow = reported_suite(), reported_flow()

    assert len(suite.qa) == 14
    assert {screen.screen_id for screen in flow.screens} == {"home", "prod-html", "cart-html"}
    product = next(s for s in flow.screens if s.screen_id == "prod-html")
    by_id = {element.element_id: element.label for element in product.elements}
    # The two controls the defect confused, both declared, both distinct.
    assert by_id["add-to-cart-link"] == "Add to cart"
    assert by_id["cart-link"] == "Cart"


# --- 1. an activation is not a navigation through a neighbour -----------------


def test_the_add_to_cart_case_clicks_the_control_it_declared(reported: Any) -> None:
    """QA-006, the reported defect: the declared target, nothing beside it."""
    outcome = outcome_of(reported, "QA-006")

    assert selectors_of(outcome) == ['role=link[name="Add to cart"]']
    assert 'name="Cart"' not in " ".join(selectors_of(outcome))


def test_a_declared_target_resolves_by_element_identity() -> None:
    """The route that was missing, stated on its own.

    A canonical target is a *declared* name for a control, and the generator
    writes it from the approved flow - so an element ID identifies a control
    exactly, without comparing any text. That is what tells `add-to-cart-link`
    from `cart-link` whatever their labels happen to share.
    """
    flow, segments = reported_flow(), reported_segments()
    evidence = EvidenceIndex.from_segments(segments)
    screen = next(s for s in flow.screens if s.screen_id == "prod-html")
    index = LocatorIndex.build(screen, flow, evidence)

    assert index.declared("add-to-cart-link")[0].describe() == 'link "Add to cart"'
    assert index.declared("cart-link")[0].describe() == 'link "Cart"'
    # And the identifier and the label are the same key, which is what the
    # unfolded separators used to prevent.
    assert match_key("add-to-cart-link") == "add to cart link"


@pytest.mark.parametrize(
    "target",
    ["add-to-cart-link", "add_to_cart_link", "Add to cart", "ADD TO CART", "add.to.cart.link"],
)
def test_equivalent_spellings_of_one_target_resolve_alike(target: str) -> None:
    """Separators and case are spelling, not meaning."""
    flow, segments = reported_flow(), reported_segments()
    index = LocatorIndex.build(
        next(s for s in flow.screens if s.screen_id == "prod-html"),
        flow,
        EvidenceIndex.from_segments(segments),
    )

    found, ambiguous = index.declared(target)

    assert not ambiguous
    assert found is not None and found.describe() == 'link "Add to cart"'


def test_the_longer_control_name_wins_over_the_shorter_one_inside_it() -> None:
    """Specificity before proximity, which is the coincidence that failed.

    `Cart` and `Add to cart` are both on this screen and `cart` is inside
    `add to cart`. The longer name is the more specific claim about what the
    step names, so it wins - the old rule returned whichever it met first.
    """
    flow, segments = reported_flow(), reported_segments()
    index = LocatorIndex.build(
        next(s for s in flow.screens if s.screen_id == "prod-html"),
        flow,
        EvidenceIndex.from_segments(segments),
    )

    found, ambiguous = index.in_prose("Click the 'Add to cart' link")

    assert not ambiguous
    assert found.describe() == 'link "Add to cart"'


def test_a_name_inside_a_longer_word_is_not_a_match() -> None:
    """A whole phrase, so `cart` does not match inside `cartography`."""
    segments = [
        segment(
            REF,
            "Screen.",
            source_type="html",
            metadata={
                "input_format": "walkthrough",
                "observation_kind": "screen",
                "url": "http://site.test/",
                "screen_key": "home",
                "controls": [{"role": "link", "name": "Cart"}],
            },
        )
    ]
    flow = flow_with("home", screen_refs=[REF])
    index = LocatorIndex.build(flow.screens[0], flow, EvidenceIndex.from_segments(segments))

    assert index.in_prose("Open the cartography overlay") == (None, False)
    assert index.in_prose("Open the Cart")[0].describe() == 'link "Cart"'


# --- 2. an inspection is not an interaction -----------------------------------


def test_the_navigation_check_case_performs_no_interaction(reported: Any) -> None:
    """QA-014, the reported defect: a presence check emits no click.

    And it is not quietly dropped either: the case is reported as needing a
    verifiable condition, which is what a presence check over six links
    actually needs.
    """
    outcome = outcome_of(reported, "QA-014")

    assert outcome.case is None, "nothing is emitted at all"
    assert outcome.status is ConversionStatus.UNCONVERTIBLE
    assert outcome.readiness is Readiness.MANUAL_ONLY
    assert outcome.export_tier is None
    kinds = {problem.kind for problem in outcome.problems}
    assert ProblemKind.UNMAPPABLE_EXPECTED_RESULT in kinds
    detail = " ".join(problem.detail for problem in outcome.problems)
    assert "inspects or verifies" in detail


@pytest.mark.parametrize(
    "action",
    [
        "Check top navigation links in cart",
        "Check that the Cart link is present",
        "Check the Cart link is visible",
        "Check the header links are displayed",
    ],
)
def test_a_presence_check_never_becomes_a_click(action: str) -> None:
    """Whatever the phrasing, an observation is read as one.

    Parameterised because the defect was not about one sentence: any `check`
    that describes a state was being converted into an interaction.
    """
    reading = read_operation_in_context(action, outcomes=("The links are present",))

    assert reading.operation is Operation.INSPECT, reading


def test_a_checkbox_toggle_is_still_an_interaction() -> None:
    """The other meaning of the same verb, and the reason it is ambiguous."""
    reading = read_operation_in_context("Check the 'Remember me' box", target_role="checkbox")

    assert reading.operation is Operation.CLICK
    assert "toggles" in reading.reason


def test_an_unsettled_toggle_falls_back_to_the_reading_that_emits_nothing() -> None:
    """Safety direction: never a state change on a coin toss.

    Nothing marks this as a toggle and nothing describes a state, so the
    verification reading stands - and an inspection with no verifiable
    condition is reported, which is a diagnostic rather than a click.
    """
    reading = read_operation_in_context("Check the thing")

    assert reading.operation is Operation.INSPECT
    assert reading.candidates == (Operation.CLICK, Operation.INSPECT)


# --- 3. the operation registry, as a contract ---------------------------------


def test_every_ambiguous_verb_declares_candidates_it_could_mean() -> None:
    """The registry is the single place ambiguity is declared.

    A verb cannot be ambiguous without saying what between, and every
    candidate has to be an operation the vocabulary knows - otherwise a
    resolution could name something no profile maps.

    A **primary reading is optional, and when absent must stay absent.** The
    state-changing verbs - "change", "increase", "set" - have no meaning that
    is safe to assume: whether the gesture is a click, an entry or a choice is
    a property of the control, so a default would be the silent
    reinterpretation this registry exists to prevent. What is required is that
    such a verb has no default *anywhere*, which is the second branch below:
    `read_operation`, the context-free reader, must answer `None` for it rather
    than let one meaning leak in through the single-valued table.
    """
    for verb, candidates in AMBIGUOUS_VERBS.items():
        assert len(set(candidates)) > 1, verb
        assert all(isinstance(candidate, Operation) for candidate in candidates)
        if verb in VERB_OPERATIONS:
            assert VERB_OPERATIONS[verb] in candidates, verb
        else:
            assert read_operation(f"{verb} the thing")[0] is None, (
                f"{verb} declares no primary reading, so nothing may supply one"
            )


def test_every_operation_declares_the_roles_it_can_act_on() -> None:
    """No operation is left without a compatibility answer."""
    assert set(OPERATION_ROLES) == set(Operation)


@pytest.mark.parametrize(
    ("operation", "role", "suits"),
    [
        (Operation.ENTER_TEXT, "textbox", True),
        (Operation.ENTER_TEXT, "link", False),
        (Operation.ENTER_TEXT, "button", False),
        (Operation.CLICK, "link", True),
        (Operation.CLICK, "button", True),
        (Operation.CLICK, "checkbox", True),
        (Operation.CHOOSE_OPTION, "combobox", True),
        (Operation.CHOOSE_OPTION, "link", False),
        (Operation.CHOOSE_OPTION, "button", False),
        (Operation.INSPECT, "heading", True),
        (Operation.INSPECT, "link", True),
        # A role the table has not heard of is accepted: the recorder's
        # vocabulary is its own, and a missing entry is not a mismatch.
        (Operation.CLICK, "treeitem", True),
        (Operation.ENTER_TEXT, "treeitem", True),
    ],
)
def test_role_compatibility_is_a_table_not_a_guess(
    operation: Operation, role: str, suits: bool
) -> None:
    assert operation_suits_role(operation, role) is suits


def test_filling_a_link_is_refused_rather_than_emitted() -> None:
    """The compatibility rule through the converter, end to end."""
    segments = [
        segment(
            REF,
            "Screen.",
            source_type="html",
            metadata={
                "input_format": "walkthrough",
                "observation_kind": "screen",
                "url": "http://site.test/",
                "screen_key": "home",
                "controls": [{"role": "link", "name": "Newsletter"}],
            },
        )
    ]
    report = convert_suite(
        suite_with(
            qa_case(
                steps=[
                    {
                        "action": "Enter the address",
                        "target": "Newsletter",
                        "test_data": "a@b.test",
                    }
                ]
            )
        ),
        flow_with("home", screen_refs=[REF]),
        segments,
    )

    problem = next(p for p in report.problems if p.kind is ProblemKind.INCOMPATIBLE_TARGET)
    assert 'link "Newsletter"' in problem.detail
    assert "enter_text" in problem.detail
    assert problem.blocks_execution
    assert report.cases == (), "nothing is emitted for it"


# --- 4. a declared target is never swapped for another control ----------------


def two_control_segments() -> list[SourceSegment]:
    return [
        segment(
            REF,
            "Screen.",
            source_type="html",
            metadata={
                "input_format": "walkthrough",
                "observation_kind": "screen",
                "url": "http://site.test/",
                "screen_key": "home",
                "controls": [
                    {"role": "button", "name": "Save"},
                    {"role": "button", "name": "Save and close"},
                ],
            },
        )
    ]


def test_a_target_that_resolves_to_nothing_is_reported_not_substituted() -> None:
    """The prose fallback that produced the reported defect is gone.

    The step names a control the evidence does not record, and its sentence
    mentions one it does. The old resolver read the sentence; this one reports
    the declared target, because a case cannot be given a different control
    because the one it named is missing.
    """
    report = convert_suite(
        suite_with(qa_case(steps=[{"action": "Click Save and close", "target": "discard-btn"}])),
        flow_with("home", screen_refs=[REF]),
        two_control_segments(),
    )

    problem = next(p for p in report.problems if p.kind is ProblemKind.MISSING_LOCATOR)
    assert "'discard-btn'" in problem.detail
    assert report.cases == ()


def test_a_step_with_no_declared_target_may_still_name_one_in_its_action() -> None:
    """Prose reading is not gone - it is what a step without a target gets."""
    report = convert_suite(
        suite_with(
            qa_case(
                steps=[{"action": "Click Save and close"}],
                expected_result="The user is redirected to /dashboard.html",
            )
        ),
        flow_with("home", screen_refs=[REF]),
        two_control_segments(),
    )

    assert selectors_of(report.outcomes[0]) == ['role=button[name="Save and close"]']


def test_two_controls_with_one_name_stay_ambiguous() -> None:
    """A valid but non-unique target is ambiguous until the evidence tells them
    apart - `.first` is the guess that makes a test pass against the wrong
    element."""
    segments = [
        segment(
            REF,
            "Screen.",
            source_type="html",
            metadata={
                "input_format": "walkthrough",
                "observation_kind": "screen",
                "url": "http://site.test/",
                "screen_key": "home",
                "controls": [
                    {"role": "button", "name": "Open"},
                    {"role": "link", "name": "Open"},
                ],
            },
        )
    ]
    report = convert_suite(
        suite_with(qa_case(steps=[{"action": "Click Open", "target": "Open"}])),
        flow_with("home", screen_refs=[REF]),
        segments,
    )

    assert {p.kind for p in report.problems} >= {ProblemKind.AMBIGUOUS_LOCATOR}
    assert report.cases == ()


def test_identical_labels_on_two_screens_stay_distinguishable() -> None:
    """The scoping that specificity must not override.

    One label, two screens, two controls - and the case says which screen it
    runs on. An equally specific name elsewhere is no reason to doubt it.
    """
    segments = [
        segment(
            REF,
            "Home.",
            source_type="html",
            ordinal=0,
            metadata={
                "input_format": "walkthrough",
                "observation_kind": "screen",
                "url": "http://site.test/",
                "screen_key": "home",
                "controls": [{"role": "button", "name": "Send"}],
            },
        ),
        segment(
            "seg_a1b2c3_0001",
            "Cart.",
            source_type="html",
            ordinal=1,
            metadata={
                "input_format": "walkthrough",
                "observation_kind": "screen",
                "url": "http://site.test/cart",
                "screen_key": "cart",
                "controls": [{"role": "link", "name": "Send"}],
            },
        ),
    ]
    flow = Flow.model_validate(
        {
            "schema_version": 1,
            "name": "Demo",
            "source_refs": [ref()],
            "screens": [
                {"screen_id": "home", "name": "Home", "source_refs": [ref()]},
                {"screen_id": "cart", "name": "Cart", "source_refs": [ref("seg_a1b2c3_0001")]},
            ],
        }
    )

    for screen_id, expected in (("home", "button"), ("cart", "link")):
        report = convert_suite(
            suite_with(
                qa_case(
                    screen_id=screen_id,
                    steps=[{"action": "Click Send"}],
                    expected_result="The user is redirected to /dashboard.html",
                )
            ),
            flow,
            segments,
        )
        assert selectors_of(report.outcomes[0]) == [f'role={expected}[name="Send"]']


# --- 5. order, inputs and provenance -----------------------------------------


def test_a_multi_step_case_keeps_its_order_and_its_inputs() -> None:
    """Three steps, three emitted interactions, in order, with their values."""
    segments = [
        segment(
            REF,
            "Form.",
            source_type="html",
            metadata={
                "input_format": "walkthrough",
                "observation_kind": "screen",
                "url": "http://site.test/form",
                "screen_key": "form",
                "controls": [
                    {"role": "textbox", "name": "Email"},
                    {"role": "textbox", "name": "Message"},
                    {"role": "button", "name": "Send"},
                ],
            },
        )
    ]
    report = convert_suite(
        suite_with(
            qa_case(
                screen_id="form",
                steps=[
                    {"action": "Enter the email", "target": "Email", "test_data": "a@b.test"},
                    {"action": "Enter the message", "target": "Message", "test_data": "Hello"},
                    {"action": "Click Send", "target": "Send"},
                ],
                expected_result="The user is redirected to /thanks.html",
            )
        ),
        flow_with("form", screen_refs=[REF]),
        segments,
    )

    emitted = [step.to_dict() for step in report.outcomes[0].case.steps]
    assert emitted[0]["action"] == "goto"
    assert [step["action"] for step in emitted[1:]] == ["fill", "fill", "click"]
    assert [step.get("value") for step in emitted[1:]] == ["a@b.test", "Hello", None]
    assert [step.get("selector") for step in emitted[1:]] == [
        'role=textbox[name="Email"]',
        'role=textbox[name="Message"]',
        'role=button[name="Send"]',
    ]


def test_every_diagnostic_names_its_case_and_its_path(reported: Any) -> None:
    """Diagnostics stay addressable: case ID, path, and the segments involved."""
    ids = {case.test_id for case in reported_suite().qa}

    for problem in reported.problems:
        assert problem.test_id in ids
        assert problem.path
        assert problem.detail.strip()
        assert isinstance(problem.blocks_execution, bool)


def test_a_semantic_mismatch_blocks_execution_rather_than_exporting(reported: Any) -> None:
    """Exploratory export does not carry a semantically wrong step.

    The two kinds this fix adds are blocking, so a case cannot reach either
    tier with an action that does not mean what it says.
    """
    semantic = {ProblemKind.AMBIGUOUS_OPERATION, ProblemKind.INCOMPATIBLE_TARGET}
    for outcome in reported.outcomes:
        offending = [p for p in outcome.problems if p.kind in semantic]
        if offending:
            assert all(problem.blocks_execution for problem in offending)
            assert outcome.export_tier is None


# --- 6. the report accounts for the whole suite -------------------------------


def test_every_canonical_case_is_accounted_for(reported: Any) -> None:
    """No case is dropped, whatever became of it."""
    suite = reported_suite()

    assert {outcome.test_id for outcome in reported.outcomes} == {case.test_id for case in suite.qa}
    assert sum(reported.counts().values()) == len(suite.qa)


@pytest.mark.parametrize("tier", list(ExportTier))
def test_the_artifact_holds_exactly_the_cases_the_report_says(
    reported: Any, tier: ExportTier
) -> None:
    """Readiness, export tier and artifact agree."""
    artifact = reported.artifact(tier)

    assert [case["id"] for case in artifact] == [
        outcome.test_id for outcome in reported.outcomes if outcome.exported_in(tier)
    ]
    for case in artifact:
        outcome = outcome_of(reported, case["id"])
        assert outcome.case is not None
        assert outcome.readiness in tier.readinesses


def test_conversion_is_deterministic_and_leaves_the_suite_alone() -> None:
    """Twice over the same inputs, the same answer, and nothing mutated."""
    suite, flow, segments = reported_suite(), reported_flow(), reported_segments()
    before = suite.model_dump(mode="json")

    first = convert_suite(suite, flow, segments)
    second = convert_suite(suite, flow, segments)

    assert first.to_dict(ExportTier.WITH_EXPLORATORY) == second.to_dict(ExportTier.WITH_EXPLORATORY)
    assert suite.model_dump(mode="json") == before


# --- 7. the profile decides, not the converter --------------------------------


def profile_without(operation: Operation) -> RunnerProfile:
    """The Playwright profile with one operation removed."""
    from dataclasses import replace

    return replace(
        PLAYWRIGHT_RUNNER,
        name="limited",
        operations={
            candidate: support
            for candidate, support in PLAYWRIGHT_RUNNER.operations.items()
            if candidate is not operation
        },
    )


def test_an_operation_the_profile_lacks_is_reported_not_substituted() -> None:
    """A capability gap is a capability gap, never a nearby operation."""
    segments = two_control_segments()
    report = convert_suite(
        suite_with(qa_case(steps=[{"action": "Click Save", "target": "Save"}])),
        flow_with("home", screen_refs=[REF]),
        segments,
        runner=profile_without(Operation.CLICK),
    )

    problem = next(p for p in report.problems if p.kind is ProblemKind.UNSUPPORTED_CAPABILITY)
    assert "'click'" in problem.detail
    assert "limited" in problem.detail
    assert report.cases == ()


def test_the_same_case_converts_under_a_profile_that_has_the_operation() -> None:
    """The control: the gap was the profile's, not the case's."""
    report = convert_suite(
        suite_with(
            qa_case(
                steps=[{"action": "Click Save", "target": "Save"}],
                expected_result="The user is redirected to /dashboard.html",
            )
        ),
        flow_with("home", screen_refs=[REF]),
        two_control_segments(),
        runner=PLAYWRIGHT_RUNNER,
    )

    assert selectors_of(report.outcomes[0]) == ['role=button[name="Save"]']


# --- 7. a radio is one option, not a list of them -----------------------------


@pytest.mark.parametrize("role", ["radio", "switch", "checkbox"])
def test_selecting_a_toggle_is_a_click_and_needs_no_value(role: str) -> None:
    """The reported defect: "Select the 'Room' radio option" wanted a value.

    `radio` and `switch` are in both `_CHOICE_ROLES` and `_TOGGLE_ROLES`, and
    the `{CHOOSE_OPTION, CLICK}` branch tested the choice set first - so a
    radio read as "choose a value from this" and the step was reported
    `missing_value`. A radio *is* one option: the target names which one, there
    is no value to supply, and the gesture is a click. Nothing was missing from
    the case at all.
    """
    reading = read_operation_in_context("Select the 'Room' radio option", target_role=role)

    assert reading.operation is Operation.CLICK
    assert "toggles rather than a list" in reading.reason


def test_selecting_from_a_real_list_still_needs_its_value() -> None:
    """The control: the fix is about toggles, not about choices in general.

    A combobox holds many options and the case has to say which, so the
    missing value is still a missing value.
    """
    reading = read_operation_in_context("Select the claim reason", target_role="combobox")

    assert reading.operation is Operation.CHOOSE_OPTION
    assert "offers a choice" in reading.reason


def test_a_named_value_still_chooses_even_on_a_toggle_role() -> None:
    """The documented value-first rule is untouched.

    A capture's role fidelity is imperfect, so a step that names what to choose
    is choosing - that precedence was deliberate and still comes first.
    """
    reading = read_operation_in_context(
        "Select the consent option", target_role="switch", test_data="Yes"
    )

    assert reading.operation is Operation.CHOOSE_OPTION
    assert "names the value to choose" in reading.reason


def test_a_radio_step_converts_to_a_click_on_that_radio() -> None:
    """End to end through the converter, not just the reader."""
    flow = Flow.model_validate(
        {
            "schema_version": 1,
            "name": "Filters",
            "source_refs": [ref()],
            "screens": [
                {
                    "screen_id": "home",
                    "name": "Home",
                    "source_refs": [ref()],
                    "elements": [
                        {
                            "element_id": "room_radio",
                            "label": "Room",
                            "element_type": "radio",
                            "source_refs": [ref()],
                        }
                    ],
                }
            ],
        }
    )
    report = convert_suite(
        suite_with(
            qa_case(
                steps=[{"action": "Select the 'Room' radio option", "target": "room_radio"}],
                expected_result='The page shows "Room".',
            )
        ),
        flow,
        [segment(REF, "The screen at http://site.test/ offers a Room radio.")],
    )

    outcome = report.outcomes[0]
    assert selectors_of(outcome) == ['role=radio[name="Room"]']
    assert [step.action for step in outcome.case.steps] == ["goto", "click"]
    # No value was invented for it, and nothing is reported as missing.
    assert outcome.case.steps[1].value is None
    assert ProblemKind.MISSING_VALUE not in {p.kind for p in outcome.problems}


# --- 8. verbs about the resulting state ---------------------------------------


def test_a_state_changing_verb_with_a_value_chooses_on_a_choice_control() -> None:
    """ "Change the claim reason" + `Lost` + a dropdown is a choice.

    The verb says what the control should end up like and leaves the gesture
    unsaid. Both facts that settle it are already stated: the case names the
    value, and the approved flow declares the target a dropdown.
    """
    reading = read_operation_in_context(
        "Change the claim reason", target_role="combobox", test_data="Lost"
    )

    assert reading.operation is Operation.CHOOSE_OPTION


def test_a_state_changing_verb_with_a_value_types_into_a_text_control() -> None:
    reading = read_operation_in_context(
        "Update the postal code", target_role="textbox", test_data="560001"
    )

    assert reading.operation is Operation.ENTER_TEXT


def test_a_state_changing_verb_on_a_stepper_button_is_one_click() -> None:
    """ "Increase the adult count", target `inc_adults`, declared a button.

    The control changes the state by being activated, so one activation is the
    whole step. The flow's own element type is what says so.
    """
    reading = read_operation_in_context("Increase the adult count", target_role="button")

    assert reading.operation is Operation.CLICK
    assert "activated" in reading.reason


@pytest.mark.parametrize(
    ("action", "role", "value"),
    [
        # A value to apply, and nothing says how the target takes it.
        ("Change the recipient postal code", None, "560001"),
        # No value, and no control that changes state by being activated.
        ("Change the delivery window", "combobox", None),
        ("Change the postal code", None, None),
    ],
)
def test_a_state_changing_verb_the_case_does_not_settle_is_reported(
    action: str, role: str | None, value: str | None
) -> None:
    """The safety direction: unresolved, with the candidates, never a guess.

    Each of these would have been a different gesture under a different
    reading, and picking one would convert a test into another test.
    """
    reading = read_operation_in_context(action, target_role=role, test_data=value)

    assert reading.operation is None
    assert set(reading.candidates) == {
        Operation.CHOOSE_OPTION,
        Operation.ENTER_TEXT,
        Operation.CLICK,
    }
    assert reading.reason


def test_a_state_changing_verb_is_never_read_without_context() -> None:
    """No default anywhere: the context-free reader must answer nothing.

    If one of these verbs had a primary reading, every step using it would get
    that gesture whatever the control was - which is the silent
    reinterpretation the registry exists to prevent.
    """
    for action in ("Change the thing", "Increase the thing", "Set the thing"):
        assert read_operation(action)[0] is None, action
