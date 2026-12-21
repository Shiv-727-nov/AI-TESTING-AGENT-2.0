"""Why a QA case does or does not become executable, and who is to blame.

A ParcelPilot suite of 110 QA cases reported **54 that would not execute**, and
the reasons it gave were mostly wrong about *whose* problem each was. This file
pins the five findings and the invariants that stop each recurring. Every one is
about a mechanism rather than about ParcelPilot, and the parametrised cases say
so: the element types, verbs and shapes here are the *classes* involved, not the
particular strings one suite happened to use.

**The findings.**

1. A *document* reconstruction names what a specification describes - a list
   of options, an evidence checklist, a status indicator - and `ELEMENT_ROLES`
   knew only the interactive types a *walkthrough* records. 16 of the 54 cases
   declared such an element. **Teaching the table those types was tried and
   reverted**, and the reason is the finding: a canonical "Click available
   slots list" became `click role=list[name="available slots"]`, which clicks
   the `<ul>` and not the slot inside it. It runs, it passes, and it selects
   nothing. What those 16 need is evidence identifying the *item*, which is a
   reconstruction change. The lasting fix is the diagnostic: the case is still
   blocked, but it now says the flow declares the target and names what about
   it cannot be addressed, rather than sending a reader to look for a missing
   element. `numeric_input` is the shape that *was* a table gap and is fixed.
2. An unexpressible inspection was reported under the same kind as an
   unexpressible *expected result*, which told a reader to quote an outcome
   when what was needed was a control to point at. It now has its own kind.
   **Making it non-blocking was tried and withdrawn**: measured alone it moved
   readiness 46 -> 46, and it broke the invariant that one canonical step
   becomes one runner step - the guard against a step being silently dropped.
3. Verbs a real generator uses - `attempt to`, `perform`, `access`, `compare`,
   `look up` - were absent, so steps that read perfectly were reported as
   unreadable. Wrapper verbs are the sharpest case: the operation is whatever
   follows them.
4. "Double-click" was reported as a verb nobody can read. It reads fine; the
   *runner* has no double click. Those point at different people.
5. `ConversionStatus` was measured on steps carrying no blocking problem rather
   than on steps that produced runner output, so a problem becoming
   non-blocking moved the statistic without anything new being expressed.

**What is deliberately *not* fixed, and must stay that way.** A container or
`display` element gets no locator, because one would resolve to the wrapper
rather than to the thing the case means - a step that runs and tests something
else, which is worse than a step that does not run. A quoted literal from a
specification is a quote of the *document*, not evidence the application
renders it, so it never becomes a `text_contains` assertion on its own. An
unresolved step keeps its case out of the artifact. A prerequisite naming
seeded data stays unsatisfied. Each has a test here.

Offline: synthetic flows, segments and suites. No provider, no database, no
browser.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from app.schemas.flow import Flow
from app.schemas.testing import TestSuite
from app.testgen.phase2 import (
    PLAYWRIGHT_RUNNER,
    ConversionStatus,
    ProblemKind,
    Readiness,
    convert_suite,
)
from app.testgen.phase2.evidence import ELEMENT_ROLES
from app.testgen.phase2.intent import (
    AMBIGUOUS_VERBS,
    VERB_OPERATIONS,
    WRAPPER_VERBS,
    Operation,
    effective_verb,
    read_operation,
)
from tests.test_testgen_phase2 import REF, prose_segments, ref

URL = "https://app.example.test"
SCREEN = "s01-home"


def spec_segments(*extra: str) -> list[Any]:
    """Segments as a PDF specification yields them: prose, with a URL in it."""
    return prose_segments(
        f"The portal at {URL} is described below. " + " ".join(extra),
        source_type="pdf",
    )


def flow_with_element(
    element_id: str, *, element_type: str, label: str, screen_id: str = SCREEN
) -> Flow:
    """A one-screen flow declaring one element, as a document reconstruction does."""
    return Flow.model_validate(
        {
            "schema_version": 1,
            "name": "Portal",
            "screens": [
                {
                    "screen_id": screen_id,
                    "name": "Home",
                    "elements": [
                        {
                            "element_id": element_id,
                            "label": label,
                            "element_type": element_type,
                            "source_refs": [ref()],
                        }
                    ],
                    "source_refs": [ref()],
                }
            ],
            "source_refs": [ref()],
        }
    )


def case(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "test_id": "QA-001",
        "title": "a case",
        "objective": "Verify the thing the specification describes.",
        "application_area": "portal",
        "category": "functional",
        "test_type": ["functional"],
        "behavior_support": "explicit",
        "test_level": "UI",
        "screen_id": SCREEN,
        "preconditions": [],
        "steps": [{"step_number": 1, "action": "Click the control", "target": "el-1"}],
        "expected_result": 'The screen shows "Done".',
        "assertions": [
            {"assertion": 'The text "Done" is shown.', "verification_method": "UI text"}
        ],
        "priority": "medium",
        "source_refs": [ref()],
    }
    base.update(overrides)
    return base


def suite(*cases: dict[str, Any]) -> TestSuite:
    return TestSuite.model_validate(
        {
            "qa": list(cases),
            "developer": [
                {
                    "test_id": "UT-001",
                    "title": "a unit test",
                    "component": "portal",
                    "function_under_test": "render",
                    "framework": "pytest",
                    "assertions": ["renders"],
                    "source_refs": [ref()],
                }
            ],
        }
    )


def convert(flow: Flow, *cases: dict[str, Any], segments: list[Any] | None = None):
    return convert_suite(suite(*cases), flow, segments if segments is not None else spec_segments())


def outcome_of(report, test_id: str = "QA-001"):
    return next(o for o in report.outcomes if o.test_id == test_id)


# --- 1. which declared element types yield a locator, and which may not -------

#: Types the table maps, each with the ARIA role it genuinely has. A declared
#: element of one of these resolves, so a case naming it is not blocked for the
#: element's spelling. `numeric_input` is the shape that was a real table gap:
#: a number field was unlocatable purely for being spelled `numeric_input`
#: rather than `number_input`. Parametrised because the class of defect is "a
#: spelling the table has not been taught", not "the table lacked `number`".
LOCATABLE_TYPES = [
    ("button", "button"),
    ("link", "link"),
    ("text_input", "textbox"),
    ("numeric_input", "textbox"),
    ("dropdown", "combobox"),
    ("checkbox", "checkbox"),
    ("table", "table"),
    ("region", "region"),
]

#: Types a document reconstruction writes that the table deliberately does
#: **not** map: a container, a status display, a read-only text. Mapping them
#: made eight cases leave the blocked set by clicking wrappers. See finding 1.
UNMAPPED_TYPES = ["list", "checklist", "timeline", "status_indicator", "display"]


@pytest.mark.parametrize(("element_type", "role"), LOCATABLE_TYPES)
def test_a_declared_element_of_a_mapped_type_resolves(element_type: str, role: str) -> None:
    """The evidence is there and the case declares it, so it must not be hidden."""
    report = convert(
        flow_with_element("el-1", element_type=element_type, label="Confirm entry"),
        case(steps=[{"step_number": 1, "action": "Click the control", "target": "el-1"}]),
    )

    assert ELEMENT_ROLES[element_type] == role
    built = outcome_of(report).case
    assert built is not None, f"{element_type} declared and still unlocatable"
    assert built.steps[-1].selector == f'role={role}[name="Confirm entry"]'
    assert ProblemKind.MISSING_LOCATOR not in {p.kind for p in report.problems}


@pytest.mark.parametrize("element_type", UNMAPPED_TYPES)
def test_a_container_or_display_type_is_given_no_locator(element_type: str) -> None:
    """The boundary, and it is deliberate - not an oversight to be fixed later.

    A locator here resolves to the container rather than to the thing the case
    means. The case stays blocked, nothing is invented from the label, and the
    diagnostic names the element the flow declares so a reader is told what
    about it cannot be addressed.
    """
    assert element_type not in ELEMENT_ROLES

    report = convert(
        flow_with_element("el-1", element_type=element_type, label="available slots"),
        case(steps=[{"step_number": 1, "action": "Click the control", "target": "el-1"}]),
    )

    assert outcome_of(report).case is None
    detail = next(p.detail for p in report.problems if p.kind is ProblemKind.MISSING_LOCATOR)
    assert "el-1" in detail, "the diagnostic names the element the flow declares"
    assert "available slots" not in json.dumps(
        [o.case.to_dict() for o in report.outcomes if o.case]
    ), "and no selector is invented from the label"


# --- 2. an unresolved step keeps its case out, inspection or not ---------------


def test_an_unexpressible_inspection_is_reported_under_its_own_kind() -> None:
    """A distinct kind, because the remedy differs - and it still blocks.

    `UNVERIFIABLE_INSPECTION` says one mid-case *look* could not be expressed;
    `UNMAPPABLE_EXPECTED_RESULT` says the case's own objective could not be.
    Collapsing them told a reader to quote an outcome when what was needed was
    a control to point at. Non-blocking was tried and withdrawn - see the
    module docstring, finding 2.
    """
    report = convert(
        flow_with_element("el-1", element_type="button", label="Confirm"),
        case(
            steps=[
                {"step_number": 1, "action": "Click the control", "target": "el-1"},
                {"step_number": 2, "action": "View the status counts section"},
            ]
        ),
    )

    reported = [p for p in report.problems if p.kind is ProblemKind.UNVERIFIABLE_INSPECTION]
    assert reported, "reported under its own kind, not as an expected-result gap"
    assert reported[0].blocks_execution, "and it keeps the case out of the artifact"
    assert outcome_of(report).case is None


def test_a_case_blocked_only_by_an_inspection_is_manual_only() -> None:
    """Not `needs_information`: nobody can supply a pair of eyes.

    The new kind had to be added to `assess`'s manual-only set or it silently
    reclassified - 27 ParcelPilot cases moved to `needs_information`, promising
    a reader that a locator would fix a case that needs a human.
    """
    report = convert(
        flow_with_element("el-1", element_type="button", label="Confirm"),
        case(
            steps=[{"step_number": 1, "action": "View the counts"}],
            expected_result="The counts look plausible.",
            assertions=[],
        ),
    )

    assert outcome_of(report).assessment.readiness is Readiness.MANUAL_ONLY


def test_every_canonical_step_becomes_exactly_one_runner_step() -> None:
    """The invariant the withdrawn non-blocking inspection broke, pinned locally."""
    report = convert(
        flow_with_element("el-1", element_type="button", label="Confirm"),
        case(
            steps=[
                {"step_number": n, "action": "Click the control", "target": "el-1"}
                for n in (1, 2, 3)
            ]
        ),
    )

    built = outcome_of(report).case
    assert built is not None
    # Three canonical steps, plus the opening navigation the conversion inserts.
    assert [st.action for st in built.steps] == ["goto", "click", "click", "click"]


def test_an_unresolvable_action_step_still_discards_the_whole_case() -> None:
    """The invariant the fix above must not touch.

    A case missing a *click* runs and tests something else entirely, so it is
    never emitted. Only an inspection is safe to drop.
    """
    report = convert(
        flow_with_element("el-1", element_type="button", label="Confirm"),
        case(
            steps=[
                {"step_number": 1, "action": "Click the control", "target": "el-1"},
                {"step_number": 2, "action": "Click the other thing", "target": "nope"},
            ]
        ),
    )

    assert outcome_of(report).case is None
    assert ProblemKind.MISSING_LOCATOR in {p.kind for p in report.problems}


def test_a_case_with_no_expressible_step_is_not_emitted() -> None:
    """`goto` plus an assertion is not a case that did what it said.

    Withdrawn deliberately: for a document-sourced suite a quoted literal is a
    quote of the *specification*, not evidence the application renders it, so a
    case resting entirely on one would claim a readiness it had not earned.
    """
    report = convert(
        flow_with_element("el-1", element_type="display", label="status counts"),
        case(
            steps=[{"step_number": 1, "action": "View the counts"}],
            expected_result='The dashboard displays "status counts".',
            assertions=[],
        ),
    )

    assert outcome_of(report).case is None
    assert outcome_of(report).status is ConversionStatus.UNCONVERTIBLE
    assert ProblemKind.NO_RESOLVED_STEPS in {p.kind for p in report.problems}


# --- 3. the verb vocabulary ------------------------------------------------------


@pytest.mark.parametrize(
    ("action", "expected"),
    [
        ("Access the claim centre", Operation.NAVIGATE),
        ("Reach the dashboard", Operation.NAVIGATE),
        ("Compare the status to the timeline", Operation.INSPECT),
        ("Watch the indicator", Operation.INSPECT),
        # Unchanged readings, so the additions cannot have displaced one.
        ("Click Save", Operation.CLICK),
        ("Enter the email", Operation.ENTER_TEXT),
        ("Observe the panel", Operation.INSPECT),
        ("Navigate to the portal", Operation.NAVIGATE),
    ],
)
def test_a_verb_in_an_existing_family_reads_as_that_family(
    action: str, expected: Operation
) -> None:
    assert read_operation(action)[0] is expected


@pytest.mark.parametrize(
    ("action", "verb"),
    [
        ("Attempt to edit the event", "edit"),
        ("Attempt confirm with an old quote", "confirm"),
        ("Try to submit the form", "submit"),
        ("Perform a lookup", "lookup"),
        ("Perform the submission", "submission"),
        ("Proceed to click Save", "click"),
        # Not a wrapper, so untouched.
        ("Click Save", "click"),
        # A wrapper with nothing after it names no operation and must not
        # borrow one from the next sentence.
        ("Attempt", "attempt"),
    ],
)
def test_a_wrapper_verb_delegates_to_the_verb_it_wraps(action: str, verb: str) -> None:
    """ "Attempt to X" says nothing about the gesture; X does.

    The wrapper is a framing, not an operation - `attempt` usually frames a
    negative test, and the thing to automate is still X. Reading the wrapper
    reported seven steps as unreadable verbs when the verb that mattered was
    the next word.
    """
    assert effective_verb(action) == verb


def test_every_wrapper_verb_is_absent_from_the_operation_table() -> None:
    """A wrapper must never resolve to an operation of its own."""
    for wrapper in WRAPPER_VERBS:
        assert wrapper not in VERB_OPERATIONS, wrapper


@pytest.mark.parametrize("verb", ["lookup", "search", "apply", "add", "edit"])
def test_a_genuinely_ambiguous_verb_is_resolved_in_context_not_defaulted(
    verb: str,
) -> None:
    """Two real readings and the case decides, or it is reported.

    "Look up a shipment" is typing the identifier or pressing the control that
    performs it. Defaulting to a click would silently drop the identifier.
    """
    assert verb in AMBIGUOUS_VERBS
    assert verb not in VERB_OPERATIONS
    assert len(AMBIGUOUS_VERBS[verb]) > 1


def test_an_ambiguous_verb_with_no_context_is_reported_not_guessed() -> None:
    """One word, because that is the word the generator wrote.

    `Lookup` is the ambiguous verb; the two-word "Look up" leads with `look`,
    which reads as an inspection and is a defensible reading of "look at". The
    distinction is recorded rather than smoothed over: a two-word lookahead
    would be a separate change with its own risks.
    """
    report = convert(
        flow_with_element("el-1", element_type="button", label="Confirm"),
        case(steps=[{"step_number": 1, "action": "Lookup the shipment"}]),
    )

    kinds = {p.kind for p in report.problems}
    assert ProblemKind.AMBIGUOUS_OPERATION in kinds
    assert outcome_of(report).case is None

    # And the two-word form reads as the inspection it looks like.
    assert read_operation("Look up the shipment")[0] is Operation.INSPECT


# --- 4. a runner gap is not a generator gap -------------------------------------


def test_a_double_click_is_reported_as_a_runner_gap_not_an_unreadable_verb() -> None:
    """The two blame different people, and only one of them is right here.

    The vendored runner implements navigate, fill, click, wait, assert, select,
    press, hover and scroll - and no double click. The verb reads perfectly.
    """
    assert read_operation("Double-click the Confirm button")[0] is Operation.DOUBLE_CLICK
    assert PLAYWRIGHT_RUNNER.operations.get(Operation.DOUBLE_CLICK) is None

    report = convert(
        flow_with_element("el-1", element_type="button", label="Confirm"),
        case(steps=[{"step_number": 1, "action": "Double-click the control", "target": "el-1"}]),
    )

    kinds = {p.kind for p in report.problems}
    assert ProblemKind.UNSUPPORTED_CAPABILITY in kinds
    assert ProblemKind.UNSUPPORTED_ACTION not in kinds
    assert outcome_of(report).case is None, "and it is still not executable"


def test_a_double_click_is_never_degraded_to_a_single_click() -> None:
    """An idempotency case tested with one click passes and tests nothing."""
    report = convert(
        flow_with_element("el-1", element_type="button", label="Confirm"),
        case(steps=[{"step_number": 1, "action": "Double-click the control", "target": "el-1"}]),
    )

    emitted = json.dumps([o.case.to_dict() for o in report.outcomes if o.case])
    assert '"click"' not in emitted


# --- 5. the statistics must mean what they say ----------------------------------


def test_conversion_status_counts_steps_that_produced_runner_output() -> None:
    """Not steps that merely carry no blocking problem.

    Once an unexpressible inspection stopped blocking, the looser measure moved
    two cases from `unconvertible` to `partial` without anything new being
    expressed. A statistic that moves when a diagnostic is reclassified is not
    measuring conversion.
    """
    report = convert(
        flow_with_element("el-1", element_type="display", label="counts"),
        case(steps=[{"step_number": 1, "action": "View the counts", "target": "el-1"}]),
    )

    assert outcome_of(report).status is ConversionStatus.UNCONVERTIBLE


def test_execution_ready_requires_the_case_to_act_for_itself() -> None:
    """A case whose only runner step is the inserted `goto` is not ready.

    It had nothing of its own expressed, so whatever it verifies rests on one
    quoted string. The criterion is reported, so the reason is visible.
    """
    report = convert(
        flow_with_element("el-1", element_type="button", label="Confirm"),
        case(steps=[{"step_number": 1, "action": "Click the control", "target": "el-1"}]),
    )
    assessment = outcome_of(report).assessment

    assert "case_acts_for_itself" in {c.name for c in assessment.criteria}
    assert assessment.readiness is Readiness.EXECUTION_READY


# --- 6. nothing is lost, and nothing is invented --------------------------------


def test_no_case_disappears_from_the_report_however_it_is_classified() -> None:
    """Every canonical case is accounted for, blocked ones included."""
    cases = [
        case(
            test_id="QA-001",
            steps=[{"step_number": 1, "action": "Click the control", "target": "el-1"}],
        ),
        case(test_id="QA-002", steps=[{"step_number": 1, "action": "Flibbertigibbet the thing"}]),
        case(test_id="QA-003", steps=[{"step_number": 1, "action": "View the counts"}]),
        case(
            test_id="QA-004",
            preconditions=["seed a shipment with state 'Booked' using the fixture"],
            steps=[{"step_number": 1, "action": "Click the control", "target": "el-1"}],
        ),
    ]
    report = convert(flow_with_element("el-1", element_type="button", label="Confirm"), *cases)

    assert {o.test_id for o in report.outcomes} == {
        "QA-001",
        "QA-002",
        "QA-003",
        "QA-004",
    }
    assert sum(report.counts().values()) == 4


def test_a_declared_prerequisite_that_cannot_be_established_blocks_the_case() -> None:
    """Seeded data is not something a browser can arrange, and saying so is right."""
    report = convert(
        flow_with_element("el-1", element_type="button", label="Confirm"),
        case(
            preconditions=["seed a shipment with state 'Booked' using the shipment fixture"],
            steps=[{"step_number": 1, "action": "Click the control", "target": "el-1"}],
        ),
    )

    assert ProblemKind.UNSATISFIED_PREREQUISITE in {p.kind for p in report.problems}
    assert outcome_of(report).assessment.readiness is not Readiness.EXECUTION_READY


def test_source_refs_and_step_order_survive_the_conversion() -> None:
    """Traceability and ordering are what every stage downstream depends on."""
    report = convert(
        flow_with_element("el-1", element_type="button", label="Eligible services"),
        case(
            steps=[
                {"step_number": 1, "action": "Click the control", "target": "el-1"},
                {"step_number": 2, "action": "Click the control again", "target": "el-1"},
            ]
        ),
    )

    built = outcome_of(report).case
    assert built is not None
    assert [s.action for s in built.steps] == ["goto", "click", "click"]
    for step in built.steps[1:]:
        assert REF in step.source_refs, "every step cites the segment that grounds it"
    assert built.url_source_refs, "the URL cites its evidence too"


def test_conversion_remains_deterministic_after_the_changes() -> None:
    """Same inputs, byte-identical output - the property the package promises."""
    flow = flow_with_element("el-1", element_type="button", label="Eligible services")
    first = convert(flow, case()).to_dict()
    second = convert(flow, case()).to_dict()

    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


# --- 7. the diagnostic names the stage that owes the fix ------------------------


def test_a_target_the_flow_declares_elsewhere_names_the_wrong_screen() -> None:
    """The evidence exists; the case points at the wrong screen.

    Owed to whoever set `screen_id`, not to whoever recorded the evidence -
    and the old message sent a reader looking for a missing element.
    """
    flow = Flow.model_validate(
        {
            "schema_version": 1,
            "name": "Portal",
            "screens": [
                {"screen_id": SCREEN, "name": "Home", "source_refs": [ref()]},
                {
                    "screen_id": "s02-claims",
                    "name": "Claims",
                    "elements": [
                        {
                            "element_id": "el-1",
                            "label": "Submit",
                            "element_type": "button",
                            "source_refs": [ref()],
                        }
                    ],
                    "source_refs": [ref()],
                },
            ],
            "source_refs": [ref()],
        }
    )
    report = convert(flow, case())

    detail = next(p.detail for p in report.problems if p.kind is ProblemKind.MISSING_LOCATOR)
    assert "declares on screen 's02-claims'" in detail
    assert "names the wrong screen" in detail


def test_a_target_the_flow_declares_nowhere_is_named_a_generation_fault() -> None:
    """The generator wrote a target the approved flow does not have.

    ParcelPilot's `submit-claim` and `refresh-quotes` are this: six cases
    pointed at elements no screen declares, which is not missing evidence and
    is not the converter's doing.
    """
    report = convert(
        flow_with_element("el-1", element_type="button", label="Confirm"),
        case(steps=[{"step_number": 1, "action": "Click submit", "target": "invented-id"}]),
    )

    detail = next(p.detail for p in report.problems if p.kind is ProblemKind.MISSING_LOCATOR)
    assert "declares on no screen at all" in detail
    assert "generation fault" in detail
    assert "missing evidence" in detail, "and says what it is not"
