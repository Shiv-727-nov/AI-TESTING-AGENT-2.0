"""Phase 2 conversion against the suite that produced an empty array (M7).

The failure this module exists for. A project's 15 approved QA cases converted
to **0 cases, 13 partial, 2 unconvertible**, and `?download=true` returned
`[]` - an export that reported a great deal and shipped nothing. The causes
were four, and none of them was the suite:

* **any unresolved detail was fatal.** A case whose steps all resolved was
  withheld because its expected result was a sentence no assertion can
  express, so one unmappable outcome discarded a runnable test. The runner
  treats `expected` as optional; a case with steps and no assertion still
  exercises the interaction.
* **navigation outcomes were unreadable.** "The application navigates to
  cart.html" names a destination the capture recorded, but the destination
  matcher only accepted a URL or a `/path`, so `cart.html` matched nothing.
* **locators came only from the capture's own control list.** The approved
  flow's elements - label, type and citations, signed off by a reviewer - were
  never consulted, and a control the capture named only inside an action
  observation was reachable only by accident.
* **a multi-field form step was one locator lookup.** "Fill checkout fields
  (Name, Country, City, Card, Month, Year)" with six `Label: value` pairs
  asked for one selector, found none, and failed - while the six fields were
  individually resolvable but for one.

The corpus in `tests/fixtures/phase2_reported_suite/` is that project's
approved suite, its pinned flow and its 27 capture segments, exported
read-only from the database. Tests that use it are regression tests in the
strict sense: they pin what the reported inputs produce. The rest are written
against the general rule, because the next suite will name different controls.

Offline throughout: no provider, no network, no database, no browser. The
runner is never executed - what is checked is that the artifact satisfies the
contract read from its source.
"""

import json
from pathlib import Path
from typing import Any

import pytest

from app.schemas.flow import Flow
from app.schemas.source import SourceSegment
from app.schemas.testing import TestSuite
from app.testgen.phase2 import (
    REDACTED,
    ConversionStatus,
    ExportTier,
    ProblemKind,
    Readiness,
    convert_suite,
)
from tests.test_testgen_phase2 import (
    REF,
    flow_with,
    qa_case,
    ref,
    segment,
    suite_with,
    walkthrough_segments,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "phase2_reported_suite"

#: Action and expected vocabularies the runner implements, read from
#: the vendored `app/execution/runner/playwright_runner.py`.
#: Duplicated from `tests/test_testgen_phase2.py` on purpose: these are the
#: contract, and a test that asserts the artifact is executable has to compare
#: against the runner's own branches rather than against our enum.
RUNNER_ACTIONS = frozenset(
    {
        "navigate",
        "goto",
        "open",
        "url",
        "fill",
        "type",
        "input",
        "write",
        "enter",
        "click",
        "press_button",
        "tap",
        "submit",
        "wait",
        "wait_for",
        "delay",
        "sleep",
        "assert",
        "verify",
        "expect",
        "check_text",
        "select",
        "choose",
        "press",
        "keypress",
        "keydown",
        "hover",
        "scroll",
    }
)
RUNNER_EXPECTED_TYPES = frozenset(
    {
        "url_contains",
        "url_not_contains",
        "title_contains",
        "page_title_contains",
        "element_visible",
        "visible",
        "assert_visible",
        "element_not_visible",
        "not_visible",
        "url_matches",
        "url_match",
        "text_contains",
        "contains_text",
        "not_text_contains",
        "not_contains_text",
        "no_dialog",
    }
)


def _load(name: str) -> Any:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def reported_suite() -> TestSuite:
    return TestSuite.model_validate(_load("suite.json"))


@pytest.fixture(scope="module")
def reported_flow() -> Flow:
    return Flow.model_validate(_load("flow.json"))


@pytest.fixture(scope="module")
def reported_segments() -> list[SourceSegment]:
    return [SourceSegment.model_validate(row) for row in _load("segments.json")]


@pytest.fixture(scope="module")
def reported(
    reported_suite: TestSuite, reported_flow: Flow, reported_segments: list[SourceSegment]
) -> Any:
    return convert_suite(reported_suite, reported_flow, reported_segments)


# --- 1. the reported suite now produces a runner artifact ----------------------


def test_the_corpus_is_the_reported_inputs(
    reported_suite: TestSuite, reported_flow: Flow, reported_segments: list[SourceSegment]
) -> None:
    """15 QA cases, 3 screens, 27 segments - the shape that failed."""
    assert len(reported_suite.qa) == 15
    assert len(reported_suite.developer) == 2
    assert [screen.screen_id for screen in reported_flow.screens] == [
        "home",
        "prod.html",
        "cart.html",
    ]
    assert len(reported_segments) == 27


def test_the_reported_suite_no_longer_exports_an_empty_array(reported: Any) -> None:
    """The reported failure, at the layer that caused it.

    Was 0 converted, 13 partial, 2 unconvertible and an empty download. Both
    axes are pinned exactly - if a change moves one, that is a behaviour change
    to be looked at, not a detail.

    The two tiers are the honest answer to "how many can we run". Three cases
    verify their own objective. Seven more will run faithfully and check
    nothing, which is useful and is not the same thing, so they are exported
    only when asked for.
    """
    counts = reported.counts()

    assert counts == {"converted": 3, "partial": 9, "unconvertible": 3}
    assert reported.readiness_counts() == {
        "execution_ready": 3,
        "exploratory": 7,
        "needs_information": 3,
        "manual_only": 2,
    }
    assert len(reported.artifact()) == 3, "the default export verifies something"
    assert len(reported.artifact(ExportTier.WITH_EXPLORATORY)) == 10
    assert sum(counts.values()) == 15, "every approved case is accounted for"
    assert sum(reported.readiness_counts().values()) == 15


def test_the_summary_tells_the_truth_about_what_is_executable(reported: Any) -> None:
    """Three questions, three answers, none of them inflated.

    A reader of the summary alone can tell how much was mapped, how much can
    verify itself, and how much the artifact they asked for contains.
    """
    payload = reported.to_dict()
    summary = payload["summary"]

    assert summary["cases_total"] == 15
    assert summary["converted"] == 3, "mapping"
    assert summary["readiness"]["execution_ready"] == 3, "verification"
    assert summary["exported"] == len(reported.artifact()) == 3, "the default tier"
    assert payload["export"]["tier"] == "execution_ready"
    assert payload["export"]["counts"] == {"execution_ready": 3, "with_exploratory": 10}

    exported = [case for case in payload["cases"] if case["exported"]]
    assert len(exported) == 3
    assert all(case["runner_case"] is not None for case in exported)

    # Asking for the exploratory tier changes which cases are marked exported
    # and nothing else about the conversion.
    wider = reported.to_dict(ExportTier.WITH_EXPLORATORY)
    assert sum(1 for case in wider["cases"] if case["exported"]) == 10
    assert wider["summary"]["converted"] == summary["converted"]
    assert [case["readiness"] for case in wider["cases"]] == [
        case["readiness"] for case in payload["cases"]
    ]


def test_every_emitted_case_satisfies_the_runner_contract(reported: Any) -> None:
    """The claim the export makes, checked against the runner's own source.

    Not "it is nonempty": every case has the five contract keys and nothing
    else, a URL the runner can normalise, at least one step, an action from the
    runner's synonym lists on every step, and an expected type it implements on
    every assertion.
    """
    artifact = reported.artifact(ExportTier.WITH_EXPLORATORY)
    assert artifact

    for case in artifact:
        assert sorted(case) == ["expected", "id", "name", "steps", "url"], case["id"]
        assert case["id"] and case["name"]
        assert case["url"].startswith("https://"), case["url"]
        assert case["steps"], f"{case['id']} has nothing to execute"
        for step in case["steps"]:
            assert step["action"] in RUNNER_ACTIONS, step
            assert set(step) <= {"action", "selector", "value"}, step
            assert step.get("selector") != ""
            assert all(value is not None for value in step.values()), step
        for expectation in case["expected"]:
            assert expectation["type"] in RUNNER_EXPECTED_TYPES, expectation
            assert set(expectation) <= {"type", "value", "selector"}, expectation


def test_every_emitted_case_navigates_before_it_interacts(reported: Any) -> None:
    """The runner does not navigate on its own.

    `url` is read only as a fallback target inside its `navigate` branch, so
    without a leading `goto` the first click would run against a blank page -
    which is the difference between an artifact that parses and one that runs.
    """
    for case in reported.artifact(ExportTier.WITH_EXPLORATORY):
        assert case["steps"][0] == {"action": "goto", "value": case["url"]}, case["id"]
        assert [step["action"] for step in case["steps"][1:]].count("goto") == 0


def test_the_artifact_carries_no_diagnostics_or_provenance(reported: Any) -> None:
    blob = json.dumps(reported.artifact(ExportTier.WITH_EXPLORATORY))

    for banned in (
        "source_refs",
        "seg_",
        "problems",
        "status",
        "canonical",
        "readiness",
    ):
        assert banned not in blob, banned


def test_converting_the_reported_suite_is_deterministic(
    reported_suite: TestSuite, reported_flow: Flow, reported_segments: list[SourceSegment]
) -> None:
    first = convert_suite(reported_suite, reported_flow, reported_segments).to_dict()
    second = convert_suite(reported_suite, reported_flow, reported_segments).to_dict()

    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


# --- 2. what each reported case became, and why --------------------------------


def outcome_of(report: Any, test_id: str) -> Any:
    return next(outcome for outcome in report.outcomes if outcome.test_id == test_id)


@pytest.mark.parametrize(
    ("test_id", "destination"),
    [
        ("QA-PROD-001", "prod.html"),  # "...and user remains on prod.html"
        ("QA-PROD-003", "cart.html"),  # "...navigates to cart.html"
        ("QA-PROD-005", "index.html"),  # "...navigates back to index.html (home)"
    ],
)
def test_a_navigation_outcome_becomes_url_contains(
    reported: Any, test_id: str, destination: str
) -> None:
    """The second cause: a destination the capture recorded, read at last.

    `cart.html` is not a `/path` and not a URL, which is why the old matcher
    missed all three. It is an observed screen key whose recorded URL really
    contains it, which is what makes the assertion true rather than plausible.
    """
    outcome = outcome_of(reported, test_id)

    assert outcome.status is ConversionStatus.CONVERTED
    assert [e.to_dict() for e in outcome.case.expected] == [
        {"type": "url_contains", "value": destination}
    ]
    assert outcome.case.expected[0].source_refs, "the assertion cites its evidence"


@pytest.mark.parametrize(
    ("test_id", "expected_result"),
    [
        ("QA-HOME-003", "The About Us modal opens, plays video, and then closes."),
        ("QA-HOME-004", "The carousel images rotate through the available items."),
        ("QA-HOME-005", "System should alert about the invalid email format."),
        ("QA-CART-002", "User is logged into the application from the cart."),
        ("QA-CART-003", "Account registration is submitted."),
        ("QA-CART-004", "The order modal closes and user remains on the cart view."),
        ("QA-CART-005", "Navigation menu expands or collapses."),
    ],
)
def test_an_inexpressible_outcome_is_reported_and_no_longer_withholds_the_case(
    reported: Any, test_id: str, expected_result: str
) -> None:
    """The first cause: a sentence no assertion can express is not a failure.

    None of these can become a runner assertion without inventing the text the
    application renders. Each case keeps its steps, is counted `partial` rather
    than `converted`, is classified `exploratory` rather than execution-ready,
    and is exported only when exploratory cases are asked for - with the
    outstanding assertion named.
    """
    outcome = outcome_of(reported, test_id)

    assert outcome.status is ConversionStatus.PARTIAL
    assert outcome.readiness is Readiness.EXPLORATORY
    assert outcome.export_tier is ExportTier.WITH_EXPLORATORY
    assert not outcome.exported_in(ExportTier.EXECUTION_READY)
    assert outcome.exported_in(ExportTier.WITH_EXPLORATORY)
    assert outcome.case.expected == (), "nothing was invented to fill the gap"
    assert "outcome_expressible" in [c.name for c in outcome.assessment.unmet]
    assert [problem.kind for problem in outcome.unresolved] == [
        ProblemKind.UNMAPPABLE_EXPECTED_RESULT
    ]
    assert expected_result in outcome.unresolved[0].detail
    assert outcome.canonical["expected_result"] == expected_result


@pytest.mark.parametrize(
    ("test_id", "field"),
    [("QA-HOME-001", "Name"), ("QA-CART-001", "Name")],
)
def test_a_form_whose_fields_do_not_all_resolve_is_not_filled_in_part(
    reported: Any, test_id: str, field: str
) -> None:
    """The fourth cause, fixed without overreaching.

    Both cases list their test data as `Label: value` pairs and all but one
    field resolves - the capture recorded no control named "Name" on either
    screen. The step is reported whole and the case is not emitted: a form
    filled in part submits different data, and the runner cannot tell.
    """
    outcome = outcome_of(reported, test_id)

    assert outcome.status is ConversionStatus.PARTIAL
    assert outcome.readiness is Readiness.NEEDS_INFORMATION
    assert outcome.export_tier is None, "a partly filled form is a different test"
    problem = next(
        problem for problem in outcome.problems if problem.kind is ProblemKind.MISSING_LOCATOR
    )
    assert problem.path.endswith(f"test_data[{field}]")
    assert problem.blocks_execution is True
    assert test_id not in json.dumps(reported.artifact(ExportTier.WITH_EXPLORATORY))


@pytest.mark.parametrize("test_id", ["QA-PROD-002", "QA-PROD-004"])
def test_a_descriptive_step_is_reported_and_never_becomes_a_click(
    reported: Any, test_id: str
) -> None:
    """ "Observe the price label", "Read the product description".

    Both describe reading the page, and neither quotes the text to look for.
    They are diagnosed as inspections whose expected text is missing - not
    mapped onto a click, and not turned into a page-wide assertion that would
    pass on any page.
    """
    outcome = outcome_of(reported, test_id)

    assert outcome.status is ConversionStatus.UNCONVERTIBLE
    assert outcome.readiness is Readiness.MANUAL_ONLY, "a human runs this case"
    assert outcome.export_tier is None
    kinds = {problem.kind for problem in outcome.problems}
    assert ProblemKind.UNMAPPABLE_EXPECTED_RESULT in kinds
    assert ProblemKind.NO_RESOLVED_STEPS in kinds
    step_problem = next(problem for problem in outcome.problems if problem.path == "steps[0]")
    # The diagnostic now names both ways an inspection can be expressed, since
    # declaring the control it inspects is the other one.
    assert "quote the expected text" in step_problem.detail
    assert "declare the control it inspects" in step_problem.detail


def test_a_control_the_capture_never_named_is_reported_not_guessed(
    reported: Any,
) -> None:
    """QA-HOME-002: "Click on a product link".

    The capture recorded that link's accessible name as "link", because the
    page gives it none. `role=link[name="link"]` would look grounded and match
    nothing, so the locator is reported as still to be discovered - and the
    case, whose only step that was, is unconvertible rather than wrong.
    """
    outcome = outcome_of(reported, "QA-HOME-002")

    assert outcome.status is ConversionStatus.UNCONVERTIBLE
    assert outcome.readiness is Readiness.NEEDS_INFORMATION, (
        "one discovered locator away from automation, which is not manual-only"
    )
    assert ProblemKind.MISSING_LOCATOR in {p.kind for p in outcome.problems}
    assert 'name="link"' not in json.dumps(reported.artifact(ExportTier.WITH_EXPLORATORY))


def test_the_blockers_group_the_cases_an_operator_can_unblock(reported: Any) -> None:
    """One locator discovered moves two cases, which the summary should say.

    Only what actually keeps a case out of the artifact is listed. An
    unexpressible *step* does - there is then nothing to run - while an
    unexpressible expected result does not, which is why the seven cases
    carrying one appear nowhere here.
    """
    blockers = reported.blockers()

    assert blockers["missing_locator"] == ["QA-CART-001", "QA-HOME-001", "QA-HOME-002"]
    assert blockers["no_resolved_steps"] == [
        "QA-HOME-002",
        "QA-PROD-002",
        "QA-PROD-004",
    ]
    # Grouped under its own kind since the rename: an unexpressible *step* and
    # an unexpressible *expected result* are different things to fix, and the
    # grouping is what an operator reads to decide what to supply.
    assert blockers["unverifiable_inspection"] == ["QA-PROD-002", "QA-PROD-004"], (
        "the two inspection steps, not the seven assertion gaps"
    )
    assert "unmappable_expected_result" not in blockers, (
        "an unexpressible expected result still keeps no case out of the artifact"
    )
    listed = {test_id for ids in blockers.values() for test_id in ids}
    assert listed == {
        "QA-CART-001",
        "QA-HOME-001",
        "QA-HOME-002",
        "QA-PROD-002",
        "QA-PROD-004",
    }
    assert all(
        outcome.export_tier is not None
        for outcome in reported.outcomes
        if outcome.test_id not in listed
    )


# --- 3. locators and values trace to the approved artifacts --------------------


def test_locators_resolve_to_controls_the_evidence_recorded(reported: Any) -> None:
    """Every selector in the artifact is a control the capture or flow names."""
    recorded = {
        f'role={control["role"]}[name="{control["name"]}"]'
        for seg in _load("segments.json")
        for control in (seg["metadata"].get("controls") or [])
    }
    recorded |= {
        f'role={seg["metadata"]["target_role"]}[name="{seg["metadata"]["target_name"]}"]'
        for seg in _load("segments.json")
        if seg["metadata"].get("target_name")
    }

    selectors = {
        step["selector"]
        for case in reported.artifact(ExportTier.WITH_EXPLORATORY)
        for step in case["steps"]
        if "selector" in step
    }

    assert selectors, "no locator was resolved at all"
    assert selectors <= recorded, selectors - recorded


def test_every_emitted_step_cites_the_segments_behind_it(reported: Any) -> None:
    """Traceability survives the conversion, in the report beside the artifact."""
    known = {row["segment_id"] for row in _load("segments.json")}

    for outcome in reported.outcomes:
        if outcome.case is None:
            continue
        assert outcome.case.url_source_refs, outcome.test_id
        for step in outcome.case.steps:
            assert set(step.source_refs) <= known, step
        reported_evidence = reported.to_dict(ExportTier.WITH_EXPLORATORY)["cases"]
        entry = next(c for c in reported_evidence if c["test_id"] == outcome.test_id)
        assert entry["evidence"]["url"], outcome.test_id
        assert len(entry["evidence"]["steps"]) == len(outcome.case.steps)


def test_values_are_the_approved_cases_own_test_data(
    reported: Any, reported_suite: TestSuite
) -> None:
    """Nothing filled is invented: QA-CART-002 is the suite's own credentials.

    The case supplies "Username: user1, Password: password123" and the two
    fills carry exactly those, each against the control the capture recorded.
    An exported value a reader cannot find in the approved case would be a
    fabrication, which is the thing this converter must never do.
    """
    outcome = outcome_of(reported, "QA-CART-002")
    approved = next(case for case in reported_suite.qa if case.test_id == "QA-CART-002")

    assert outcome.export_tier is ExportTier.WITH_EXPLORATORY
    fills = [step for step in outcome.case.steps if step.action == "fill"]
    assert [(step.selector, step.value) for step in fills] == [
        ('role=textbox[name="Username:"]', "user1"),
        ('role=textbox[name="Password:"]', "password123"),
    ]
    assert approved.steps[1].test_data == "Username: user1, Password: password123"


def test_the_canonical_case_survives_whatever_the_conversion_made_of_it(
    reported: Any, reported_suite: TestSuite
) -> None:
    """Conversion is additive: the signed-off case is handed back whole.

    Including for the five cases that are not in the artifact - a reader who
    sees "this needs a locator" can see the case that needs it.
    """
    approved = {case.test_id: case for case in reported_suite.qa}
    assert len(reported.outcomes) == len(approved)

    for outcome in reported.outcomes:
        case = approved[outcome.test_id]
        canonical = outcome.canonical
        assert canonical["title"] == case.title
        assert canonical["category"] == case.category.value
        assert canonical["priority"] == case.priority.value
        assert canonical["screen_id"] == case.screen_id
        assert canonical["expected_result"] == case.expected_result
        assert canonical["preconditions"] == list(case.preconditions)
        assert canonical["source_refs"] == [r.segment_id for r in case.source_refs]
        assert [step["action"] for step in canonical["steps"]] == [
            step.action for step in case.steps
        ]


# --- 4. the general rules, independent of that one suite ----------------------


@pytest.mark.parametrize("generic", ["link", "button", "textbox", "field", "input"])
def test_a_control_named_after_its_own_type_yields_no_locator(generic: str) -> None:
    """A recorder writes the kind of thing when a page gives it no name."""
    segments = [
        segment(
            REF,
            "Screen at /.",
            source_type="html",
            metadata={
                "input_format": "walkthrough",
                "observation_kind": "screen",
                "url": "http://site.test/",
                "screen_key": "home",
                "controls": [{"role": generic, "name": generic}],
            },
        )
    ]
    report = convert_suite(
        suite_with(qa_case(steps=[{"action": f"Click the {generic}"}])),
        flow_with("home", screen_refs=[REF]),
        segments,
    )

    assert report.artifact() == []
    assert ProblemKind.MISSING_LOCATOR in {p.kind for p in report.problems}


@pytest.mark.parametrize(
    ("element_type", "role"),
    [
        ("text_input", "textbox"),
        ("password_input", "textbox"),
        ("textarea", "textbox"),
        ("button", "button"),
        ("link", "link"),
        ("checkbox", "checkbox"),
        ("radio", "radio"),
        ("dropdown", "combobox"),
        ("region", "region"),
        # The reconstruction writes this spelling as well as `number_input`,
        # and an unknown type yields no target at all - so a numeric field was
        # unlocatable purely for how it was spelled.
        ("numeric_input", "textbox"),
    ],
)
def test_a_locator_resolves_from_an_approved_flow_element(element_type: str, role: str) -> None:
    """The third cause: the approved flow is evidence too.

    A reviewer signed off this element's label and type, and the element cites
    the segment behind it. A prose source that never lists controls still gets
    a locator this way - and the label is the accessible name, not a CSS path.
    """
    flow = Flow.model_validate(
        {
            "schema_version": 1,
            "name": "Demo",
            "source_refs": [ref()],
            "screens": [
                {
                    "screen_id": "home",
                    "name": "Home",
                    "source_refs": [ref()],
                    "elements": [
                        {
                            "element_id": "target",
                            "label": "Delivery notes",
                            "element_type": element_type,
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
                steps=[{"action": "Click the Delivery notes control"}],
                expected_result="The user is redirected to /dashboard.html",
            )
        ),
        flow,
        [
            segment(
                REF,
                "The screen at http://site.test/ has a Delivery notes control.",
            )
        ],
    )

    assert report.counts()["converted"] == 1, report.to_dict()["cases"]
    step = report.cases[0].steps[1]
    assert step.selector == f'role={role}[name="Delivery notes"]'
    assert step.source_refs == (REF,), "the element's own citation"


def test_an_unmapped_element_type_yields_no_locator() -> None:
    """A guessed role is a guessed selector, so an unknown type yields none."""
    flow = Flow.model_validate(
        {
            "schema_version": 1,
            "name": "Demo",
            "source_refs": [ref()],
            "screens": [
                {
                    "screen_id": "home",
                    "name": "Home",
                    "source_refs": [ref()],
                    "elements": [
                        {
                            "element_id": "target",
                            "label": "Delivery notes",
                            "element_type": "signature_pad",
                            "source_refs": [ref()],
                        }
                    ],
                }
            ],
        }
    )
    report = convert_suite(
        suite_with(qa_case(steps=[{"action": "Click the Delivery notes control"}])),
        flow,
        [segment(REF, "The screen at http://site.test/ has a Delivery notes control.")],
    )

    assert report.artifact() == []
    assert ProblemKind.MISSING_LOCATOR in {p.kind for p in report.problems}


@pytest.mark.parametrize("element_type", ["list", "display", "timeline", "checklist"])
def test_a_declared_element_no_locator_can_address_says_which_it_is(
    element_type: str,
) -> None:
    """The flow *does* name the target. The diagnostic has to say that.

    These element types describe something a specification mentions and no
    locator can address: a list of quotes, a timeline, a status display. The
    verdict is the same as for a name nothing recognises - the case is reported
    and not emitted, because the alternative is inventing a selector - but the
    *reason* is different, and so is what a reader should do about it.

    The old message said the target was "not a control the approved flow's
    elements or the recorded controls name", which sent a reader looking for a
    missing element that was in fact right there.

    These types staying unaddressable is deliberate and is the point of the
    second half of this test. Mapping `list` onto the ARIA `list` role would
    make a step that clicks the `<ul>` rather than the quote inside it - a step
    that runs, and does not do what the case says.
    """
    flow = Flow.model_validate(
        {
            "schema_version": 1,
            "name": "Demo",
            "source_refs": [ref()],
            "screens": [
                {
                    "screen_id": "home",
                    "name": "Home",
                    "source_refs": [ref()],
                    "elements": [
                        {
                            "element_id": "eligible-services",
                            "label": "Eligible services",
                            "element_type": element_type,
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
                steps=[{"action": "Click on a service quote", "target": "eligible-services"}],
                expected_result="The user is redirected to /dashboard.html",
            )
        ),
        flow,
        [segment(REF, "The screen at http://site.test/ lists the eligible services.")],
    )

    assert report.artifact() == [], "no selector may be invented for it"
    problem = next(item for item in report.problems if item.kind is ProblemKind.MISSING_LOCATOR)
    assert "does declare it" in problem.detail
    assert element_type in problem.detail
    # And it does not claim the flow never named the target.
    assert "not a control the approved flow's elements" not in problem.detail


def test_a_recorded_role_beats_the_element_type_table() -> None:
    """The capture saw the real ARIA role; the table is only the fallback."""
    flow = Flow.model_validate(
        {
            "schema_version": 1,
            "name": "Demo",
            "source_refs": [ref()],
            "screens": [
                {
                    "screen_id": "home",
                    "name": "Home",
                    "source_refs": [ref()],
                    "elements": [
                        {
                            "element_id": "login",
                            "label": "Log in",
                            # The reconstruction called it a link; the capture
                            # recorded role=button for the same name.
                            "element_type": "link",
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
                steps=[{"action": "Click the Log in control"}],
                expected_result="The user is redirected to /dashboard.html",
            )
        ),
        flow,
        walkthrough_segments(),
    )

    assert report.cases[0].steps[1].selector == 'role=button[name="Log in"]'


def test_a_step_resolves_against_its_own_screen_first() -> None:
    """Two screens, one label: the case says which screen it runs on.

    "Send message" is a different button in the contact form and in the cart's
    modal, so an unscoped index would be a coin toss.
    """
    segments = [
        segment(
            REF,
            "Screen home.",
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
            "Screen cart.",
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
                {
                    "screen_id": "cart",
                    "name": "Cart",
                    "source_refs": [ref("seg_a1b2c3_0001")],
                },
            ],
        }
    )
    report = convert_suite(
        suite_with(
            qa_case(
                screen_id="cart",
                steps=[{"action": "Click Send"}],
                expected_result="The user is redirected to /dashboard.html",
            )
        ),
        flow,
        segments,
    )

    assert report.cases[0].url == "http://site.test/cart"
    assert report.cases[0].steps[1].selector == 'role=link[name="Send"]'


# --- 5. multi-field form steps -------------------------------------------------


def form_segments() -> list[SourceSegment]:
    return [
        segment(
            REF,
            "Checkout screen.",
            source_type="html",
            metadata={
                "input_format": "walkthrough",
                "observation_kind": "screen",
                "url": "http://site.test/checkout",
                "screen_key": "checkout",
                "controls": [
                    {"role": "textbox", "name": "Country:"},
                    {"role": "textbox", "name": "City:"},
                    {"role": "textbox", "name": "Credit card:"},
                ],
            },
        )
    ]


def form_flow() -> Flow:
    return flow_with("checkout", screen_refs=[REF])


def test_a_multi_field_form_becomes_one_fill_per_field() -> None:
    """Each field its own locator, its own value, in the order written."""
    report = convert_suite(
        suite_with(
            qa_case(
                screen_id="checkout",
                steps=[
                    {
                        "action": "Fill the checkout fields",
                        "test_data": "Country: USA, City: NY, Card: 4111",
                    }
                ],
                expected_result="The user is redirected to /receipt.html",
            )
        ),
        form_flow(),
        form_segments(),
    )

    assert report.counts()["converted"] == 1, report.to_dict()["cases"]
    assert [step.to_dict() for step in report.cases[0].steps[1:]] == [
        {"action": "fill", "selector": 'role=textbox[name="Country:"]', "value": "USA"},
        {"action": "fill", "selector": 'role=textbox[name="City:"]', "value": "NY"},
        {
            "action": "fill",
            "selector": 'role=textbox[name="Credit card:"]',
            "value": "4111",
        },
    ]


def test_a_field_label_matches_a_recorded_name_as_a_whole_word() -> None:
    """ "Card" finds "Credit card:"; "Name" does not find "Username:".

    Substring matching would fill the username box from a field called Name,
    which is the kind of plausible wrong answer this module exists to prevent.
    """
    segments = [
        segment(
            REF,
            "Login screen.",
            source_type="html",
            metadata={
                "input_format": "walkthrough",
                "observation_kind": "screen",
                "url": "http://site.test/login",
                "screen_key": "login",
                "controls": [
                    {"role": "textbox", "name": "Username:"},
                    {"role": "textbox", "name": "Credit card:"},
                ],
            },
        )
    ]
    report = convert_suite(
        suite_with(
            qa_case(
                screen_id="login",
                steps=[
                    {
                        "action": "Fill the form",
                        "test_data": "Name: Ada, Card: 4111",
                    }
                ],
            )
        ),
        flow_with("login", screen_refs=[REF]),
        segments,
    )

    assert report.artifact() == []
    problem = next(p for p in report.problems if p.kind is ProblemKind.MISSING_LOCATOR)
    assert problem.path.endswith("test_data[Name]")
    assert "Username" not in json.dumps(report.to_dict()["cases"][0]["runner_case"] or {})


def test_an_ambiguous_field_label_resolves_to_neither_control() -> None:
    """Two controls match, so which box to fill is a guess - and it is reported."""
    segments = [
        segment(
            REF,
            "Transfer screen.",
            source_type="html",
            metadata={
                "input_format": "walkthrough",
                "observation_kind": "screen",
                "url": "http://site.test/transfer",
                "screen_key": "transfer",
                "controls": [
                    {"role": "textbox", "name": "Source account"},
                    {"role": "textbox", "name": "Target account"},
                    {"role": "textbox", "name": "Amount"},
                ],
            },
        )
    ]
    report = convert_suite(
        suite_with(
            qa_case(
                screen_id="transfer",
                steps=[
                    {
                        "action": "Fill the transfer form",
                        "test_data": "Account: 12345, Amount: 10",
                    }
                ],
            )
        ),
        flow_with("transfer", screen_refs=[REF]),
        segments,
    )

    assert report.artifact() == []
    problem = next(p for p in report.problems if p.kind is ProblemKind.AMBIGUOUS_LOCATOR)
    assert problem.path.endswith("test_data[Account]")


@pytest.mark.parametrize(
    "test_data",
    [
        "invalid-email",
        "https://site.test/path",
        "12:30",
        "a, b, c",
    ],
)
def test_a_value_that_is_not_a_list_of_fields_stays_one_value(test_data: str) -> None:
    """Only `Label: value, Label: value` is split; a value is never dissected."""
    report = convert_suite(
        suite_with(
            qa_case(
                steps=[{"action": "Enter the Email", "test_data": test_data}],
                expected_result="The user is redirected to /dashboard.html",
            )
        ),
        flow_with("home", screen_refs=[REF]),
        walkthrough_segments(),
    )

    fills = [step for step in report.cases[0].steps if step.action == "fill"]
    assert [step.value for step in fills] == [test_data]


# --- 6. destinations, and the assertions that may be made about them ----------


def test_a_screen_key_that_is_not_in_its_url_yields_no_assertion() -> None:
    """An observed screen called `home` served at `/` is a label, not a fragment.

    `url_contains "home"` would assert something the application never shows,
    so the result is reported instead - the conservative half of reading
    screen keys as destinations.
    """
    report = convert_suite(
        suite_with(qa_case(expected_result="The application navigates back to the home screen.")),
        flow_with("home", screen_refs=[REF]),
        walkthrough_segments(),
    )

    assert report.outcomes[0].case is not None, "the step still resolved"
    assert report.outcomes[0].case.expected == ()
    assert ProblemKind.UNMAPPABLE_EXPECTED_RESULT in {p.kind for p in report.problems}


def test_a_destination_the_evidence_never_recorded_is_not_asserted() -> None:
    """No screen key, no URL, no path: nothing to assert."""
    report = convert_suite(
        suite_with(qa_case(expected_result="The user is taken to the settings area.")),
        flow_with("home", screen_refs=[REF]),
        walkthrough_segments(),
    )

    assert report.outcomes[0].case.expected == ()


def test_a_result_that_quotes_text_and_names_a_place_asserts_both() -> None:
    """Two grounded claims, two assertions - neither at the other's expense."""
    report = convert_suite(
        suite_with(
            qa_case(
                expected_result=(
                    "The user is redirected to /dashboard.html and the page shows 'Welcome back'"
                )
            )
        ),
        flow_with("home", screen_refs=[REF]),
        walkthrough_segments(),
    )

    assert [e.to_dict() for e in report.cases[0].expected] == [
        {"type": "text_contains", "value": "Welcome back"},
        {"type": "url_contains", "value": "/dashboard.html"},
    ]


def player_segments() -> list[SourceSegment]:
    """A screen whose recorded controls include a media region."""
    return [
        segment(
            REF,
            "Screen with a player.",
            source_type="html",
            metadata={
                "input_format": "walkthrough",
                "observation_kind": "screen",
                "url": "http://site.test/",
                "screen_key": "home",
                "controls": [
                    {"role": "region", "name": "Video Player"},
                    {"role": "button", "name": "Close"},
                ],
            },
        )
    ]


def test_a_state_claim_about_a_named_element_becomes_a_visibility_assertion() -> None:
    """What the evidence supports: the element is named and the claim is state."""
    report = convert_suite(
        suite_with(
            qa_case(
                steps=[{"action": "Click the Close button"}],
                expected_result="The 'Video Player' is visible.",
            )
        ),
        flow_with("home", screen_refs=[REF]),
        player_segments(),
    )

    assert [e.to_dict() for e in report.cases[0].expected] == [
        {
            "type": "element_visible",
            "value": "Video Player",
            "selector": 'role=region[name="Video Player"]',
        }
    ]


def test_a_behaviour_claim_about_a_named_element_is_not_a_visibility_assertion() -> None:
    """Visibility is not proof of behaviour, and is not quietly substituted.

    "The player plays the clip" names a control the evidence knows, so a
    converter looking for something to emit could assert that the player is on
    screen - and a passing test would then mean nothing about playback. The
    claim is reported instead, which is rule 27's third clause seen from the
    conversion side.
    """
    report = convert_suite(
        suite_with(
            qa_case(
                steps=[{"action": "Click the Close button"}],
                expected_result="The 'Video Player' plays the clip and then closes.",
            )
        ),
        flow_with("home", screen_refs=[REF]),
        player_segments(),
    )

    outcome = report.outcomes[0]
    assert outcome.case is not None, "the step still resolved"
    assert [e.type for e in outcome.case.expected] == ["text_contains"], (
        "the quoted literal is asserted as text, which is what it is"
    )
    assert "element_visible" not in json.dumps(report.artifact(ExportTier.WITH_EXPLORATORY))


@pytest.mark.parametrize(
    "action",
    [
        "Read the product description",
        "Observe the price label",
        "Inspect the order summary",
        "Review the delivery estimate",
        "Examine the receipt",
    ],
)
def test_a_reading_step_is_an_inspection_not_a_click(action: str) -> None:
    """Diagnosed for what it is: an assertion whose text was never quoted."""
    report = convert_suite(
        suite_with(qa_case(steps=[{"action": action}])),
        flow_with("home", screen_refs=[REF]),
        walkthrough_segments(),
    )

    assert report.artifact() == []
    problem = next(p for p in report.problems if p.path == "steps[0]")
    assert problem.kind is ProblemKind.UNVERIFIABLE_INSPECTION
    assert "click" in problem.detail, "the detail says what it refuses to do"


# --- 7. empty, partial and secret-bearing suites ------------------------------


def test_a_suite_of_only_developer_cases_converts_to_nothing_and_reports_nothing() -> None:
    """A unit test is not a browser test, and not a conversion failure either."""
    suite = TestSuite.model_validate(
        {
            "qa": [],
            "developer": [
                {
                    "test_id": "UT-001",
                    "title": "validates an email",
                    "component": "auth",
                    "function_under_test": "validate_email",
                    "framework": "pytest",
                    "assertions": ["rejects a malformed address"],
                    "source_refs": [ref()],
                }
            ],
        }
    )
    report = convert_suite(suite, flow_with("home", screen_refs=[REF]), walkthrough_segments())

    assert report.outcomes == ()
    assert report.artifact() == []
    assert report.counts() == {"converted": 0, "partial": 0, "unconvertible": 0}
    assert report.to_dict()["summary"]["exported"] == 0
    assert report.to_dict()["export"]["counts"] == {
        "execution_ready": 0,
        "with_exploratory": 0,
    }
    assert report.blockers() == {}
    assert report.unmet_criteria() == {}


def test_a_suite_nothing_can_convert_still_reports_every_case() -> None:
    """The empty array is a legitimate answer - it just has to be explained."""
    report = convert_suite(
        suite_with(
            qa_case(test_id="QA-001"),
            qa_case(test_id="QA-002", title="reads the terms"),
        ),
        flow_with("home", screen_refs=[REF]),
        [segment(REF, "The specification describes a sign-in screen.")],
    )

    assert report.artifact() == []
    assert [o.test_id for o in report.outcomes] == ["QA-001", "QA-002"]
    assert all(o.canonical["title"] for o in report.outcomes)
    assert report.blockers()["missing_url"] == ["QA-001", "QA-002"]


def test_a_value_that_reads_as_a_secret_reaches_neither_artifact_nor_report() -> None:
    """The report is a file someone downloads, so a flagged value is replaced.

    The canonical case keeps it - the review API serves the suite - but this
    export carries the problem instead, which says what is missing and why.
    """
    report = convert_suite(
        suite_with(
            qa_case(steps=[{"action": "Enter the Password", "test_data": "api_key=AKIA-REAL-1"}])
        ),
        flow_with("home", screen_refs=[REF]),
        walkthrough_segments(),
    )

    body = json.dumps(report.to_dict())
    assert "AKIA-REAL-1" not in body
    assert REDACTED in body
    assert ProblemKind.SENSITIVE_TEST_DATA in {p.kind for p in report.problems}
    assert report.artifact() == []


def test_a_secret_inside_a_multi_field_value_is_reported_per_field() -> None:
    """The field is named, and the step is not emitted without it."""
    report = convert_suite(
        suite_with(
            qa_case(
                screen_id="checkout",
                steps=[
                    {
                        "action": "Fill the checkout fields",
                        "test_data": "Country: USA, City: NY, Card: cvv 123",
                    }
                ],
            )
        ),
        form_flow(),
        form_segments(),
    )

    assert report.artifact() == []
    problem = next(p for p in report.problems if p.kind is ProblemKind.SENSITIVE_TEST_DATA)
    assert problem.path.endswith("test_data[Card]")
    assert "cvv 123" not in json.dumps(report.to_dict())
