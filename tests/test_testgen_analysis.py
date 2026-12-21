"""Duplicate, coverage and expansion analysis (specification §§12, 13, 16).

Three questions a suite has to be able to answer about itself, and the line
each of them must not cross:

* **§12 - is this the same test twice?** A pair with the same steps, inputs,
  place and outcomes is one test written twice and is refused at generation.
  A pair that merely shares its steps may be validly distinct, so it is
  reported and never removed: merging cases that differ in outcome,
  requirement or risk weakens failure diagnosis, which is the thing a test
  suite exists to provide.
* **§13 - what is covered?** Only against inventories something actually
  enumerates. The approved flow lists screens, elements, validations, actions,
  transitions and rules; the catalogue lists segments. A requirements
  register, a role matrix, an integration inventory and a defect list are in
  none of the inputs, so those dimensions report no denominator and say what
  would ground them - a percentage over an invented denominator is worse than
  no number.
* **§16 - what should expand?** The uncovered conditions of a grounded
  dimension, never a case count, and the plan stops there: generating them is
  a separate paid request, and an analysis pass does not start one.

Everything here is a pure function of artifacts built in the test. No
provider, no database, no browser.
"""

import json
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy.orm import Session

from app.models.artifact import TestCaseVersion as SuiteVersionRow
from app.schemas.flow import Flow
from app.schemas.source import SourceSegment
from app.schemas.testing import TestSuite
from app.testgen.analysis import (
    Similarity,
    StopReason,
    coverage_report,
    duplicate_report,
    expansion_plan,
)
from app.testgen.phase2 import convert_suite
from app.testgen.quality import check_quality, review_warnings
from tests.fakes import FakeProvider
from tests.testgen_fixtures import Seeded, seed_approved, valid_suite_payload

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "phase2_reported_suite"
SEG = "seg_a1b2c3_0001"


def ref(segment_id: str = SEG, confidence: str = "explicit") -> dict[str, Any]:
    return {"segment_id": segment_id, "confidence": confidence}


def case(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "test_id": "QA-001",
        "title": "signs in",
        "category": "positive",
        "screen_id": "login",
        "steps": [{"action": "Enter the email", "test_data": "user@example.test"}],
        "expected_result": "The dashboard is shown",
        "assertions": [
            {"assertion": "the stated outcome holds", "verification_method": "screen text"}
        ],
        "behavior_support": "derived",
        "objective": "verifies the behaviour the approved flow states for this screen",
        "application_area": "some area",
        "test_level": "UI",
        "priority": "high",
        "risk": {
            "impact": "the flow depends on it",
            "likelihood": "medium",
            "rationale": "the source states the behaviour",
        },
        "source_refs": [ref()],
    }
    base.update(overrides)
    return base


def suite_of(*cases: dict[str, Any]) -> TestSuite:
    return TestSuite.model_validate({"qa": list(cases), "developer": []})


def flow_of(**overrides: Any) -> Flow:
    payload: dict[str, Any] = {
        "schema_version": 1,
        "name": "Demo",
        "source_refs": [ref()],
        "screens": [
            {
                "screen_id": "login",
                "name": "Login",
                "source_refs": [ref()],
                "elements": [
                    {
                        "element_id": "email",
                        "label": "Email",
                        "element_type": "text_input",
                        "source_refs": [ref()],
                        "validations": [
                            {
                                "description": "must be a valid address",
                                "kind": "format",
                                "source_refs": [ref("seg_a1b2c3_0002")],
                            }
                        ],
                    }
                ],
                "actions": [
                    {
                        "action_id": "submit",
                        "description": "Submit the form",
                        "element_id": "email",
                        "source_refs": [ref()],
                    }
                ],
                "rules": [
                    {
                        "rule_id": "lockout",
                        "description": "five failures lock the account",
                        "source_refs": [ref("seg_a1b2c3_0003")],
                    }
                ],
            },
            {"screen_id": "dashboard", "name": "Dashboard", "source_refs": [ref()]},
        ],
        "navigation": [
            {
                "from_screen_id": "login",
                "to_screen_id": "dashboard",
                "source_refs": [ref("seg_a1b2c3_0004")],
            }
        ],
        "rules": [],
    }
    payload.update(overrides)
    return Flow.model_validate(payload)


def segments_of(*ids: str) -> list[SourceSegment]:
    return [
        SourceSegment.model_validate(
            {
                "segment_id": segment_id,
                "text": f"evidence {segment_id}",
                "source_type": "text",
                "ordinal": index,
                "metadata": {},
            }
        )
        for index, segment_id in enumerate(ids)
    ]


# --- §12: duplicates ----------------------------------------------------------


def test_the_same_test_twice_is_a_duplicate() -> None:
    """Same place, same steps, same inputs, same outcomes, nothing to tell apart."""
    report = duplicate_report(suite_of(case(), case(test_id="QA-002")))

    assert report.compared == 1
    candidate = report.candidates[0]
    assert candidate.similarity is Similarity.DUPLICATE
    assert (candidate.left, candidate.right) == ("QA-001", "QA-002")
    assert candidate.differing == ()


@pytest.mark.parametrize(
    ("field", "value", "dimension"),
    [
        ("requirement_reference", "REQ-9", "requirement_reference"),
        ("objective", "Verify the lockout counter resets", "objective"),
        ("preconditions", ["the account is locked"], "preconditions"),
        ("test_type", ["positive", "edge"], "test_type"),
        (
            "risk",
            {"impact": "high", "likelihood": "low", "rationale": "segment 3"},
            "risk",
        ),
    ],
)
def test_same_steps_but_a_different_claim_is_uncertain_not_duplicate(
    field: str, value: Any, dimension: str
) -> None:
    """§12: cases may be validly distinct while sharing their steps.

    Each of these differs in exactly one dimension the specification names,
    and each is reported for a reviewer rather than resolved - removing one
    would delete a test of something the other does not test.
    """
    other = case(test_id="QA-002", **{field: value})
    if field == "expected_result":
        other.pop("expected_results", None)

    report = duplicate_report(suite_of(case(), other))

    candidate = report.candidates[0]
    assert candidate.similarity is Similarity.UNCERTAIN
    assert dimension in candidate.differing
    assert "a reviewer decides" in candidate.detail


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("screen_id", "dashboard"),
        ("steps", [{"action": "Click Sign in"}]),
        ("steps", [{"action": "Enter the email", "test_data": "other@example.test"}]),
    ],
)
def test_cases_that_execute_differently_are_not_candidates_at_all(field: str, value: Any) -> None:
    """A report that lists every pair is a report nobody reads."""
    report = duplicate_report(suite_of(case(), case(test_id="QA-002", **{field: value})))

    assert report.candidates == ()
    assert report.compared == 1


def test_a_different_outcome_makes_two_tests_not_a_near_duplicate() -> None:
    """§12's own example of valid distinctness, and the rule that keeps the
    finding usable.

    Terse step wording is normal - "Enter email", "Submit" - so several cases
    on one screen share their steps and check different things. Those are
    different tests, and reporting each pair would bury the finding that
    matters.
    """
    other = case(test_id="QA-002", expected_result="An error is shown")
    other.pop("expected_results", None)

    report = duplicate_report(suite_of(case(), other))

    assert report.candidates == ()


def test_the_accounting_is_explicit_about_removal() -> None:
    """§12 asks how many were removed. Nothing here removes a case, and it says so."""
    payload = duplicate_report(suite_of(case(), case(test_id="QA-002"))).to_dict()

    assert payload["pairs_compared"] == 1
    assert payload["duplicate_candidates"] == 1
    assert (payload["removed"], payload["merged"]) == (0, 0)
    assert "never removed" in payload["policy"]


def test_duplicate_analysis_is_deterministic_and_pairwise() -> None:
    """Order-independent verdicts, and one comparison per pair."""
    cases = [case(), case(test_id="QA-002"), case(test_id="QA-003", screen_id="dashboard")]
    forwards = duplicate_report(suite_of(*cases)).to_dict()
    backwards = duplicate_report(suite_of(*reversed(cases))).to_dict()

    assert forwards["pairs_compared"] == backwards["pairs_compared"] == 3
    assert forwards["duplicate_candidates"] == backwards["duplicate_candidates"] == 1


def test_identifiers_and_traceability_survive_the_analysis() -> None:
    """The analysis reads: it renames nothing and drops no citation."""
    suite = suite_of(case(), case(test_id="QA-002"))
    before = suite.model_dump(mode="json")

    duplicate_report(suite)

    assert suite.model_dump(mode="json") == before


def test_a_duplicate_blocks_and_a_near_duplicate_warns() -> None:
    """The gate's two severities, which is how §12 is enforced in practice.

    A duplicate is provable from the artifact, so it blocks - and a quality
    failure is repairable, so the generator gets one chance to fix it. A near
    duplicate is the same test under a different description, which may be
    deliberate, so it warns and the suite keeps both.
    """
    exact = suite_of(case(), case(test_id="QA-002"))
    near = suite_of(
        case(),
        # Same steps, data, place and outcome; only the requirement it traces
        # to differs. That may be two requirements verified by one procedure,
        # or it may be one case written twice - a reviewer decides.
        case(test_id="QA-002", requirement_reference="REQ-9"),
    )

    blocking = check_quality(exact)
    assert [problem.kind for problem in blocking] == ["duplicate_case"]
    assert blocking[0].test_id == "QA-002"

    assert check_quality(near) == [], "a differing description is not a defect"
    warnings = [problem.kind for problem in review_warnings(near)]
    assert warnings == ["near_duplicate_case"]


# --- §13: coverage ------------------------------------------------------------


def test_coverage_is_measured_against_what_the_flow_enumerates() -> None:
    """Screens, elements, validations, actions, transitions and rules."""
    suite = suite_of(case(source_refs=[ref(), ref("seg_a1b2c3_0003")]))
    report = coverage_report(
        suite, flow_of(), segments_of(SEG, "seg_a1b2c3_0002", "seg_a1b2c3_0003")
    )

    screens = report.by_name("flow_screens")
    assert screens.identified == ("login", "dashboard")
    assert screens.covered["login"] == ("QA-001",)
    assert screens.uncovered == ("dashboard",)
    assert screens.percentage == 50.0

    rules = report.by_name("business_rules")
    assert rules.covered["lockout"] == ("QA-001",), "covered by citation"

    validations = report.by_name("input_validations")
    assert validations.identified == ("login/email#format",)
    assert validations.uncovered == ("login/email#format",), "its segment is uncited"


def test_a_transition_is_covered_by_citation_or_by_its_destination() -> None:
    report = coverage_report(
        suite_of(case(expected_result="The user lands on the dashboard")),
        flow_of(),
        segments_of(SEG),
    )

    assert report.by_name("state_transitions").covered["login->dashboard"] == ("QA-001",)


@pytest.mark.parametrize(
    "dimension",
    [
        "requirement_register",
        "user_roles",
        "permissions",
        "integration_points",
        "security_risks",
        "non_functional_requirements",
        "known_defects",
    ],
)
def test_a_dimension_with_no_inventory_reports_no_percentage(dimension: str) -> None:
    """§13: never a coverage number over a denominator nobody established.

    Each of these says what a source would have to carry, which is the useful
    answer - "we cannot measure this, and here is why".
    """
    report = coverage_report(suite_of(case()), flow_of(), segments_of(SEG))
    found = report.by_name(dimension)

    assert found.denominator_known is False
    assert found.percentage is None
    assert found.blocked, dimension
    assert found.note


def test_an_empty_inventory_is_not_a_failure() -> None:
    """A flow that records no rules has no rules to cover.

    Zero of zero is not zero per cent, and it is not a gap either: the source
    stated none.
    """
    bare = flow_of(
        screens=[{"screen_id": "login", "name": "Login", "source_refs": [ref()]}],
        navigation=[],
    )
    report = coverage_report(suite_of(case()), bare, segments_of(SEG))

    rules = report.by_name("business_rules")
    assert rules.identified == ()
    assert rules.percentage is None, "no denominator, no number"
    assert rules.uncovered == ()


def test_the_three_coverage_kinds_are_kept_apart() -> None:
    """Requirement, design and execution coverage are different questions."""
    payload = coverage_report(suite_of(case()), flow_of(), segments_of(SEG)).to_dict()

    summary = payload["summary"]
    assert "flow_screens" in summary["requirement_coverage"]
    assert "testing_categories" in summary["design_coverage"]
    assert summary["execution_coverage"]["executed"] == 0
    assert "code coverage" in summary["execution_coverage"]["note"]
    assert summary["blocked_dimensions"], "and the unmeasurable ones are named"


def test_coverage_names_the_tests_that_cover_each_condition() -> None:
    """Traceability both ways: a condition lists its test IDs."""
    suite = suite_of(case(), case(test_id="QA-002", screen_id="dashboard"))
    report = coverage_report(suite, flow_of(), segments_of(SEG))

    screens = report.by_name("flow_screens")
    assert screens.covered == {"login": ("QA-001",), "dashboard": ("QA-002",)}
    assert screens.percentage == 100.0


def test_no_dimension_claims_complete_coverage_of_the_application() -> None:
    """§13: never report 100% because many cases were generated.

    A fully covered *dimension* is a real statement about an inventory; it is
    not a statement about the application, and the report draws no such
    conclusion anywhere.
    """
    payload = coverage_report(suite_of(case()), flow_of(), segments_of(SEG)).to_dict()

    blob = json.dumps(payload).lower()
    for forbidden in ("fully tested", "complete coverage", "100% coverage"):
        assert forbidden not in blob


# --- §16: expansion -----------------------------------------------------------


def test_expansion_targets_are_uncovered_conditions_of_grounded_dimensions() -> None:
    suite = suite_of(case())
    coverage = coverage_report(suite, flow_of(), segments_of(SEG, "seg_a1b2c3_0002"))

    plan = expansion_plan(coverage, duplicate_report(suite))

    conditions = {target.condition for target in plan.targets}
    assert "dashboard" in conditions, "an uncovered screen is a target"
    assert "login/email#format" in conditions, "so is an uncovered validation"
    assert plan.stop_reason is StopReason.GAPS_DOCUMENTED
    for target in plan.targets:
        assert target.dimension and target.reason


def test_an_ungrounded_dimension_produces_no_targets() -> None:
    """Guessing what a missing register contains is the invention §13 forbids."""
    suite = suite_of(case())
    coverage = coverage_report(suite, flow_of(), segments_of(SEG))

    plan = expansion_plan(coverage, duplicate_report(suite))

    assert all(
        target.dimension not in {"user_roles", "security_risks", "known_defects"}
        for target in plan.targets
    )


def test_expansion_stops_when_every_grounded_dimension_is_covered() -> None:
    """And the stop reason is never "enough cases"."""
    bare = Flow.model_validate(
        {
            "schema_version": 1,
            "name": "One screen",
            "source_refs": [ref()],
            "screens": [{"screen_id": "login", "name": "Login", "source_refs": [ref()]}],
        }
    )
    suite = suite_of(case())

    plan = expansion_plan(coverage_report(suite, bare, segments_of(SEG)), duplicate_report(suite))

    assert plan.targets == ()
    assert plan.stop_reason is StopReason.BLOCKED_BY_EVIDENCE
    assert "fixed number of cases" in plan.to_dict()["completion_criteria"]


def test_the_plan_states_that_acting_on_it_costs_a_generation() -> None:
    """§16, bounded: the analysis plans, and never calls a provider."""
    suite = suite_of(case())
    payload = expansion_plan(
        coverage_report(suite, flow_of(), segments_of(SEG)), duplicate_report(suite)
    ).to_dict()

    assert "separate generation request" in payload["cost"]
    assert "no expansion happens" in payload["cost"]


def test_outstanding_duplicates_are_reported_with_the_plan() -> None:
    """Adding cases to a suite that may already repeat itself is the wrong step."""
    suite = suite_of(case(), case(test_id="QA-002"))
    plan = expansion_plan(
        coverage_report(suite, flow_of(), segments_of(SEG)), duplicate_report(suite)
    )

    assert plan.duplicate_candidates == 1


def test_the_analysis_calls_no_provider_and_touches_no_database() -> None:
    """Structural: it is a pure function of its arguments.

    Checked against the *imports* rather than the prose - the module's own
    docstring says it costs no provider call, and a substring search cannot
    tell a statement from a dependency.
    """
    import app.testgen.analysis as module

    source = Path(module.__file__).read_text(encoding="utf-8")
    imports = [
        line
        for line in source.splitlines()
        if line.startswith(("import ", "from ")) or " import " in line
    ]
    assert imports, "the module does import something"
    for line in imports:
        for forbidden in ("sqlalchemy", "app.db", "app.llm", "app.models", "requests", "httpx"):
            assert forbidden not in line, line
    for call in ("generate_structured(", "Session(", "session.", "urlopen("):
        assert call not in source, call


# --- the stored suite, as regression evidence ---------------------------------


def test_the_stored_suite_has_no_duplicates_and_real_coverage() -> None:
    """The approved artifact, measured rather than asserted."""
    suite = TestSuite.model_validate(
        json.loads((FIXTURES / "suite.json").read_text(encoding="utf-8"))
    )
    flow = Flow.model_validate(json.loads((FIXTURES / "flow.json").read_text(encoding="utf-8")))
    segments = [
        SourceSegment.model_validate(row)
        for row in json.loads((FIXTURES / "segments.json").read_text(encoding="utf-8"))
    ]

    duplicates = duplicate_report(suite)
    assert duplicates.compared == 105, "15 cases, every pair compared once"
    assert duplicates.candidates == ()

    coverage = coverage_report(suite, flow, segments)
    assert coverage.by_name("flow_screens").percentage == 100.0
    assert coverage.by_name("flow_actions").percentage == 100.0
    assert coverage.by_name("state_transitions").percentage == 100.0
    assert coverage.by_name("business_rules").percentage == 100.0
    assert coverage.by_name("source_segments").percentage == 63.0
    assert coverage.by_name("input_validations").identified == (), "the flow records none"

    # Element coverage separates what the suite *tests* from what it is merely
    # traceable to. 7 of 31 controls are exercised by a step or an assertion;
    # 22 more are named only inside evidence these cases cite - chiefly one
    # screen observation listing all seventeen cart controls, which a single
    # citation would otherwise have credited in full. The denominator is
    # unchanged; the number is lower because it now means something narrower.
    elements = coverage.by_name("flow_elements")
    assert elements.percentage == 22.6
    assert len([k for k in elements.identified if elements.covered[k]]) == 7
    assert len([k for k in elements.identified if elements.evidence_linked.get(k)]) == 22
    assert not set(elements.uncovered) & {k for k, v in elements.covered.items() if v}, (
        "the two answers never overlap"
    )

    plan = expansion_plan(coverage, duplicates)
    assert plan.stop_reason is StopReason.GAPS_DOCUMENTED
    assert len(plan.targets) == 34, "the untested controls are now named as gaps"


# --- element coverage: grounded in evidence, not in wording -------------------
#
# The substring rule this replaced credited an element whenever its label
# appeared anywhere in a step's prose. These pin the two routes that remain and
# the false positives they exclude.


def labelled_flow(*labels: tuple[str, str, str]) -> Flow:
    """A flow whose screens carry the given `(screen, element_id, label)`s."""
    screens: dict[str, list[dict[str, Any]]] = {}
    for screen_id, element_id, label in labels:
        screens.setdefault(screen_id, []).append(
            {
                "element_id": element_id,
                "label": label,
                "element_type": "text_input",
                "source_refs": [ref("seg_zzzzzz_0009")],
            }
        )
    return Flow.model_validate(
        {
            "schema_version": 1,
            "name": "Labelled",
            "source_refs": [ref()],
            "screens": [
                {
                    "screen_id": screen_id,
                    "name": screen_id.title(),
                    "source_refs": [ref()],
                    "elements": elements,
                }
                for screen_id, elements in screens.items()
            ],
        }
    )


def elements_of(suite: TestSuite, flow: Flow, segments: list[SourceSegment]) -> Any:
    return coverage_report(suite, flow, segments).by_name("flow_elements")


def test_a_label_in_unrelated_prose_is_not_coverage() -> None:
    """The false positive the old rule produced.

    "Enter the email address" does not test a control labelled `Address`, and
    a case that says so has not addressed it. Prose is not evidence.
    """
    flow = labelled_flow(("login", "address", "Address"))
    suite = suite_of(
        case(
            screen_id="login",
            steps=[{"action": "Enter the email address", "test_data": "a@b.test"}],
            source_refs=[ref("seg_zzzzzz_0001")],
        )
    )

    elements = elements_of(suite, flow, segments_of("seg_zzzzzz_0001"))

    assert elements.covered["login/address"] == ()
    assert elements.uncovered == ("login/address",)


@pytest.mark.parametrize(
    "action",
    [
        "Click the Cart link",
        "Verify the cart total",
        "Open the shopping cart page and check the Cart heading",
    ],
)
def test_no_wording_however_exact_credits_an_element(action: str) -> None:
    """Including a label quoted word for word: a step has to *declare* it."""
    flow = labelled_flow(("home", "cart", "Cart"))
    suite = suite_of(
        case(screen_id="home", steps=[{"action": action}], source_refs=[ref("seg_zzzzzz_0001")])
    )

    assert elements_of(suite, flow, segments_of("seg_zzzzzz_0001")).covered["home/cart"] == ()


def test_a_declared_target_covers_the_one_control_it_names() -> None:
    """Route 1, and the reason the canonical `target` field exists."""
    flow = labelled_flow(("login", "email", "Email"), ("login", "password", "Password"))
    suite = suite_of(
        case(
            screen_id="login",
            steps=[
                {"action": "Type the address", "target": "Email", "test_data": "a@b.test"},
            ],
            source_refs=[ref("seg_zzzzzz_0001")],
        )
    )

    elements = elements_of(suite, flow, segments_of("seg_zzzzzz_0001"))

    assert elements.covered["login/email"] == ("QA-001",)
    assert elements.covered["login/password"] == ()


def test_a_target_is_matched_on_the_cases_own_screen() -> None:
    """Two screens, one label: the case says which screen it runs on.

    This is the distinction a flat label index loses, and losing it credits a
    control the case never touched.
    """
    flow = labelled_flow(("home", "cart_link", "Cart"), ("checkout", "cart_link", "Cart"))
    suite = suite_of(
        case(
            screen_id="checkout",
            steps=[{"action": "Open it", "target": "Cart"}],
            source_refs=[ref("seg_zzzzzz_0001")],
        )
    )

    elements = elements_of(suite, flow, segments_of("seg_zzzzzz_0001"))

    assert elements.covered["checkout/cart_link"] == ("QA-001",)
    assert elements.covered["home/cart_link"] == (), "a different control"


def test_a_target_naming_two_controls_on_one_screen_resolves_to_neither() -> None:
    """Ambiguity is reported, never guessed - and the reason is given."""
    flow = labelled_flow(("cart", "close_top", "Close"), ("cart", "close_modal", "Close"))
    suite = suite_of(
        case(
            screen_id="cart",
            steps=[{"action": "Dismiss it", "target": "Close"}],
            source_refs=[ref("seg_zzzzzz_0001")],
        )
    )

    elements = elements_of(suite, flow, segments_of("seg_zzzzzz_0001"))

    assert elements.covered["cart/close_top"] == ()
    assert elements.covered["cart/close_modal"] == ()
    for key in ("cart/close_top", "cart/close_modal"):
        assert "names 2 controls" in elements.unresolved[key]
    assert elements.percentage == 0.0, "unresolved is not covered"


def test_a_target_naming_no_element_is_reported_as_a_discovery_need() -> None:
    """A logical target the flow does not declare: named, not credited."""
    flow = labelled_flow(("cart", "year", "Year:"))
    suite = suite_of(
        case(
            screen_id="cart",
            steps=[{"action": "Fill it", "target": "the Name field in the order dialog"}],
            source_refs=[ref("seg_zzzzzz_0001")],
        )
    )

    elements = elements_of(suite, flow, segments_of("seg_zzzzzz_0001"))

    assert elements.covered["cart/year"] == ()
    assert any("still needing one" in entry for entry in elements.blocked)


def test_a_citation_whose_text_names_the_control_is_coverage() -> None:
    """Route 2: the specification's citations-plus-content route.

    The case cites the segment the element cites, and that segment's text names
    the control - so the case is traceable to evidence about *this* control,
    which is what the citation contract means.
    """
    flow = labelled_flow(("login", "email", "Email"))
    segments = [
        SourceSegment.model_validate(
            {
                "segment_id": "seg_zzzzzz_0009",
                "text": 'On screen "login" the user fills in the "Email" textbox.',
                "source_type": "html",
                "ordinal": 0,
                "metadata": {},
            }
        )
    ]
    suite = suite_of(
        case(screen_id="login", steps=[{"action": "Do it"}], source_refs=[ref("seg_zzzzzz_0009")])
    )

    assert elements_of(suite, flow, segments).covered["login/email"] == ("QA-001",)


def test_a_citation_whose_text_does_not_name_the_control_is_not_coverage() -> None:
    """The content check is what makes route 2 evidence and not coincidence.

    Several controls commonly cite one screen observation; a citation alone
    cannot say which of them a case addressed.
    """
    flow = labelled_flow(("login", "email", "Email"))
    segments = [
        SourceSegment.model_validate(
            {
                "segment_id": "seg_zzzzzz_0009",
                "text": "The user opened the login screen and waited.",
                "source_type": "html",
                "ordinal": 0,
                "metadata": {},
            }
        )
    ]
    suite = suite_of(
        case(screen_id="login", steps=[{"action": "Do it"}], source_refs=[ref("seg_zzzzzz_0009")])
    )

    assert elements_of(suite, flow, segments).covered["login/email"] == ()


def test_a_shared_label_cannot_be_covered_by_citation_alone() -> None:
    """Two `Close` controls citing one observation: a target is the only way in."""
    flow = labelled_flow(("cart", "close_a", "Close"), ("cart", "close_b", "Close"))
    segments = [
        SourceSegment.model_validate(
            {
                "segment_id": "seg_zzzzzz_0009",
                "text": 'Screen "cart" has buttons: Close, Close, Purchase.',
                "source_type": "html",
                "ordinal": 0,
                "metadata": {},
            }
        )
    ]
    suite = suite_of(
        case(screen_id="cart", steps=[{"action": "Dismiss"}], source_refs=[ref("seg_zzzzzz_0009")])
    )

    elements = elements_of(suite, flow, segments)

    assert elements.covered["cart/close_a"] == ()
    assert "identifies neither" in elements.unresolved["cart/close_a"]


def test_an_unambiguous_target_clears_an_earlier_ambiguity_note() -> None:
    """A reader needs the ambiguity only while it is the whole story."""
    flow = labelled_flow(("cart", "close_a", "Close"), ("cart", "close_b", "Close one"))
    suite = suite_of(
        case(
            screen_id="cart",
            steps=[{"action": "Dismiss", "target": "Close one"}],
            source_refs=[ref("seg_zzzzzz_0001")],
        )
    )

    elements = elements_of(suite, flow, segments_of("seg_zzzzzz_0001"))

    assert elements.covered["cart/close_b"] == ("QA-001",)
    assert "cart/close_b" not in elements.unresolved


def test_the_other_dimensions_are_untouched_by_the_stricter_rule() -> None:
    """Screens, actions, transitions, rules and segments keep their answers."""
    suite = suite_of(case(source_refs=[ref(), ref("seg_a1b2c3_0003")]))
    report = coverage_report(suite, flow_of(), segments_of(SEG, "seg_a1b2c3_0003"))

    assert report.by_name("flow_screens").percentage == 50.0
    assert report.by_name("flow_actions").covered["login/submit"] == ("QA-001",)
    assert report.by_name("business_rules").covered["lockout"] == ("QA-001",)
    assert report.by_name("state_transitions").identified == ("login->dashboard",)
    assert report.by_name("source_segments").percentage == 100.0


def test_the_denominator_is_every_declared_element_whatever_is_covered() -> None:
    """§13: never shrink the denominator to improve the number."""
    flow = labelled_flow(
        ("login", "email", "Email"), ("login", "password", "Password"), ("home", "cart", "Cart")
    )
    suite = suite_of(
        case(
            screen_id="login",
            steps=[{"action": "Type", "target": "Email"}],
            source_refs=[ref("seg_zzzzzz_0001")],
        )
    )

    elements = elements_of(suite, flow, segments_of("seg_zzzzzz_0001"))

    assert len(elements.identified) == 3
    assert elements.percentage == round(100 / 3, 1)


def test_coverage_credit_is_not_a_claim_that_a_target_is_locatable() -> None:
    """Addressing a control and being able to find it are different questions.

    A declared target credits coverage because the case says what it acts on;
    whether a runner can locate it is `app.testgen.phase2.readiness`'s answer,
    and this one does not anticipate it.
    """
    flow = labelled_flow(("login", "name", "Name"))
    suite = suite_of(
        case(
            screen_id="login",
            steps=[{"action": "Fill it", "target": "Name"}],
            source_refs=[ref("seg_zzzzzz_0001")],
        )
    )

    elements = elements_of(suite, flow, segments_of("seg_zzzzzz_0001"))

    assert elements.covered["login/name"] == ("QA-001",)
    assert "not the same as being able to locate it" in elements.note


# --- §12 through the real generation and approval paths -----------------------
#
# The unit tests above pin the classification. These pin what the *pipeline*
# does with it, which is the part §12 actually constrains: an exact duplicate
# is handled during generation, a near-duplicate is not removed, and nothing
# mutates a suite that has already been approved.


@pytest.fixture
def seeded(db_session: Session) -> Seeded:
    return seed_approved(db_session)


def generation_service(provider: FakeProvider) -> Any:
    from app.config import Settings
    from app.testgen.service import TestGenerationService

    return TestGenerationService(
        provider=provider, settings=Settings(_env_file=None, testgen_max_gap_fill_passes=0)
    )


def twinned(seeded: Seeded) -> dict[str, Any]:
    """A valid suite in which one case is written twice under two IDs."""
    payload = valid_suite_payload(seeded)
    twin = dict(payload["qa"][0])
    twin["test_id"] = "QA-TWIN-001"
    payload["qa"].append(twin)
    return payload


def varied(seeded: Seeded) -> dict[str, Any]:
    """A valid suite in which one case repeats another's steps, not its claim."""
    payload = valid_suite_payload(seeded)
    near = dict(payload["qa"][0])
    near["test_id"] = "QA-NEAR-001"
    near["requirement_reference"] = "REQ-77"
    payload["qa"].append(near)
    return payload


def test_an_exact_duplicate_is_refused_during_generation(
    db_session: Session, seeded: Seeded
) -> None:
    """§12 at the only point where removal would be safe: before it is stored.

    A quality failure is repairable, so the model is asked once to correct it;
    a second identical answer ends the run. No suite with a duplicate is ever
    persisted, which is why the report's `removed` count is honestly zero.
    """
    from app.core.errors import TestSuiteQualityError

    payload = twinned(seeded)
    provider = FakeProvider(payload, payload)

    with pytest.raises(TestSuiteQualityError) as exc:
        generation_service(provider).generate(db_session, project_id=seeded.project_id)

    details = exc.value.to_dict()["details"]
    assert details["problem_kinds"] == {"duplicate_case": 1}
    assert details["affected_test_ids"] == ["QA-TWIN-001"]
    assert provider.call_count == 2, "one correction was asked for"


def test_a_corrected_second_attempt_is_accepted(db_session: Session, seeded: Seeded) -> None:
    """The repair round doing its job: the duplicate is dropped and the suite lands."""
    provider = FakeProvider(twinned(seeded), valid_suite_payload(seeded))

    response = generation_service(provider).generate(db_session, project_id=seeded.project_id)

    assert response.status.value == "succeeded"
    stored = TestSuite.model_validate(
        db_session.get(SuiteVersionRow, response.test_suite_version.id).artifact
    )
    assert "QA-TWIN-001" not in {case.test_id for case in stored.qa}


def test_a_near_duplicate_is_generated_stored_and_kept_whole(
    db_session: Session, seeded: Seeded
) -> None:
    """§12: cases that may be validly distinct are never removed automatically.

    Both cases are stored, both keep their IDs, and the finding travels as a
    warning in the response - which is what lets a reviewer decide without the
    pipeline having decided for them.
    """
    provider = FakeProvider(varied(seeded))

    response = generation_service(provider).generate(db_session, project_id=seeded.project_id)

    assert response.status.value == "succeeded"
    stored = TestSuite.model_validate(
        db_session.get(SuiteVersionRow, response.test_suite_version.id).artifact
    )
    ids = [case.test_id for case in stored.qa]
    assert "QA-NEAR-001" in ids, "kept, not removed"
    assert len(ids) == len(set(ids)) == len(varied(seeded)["qa"])
    assert "near_duplicate_case" in {warning.kind for warning in response.quality_warnings}


def test_the_counts_describe_detection_not_removal() -> None:
    """The accounting §12 asks for, against a suite holding both kinds."""
    suite = suite_of(
        case(),
        case(test_id="QA-002"),  # an exact twin of QA-001
        case(test_id="QA-003", requirement_reference="REQ-9"),  # a near twin
        case(test_id="QA-004", screen_id="dashboard"),  # unrelated
    )

    payload = duplicate_report(suite).to_dict()

    assert payload["pairs_compared"] == 6, "four cases, every pair once"
    # QA-001 and QA-002 are the same case; QA-003 shares their steps and
    # outcome but traces to another requirement, so it pairs with each of them
    # as *uncertain*. QA-004 runs elsewhere and pairs with nothing.
    assert payload["duplicate_candidates"] == 1
    assert payload["uncertain_candidates"] == 2
    assert len(payload["candidates"]) == 3
    assert payload["removed"] == 0 and payload["merged"] == 0
    assert "never removed" in payload["policy"]
    # Every candidate names both cases, so a reader can act on it.
    for candidate in payload["candidates"]:
        assert candidate["left"] and candidate["right"]
        assert candidate["detail"]


def test_analysing_an_approved_suite_mutates_nothing(db_session: Session, seeded: Seeded) -> None:
    """§12: never mutate an approved suite automatically.

    The analysis and the report are reads. Running both over a stored,
    approved suite leaves the artifact byte-identical - which is also why a
    duplicate found in a historical suite is reported rather than repaired.
    """
    from app.testgen.approval_service import TestSuiteApprovalService
    from app.testgen.schemas import TestSuiteApprovalRequest
    from app.testgen.suite_report import build_suite_report

    generated = generation_service(FakeProvider(varied(seeded))).generate(
        db_session, project_id=seeded.project_id
    )
    TestSuiteApprovalService().submit_approval(
        db_session,
        project_id=seeded.project_id,
        request=TestSuiteApprovalRequest(
            version_no=generated.test_suite_version.version_no,
            action="approved",
            actor="reviewer@example.test",
        ),
    )
    row = db_session.get(SuiteVersionRow, generated.test_suite_version.id)
    before = json.dumps(row.artifact, sort_keys=True)

    suite = TestSuite.model_validate(row.artifact)
    duplicate_report(suite)
    coverage_report(suite, seeded.flow, [])
    build_suite_report(
        suite,
        seeded.flow,
        [],
        convert_suite(suite, seeded.flow, []),
        project_name="x",
        suite_version_no=1,
        flow_version_no=1,
        approved=True,
    )

    db_session.refresh(row)
    assert json.dumps(row.artifact, sort_keys=True) == before


# --- evidence traceability is not test coverage -------------------------------
#
# Citing evidence proves where a case came from. Exercising a control proves
# the control was tested. A screen observation that lists seventeen controls is
# excellent provenance for all seventeen and evidence that none of them was
# tested, so the two answers are reported side by side and never merged. These
# pin that boundary from both directions.


def observed(segment_id: str, text: str) -> SourceSegment:
    """One segment with the text that decides how specific it is."""
    return SourceSegment.model_validate(
        {
            "segment_id": segment_id,
            "text": text,
            "source_type": "html",
            "ordinal": 0,
            "metadata": {},
        }
    )


def citing_flow(screen: str, *labels: tuple[str, str], segment_id: str) -> Flow:
    """A screen whose `(element_id, label)` controls all cite one segment."""
    return Flow.model_validate(
        {
            "schema_version": 1,
            "name": "Cited",
            "source_refs": [ref()],
            "screens": [
                {
                    "screen_id": screen,
                    "name": screen.title(),
                    "source_refs": [ref()],
                    "elements": [
                        {
                            "element_id": element_id,
                            "label": label,
                            "element_type": "button",
                            "source_refs": [ref(segment_id)],
                        }
                        for element_id, label in labels
                    ],
                }
            ],
        }
    )


SCREEN_OBSERVATION = (
    'Screen "cart" shows buttons: Purchase, Place Order, Log in, Sign up, '
    "Close, and a Toggle navigation control."
)


def test_citing_a_screen_observation_does_not_test_every_control_it_lists() -> None:
    """The conflation this separation exists to remove.

    One case cites one observation that names six controls. The case earns six
    links and no coverage: nothing in it says which control it acts on, and
    crediting all six would report a suite as testing what it never touched.
    """
    flow = citing_flow(
        "cart",
        ("purchase_btn", "Purchase"),
        ("place_order_btn", "Place Order"),
        ("login_btn", "Log in"),
        ("signup_btn", "Sign up"),
        ("close_btn", "Close"),
        ("toggle_nav", "Toggle navigation"),
        segment_id="seg_zzzzzz_0009",
    )
    suite = suite_of(
        case(
            screen_id="cart",
            steps=[{"action": "Review the cart"}],
            source_refs=[ref("seg_zzzzzz_0009")],
        )
    )

    elements = elements_of(suite, flow, [observed("seg_zzzzzz_0009", SCREEN_OBSERVATION)])

    assert len(elements.identified) == 6, "the denominator is untouched"
    assert elements.percentage == 0.0, "no control was shown to be exercised"
    assert all(elements.covered[key] == () for key in elements.identified)
    assert all(elements.evidence_linked[key] == ("QA-001",) for key in elements.identified), (
        "all six keep the provenance link that is actually true"
    )


def test_a_specific_target_with_a_meaningful_assertion_earns_credit() -> None:
    """The other direction: a case that says what it does gets the credit.

    Same screen, same observation, same citation - plus a step that declares
    its target and an assertion that verifies the result. That is a test of
    `Purchase`, and only of `Purchase`.
    """
    flow = citing_flow(
        "cart",
        ("purchase_btn", "Purchase"),
        ("close_btn", "Close"),
        segment_id="seg_zzzzzz_0009",
    )
    suite = suite_of(
        case(
            screen_id="cart",
            steps=[{"action": "Click it", "target": "Purchase"}],
            assertions=[
                {
                    "assertion": "The order confirmation is shown",
                    "verification_method": "ui_state",
                }
            ],
            source_refs=[ref("seg_zzzzzz_0009")],
        )
    )

    elements = elements_of(suite, flow, [observed("seg_zzzzzz_0009", SCREEN_OBSERVATION)])

    assert elements.covered["cart/purchase_btn"] == ("QA-001",)
    assert elements.covered["cart/close_btn"] == (), "cited, not tested"
    assert elements.evidence_linked["cart/purchase_btn"] == (), (
        "a link is only worth reporting while it is the whole story"
    )
    assert elements.evidence_linked["cart/close_btn"] == ("QA-001",)


def test_a_valid_citation_stays_linked_when_it_does_not_prove_coverage() -> None:
    """Provenance is preserved, not discarded for failing to be coverage.

    A reader auditing where `Close` came from needs the citation; a reader
    asking what the suite tests must not be shown it as a test. Both readers
    are served, in different fields.
    """
    flow = citing_flow(
        "cart", ("close_btn", "Close"), ("purchase_btn", "Purchase"), segment_id="seg_zzzzzz_0009"
    )
    suite = suite_of(
        case(
            screen_id="cart",
            steps=[{"action": "Look at the page"}],
            source_refs=[ref("seg_zzzzzz_0009")],
        )
    )

    elements = elements_of(suite, flow, [observed("seg_zzzzzz_0009", SCREEN_OBSERVATION)])
    payload = elements.to_dict()

    assert payload["evidence_linked"]["cart/close_btn"] == ["QA-001"]
    assert payload["evidence_linked_count"] == 2
    assert "cart/close_btn" in payload["uncovered"], "linked and still untested"
    assert payload["covered_count"] == 0
    assert "provenance and not coverage" in payload["note"]


def test_identical_labels_on_different_screens_stay_distinct_in_evidence() -> None:
    """One label, two screens, two controls - on the citation route too.

    The target route already scopes to the case's screen. Evidence must as
    well: a `Cart` link observed on the checkout screen says nothing about the
    `Cart` link on the home screen, and merging them by label would credit a
    control the case never visited.
    """
    flow = Flow.model_validate(
        {
            "schema_version": 1,
            "name": "Two screens",
            "source_refs": [ref()],
            "screens": [
                {
                    "screen_id": screen,
                    "name": screen.title(),
                    "source_refs": [ref()],
                    "elements": [
                        {
                            "element_id": "cart_link",
                            "label": "Cart",
                            "element_type": "link",
                            "source_refs": [ref(segment_id)],
                        }
                    ],
                }
                for screen, segment_id in (
                    ("home", "seg_zzzzzz_0001"),
                    ("checkout", "seg_zzzzzz_0002"),
                )
            ],
        }
    )
    suite = suite_of(
        case(
            screen_id="checkout",
            steps=[{"action": "Open it"}],
            source_refs=[ref("seg_zzzzzz_0002")],
        )
    )

    elements = elements_of(
        suite,
        flow,
        [
            observed("seg_zzzzzz_0001", 'On screen "home" the user clicks the "Cart" link.'),
            observed("seg_zzzzzz_0002", 'On screen "checkout" the user clicks the "Cart" link.'),
        ],
    )

    assert elements.covered["checkout/cart_link"] == ("QA-001",)
    assert elements.covered["home/cart_link"] == (), "a different control entirely"
    assert elements.evidence_linked["home/cart_link"] == (), "and not even linked"


def test_the_reported_metrics_and_per_condition_test_ids_agree() -> None:
    """Every number in the section is derivable from the lists beside it.

    Checked across all six dimensions of the stored suite, because a count
    that disagrees with its own detail is how a coverage report starts lying.
    """
    suite = TestSuite.model_validate(
        json.loads((FIXTURES / "suite.json").read_text(encoding="utf-8"))
    )
    flow = Flow.model_validate(json.loads((FIXTURES / "flow.json").read_text(encoding="utf-8")))
    segments = [
        SourceSegment.model_validate(row)
        for row in json.loads((FIXTURES / "segments.json").read_text(encoding="utf-8"))
    ]
    known_ids = {testcase.test_id for testcase in suite.qa}

    for dimension in coverage_report(suite, flow, segments).dimensions:
        payload = dimension.to_dict()
        covered = {key: tests for key, tests in payload["covered"].items() if tests}
        linked = payload.get("evidence_linked", {})

        assert payload["identified_count"] == len(payload["identified"])
        assert payload["covered_count"] == len(covered)
        assert payload.get("evidence_linked_count", 0) == len(linked)
        assert sorted(payload["uncovered"]) == sorted(set(payload["identified"]) - set(covered))
        if payload["denominator_known"] and payload["identified"]:
            assert payload["percentage"] == round(
                100 * len(covered) / len(payload["identified"]), 1
            )
        else:
            assert payload["percentage"] is None, (
                "an unenumerated or empty inventory reports no percentage "
                "rather than one over a denominator nothing establishes"
            )
        for tests in (*covered.values(), *linked.values()):
            assert tests, "an empty list is not reported as an answer"
            assert set(tests) <= known_ids, "every ID names a case in this suite"
            assert list(tests) == sorted(set(tests)), "sorted and deduplicated"
        assert not set(covered) & set(linked), "tested and merely-cited stay disjoint"
