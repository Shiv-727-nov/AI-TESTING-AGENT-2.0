"""Execution readiness: is this converted case able to verify its objective?

The layer that decides what gets exported, so these tests are about the
distinctions it exists to keep:

* **serialisable is not ready.** Every case in this module serialises. What
  separates them is whether their steps are faithful, whether a target is
  unambiguous, whether a value is available, and whether anything the runner
  can check verifies what the case set out to verify.
* **unconvertible is not the same as manual.** A case needing one locator is
  information away from automation; a case that only ever asked a human to
  read a label is not. They are classified differently because an operator
  does different things with them.
* **the classification is a function of the criteria**, not a label applied
  beside them. The property test below asserts exactly that, so a future
  change cannot report "ready" while a criterion says otherwise.

Written against the rules rather than against the sample suite: the cases here
are built per test from whatever evidence each one needs.
"""

from typing import Any

import pytest

from app.testgen.phase2 import (
    Claim,
    ClaimSupport,
    ConversionStatus,
    ExportTier,
    LocatorSyntax,
    Operation,
    OperationSupport,
    ProblemKind,
    Readiness,
    RunnerProfile,
    convert_suite,
)
from tests.test_testgen_phase2 import (
    REF,
    flow_with,
    qa_case,
    segment,
    suite_with,
    walkthrough_segments,
)

#: A capture of one screen with two controls and a recorded URL. Enough to
#: resolve a URL and a target, which is the baseline every case here starts
#: from so that what differs between them is the thing under test.
READY_EXPECTED = "The user is redirected to /dashboard.html"


def convert(*cases: dict[str, Any], runner: RunnerProfile | None = None) -> Any:
    return convert_suite(
        suite_with(*cases),
        flow_with("home", screen_refs=[REF]),
        walkthrough_segments(),
        **({"runner": runner} if runner is not None else {}),
    )


def only(report: Any) -> Any:
    assert len(report.outcomes) == 1
    return report.outcomes[0]


# --- 1. the four classifications, each for its own reason ---------------------


def test_steps_and_verification_both_hold_up_is_execution_ready() -> None:
    """The one classification the default export contains."""
    outcome = only(
        convert(
            qa_case(
                steps=[{"action": "Click the Log in button"}],
                expected_result=READY_EXPECTED,
            )
        )
    )

    assert outcome.status is ConversionStatus.CONVERTED
    assert outcome.readiness is Readiness.EXECUTION_READY
    assert outcome.assessment.unmet == ()
    assert outcome.export_tier is ExportTier.EXECUTION_READY


def test_faithful_steps_with_nothing_to_check_is_exploratory() -> None:
    """It will run. It cannot fail for the right reason, so it is not ready.

    This is the distinction the export tiers are built on: useful for walking a
    path and collecting evidence, and not a test of the objective.
    """
    outcome = only(
        convert(
            qa_case(
                steps=[{"action": "Click the Log in button"}],
                expected_result="The operation completes successfully",
            )
        )
    )

    assert outcome.status is ConversionStatus.PARTIAL
    assert outcome.readiness is Readiness.EXPLORATORY
    assert [criterion.name for criterion in outcome.assessment.unmet] == [
        "outcome_expressible",
        "verification_meaningful",
    ]
    assert outcome.case is not None and outcome.case.steps


@pytest.mark.parametrize(
    ("steps", "kind"),
    [
        ([{"action": "Click the Save button"}], ProblemKind.MISSING_LOCATOR),
        ([{"action": "Enter the Email"}], ProblemKind.MISSING_VALUE),
        (
            [{"action": "Enter the Email", "test_data": "api_key=AKIA-1"}],
            ProblemKind.SENSITIVE_TEST_DATA,
        ),
    ],
)
def test_a_missing_piece_of_information_is_needs_information(
    steps: list[dict[str, Any]], kind: ProblemKind
) -> None:
    """One target, one value or one fixture away from being automatable."""
    outcome = only(convert(qa_case(steps=steps, expected_result=READY_EXPECTED)))

    assert outcome.readiness is Readiness.NEEDS_INFORMATION
    assert kind in {problem.kind for problem in outcome.problems}
    assert outcome.export_tier is None


def test_a_case_with_nothing_for_a_browser_to_do_is_manual_only() -> None:
    """An inspection the source never quoted is a human's job, not a gap."""
    outcome = only(
        convert(
            qa_case(
                steps=[{"action": "Read the product description"}],
                expected_result="The description mentions the warranty",
            )
        )
    )

    assert outcome.status is ConversionStatus.UNCONVERTIBLE
    assert outcome.readiness is Readiness.MANUAL_ONLY
    assert outcome.export_tier is None
    assert outcome.canonical["steps"][0]["action"] == "Read the product description"


def test_a_case_with_no_resolvable_url_is_not_ready_either() -> None:
    """Nowhere to start is not something a tier can paper over."""
    outcome = only(
        convert(
            qa_case(steps=[{"action": "Click the Continue button"}]),
        )
    )

    assert outcome.readiness in {Readiness.NEEDS_INFORMATION, Readiness.MANUAL_ONLY}
    assert outcome.export_tier is None


# --- 2. the criteria are the classification ----------------------------------


READINESS_CASES = [
    # (description, case, expected readiness)
    (
        "ready",
        qa_case(steps=[{"action": "Click the Log in button"}], expected_result=READY_EXPECTED),
        Readiness.EXECUTION_READY,
    ),
    (
        "no assertion",
        qa_case(
            steps=[{"action": "Click the Log in button"}],
            expected_result="It works",
        ),
        Readiness.EXPLORATORY,
    ),
    (
        "one step of two missing",
        qa_case(
            steps=[
                {"action": "Click the Log in button"},
                {"action": "Click the Register button"},
            ],
            expected_result=READY_EXPECTED,
        ),
        Readiness.NEEDS_INFORMATION,
    ),
    (
        "nothing executable",
        qa_case(
            steps=[{"action": "Observe the summary"}],
            expected_result="It looks right",
        ),
        Readiness.MANUAL_ONLY,
    ),
]


@pytest.mark.parametrize(
    ("description", "case", "expected"),
    READINESS_CASES,
    ids=[row[0] for row in READINESS_CASES],
)
def test_the_classification_matrix(
    description: str, case: dict[str, Any], expected: Readiness
) -> None:
    assert only(convert(case)).readiness is expected, description


@pytest.mark.parametrize(
    ("description", "case", "expected"),
    READINESS_CASES,
    ids=[row[0] for row in READINESS_CASES],
)
def test_execution_ready_holds_exactly_when_every_criterion_is_met(
    description: str, case: dict[str, Any], expected: Readiness
) -> None:
    """The property, not the label: ready iff nothing is unmet, and vice versa.

    A future change that classified a case ready while a criterion failed - or
    withheld one whose criteria all pass - breaks here rather than in
    production.
    """
    outcome = only(convert(case))

    assert (outcome.readiness is Readiness.EXECUTION_READY) == (outcome.assessment.unmet == ()), (
        description
    )
    reported = {criterion.name for criterion in outcome.assessment.criteria}
    assert reported == {
        "actions_expressible",
        # A case whose only runner step is the opening navigation this
        # conversion inserts has had nothing of its own expressed, so whatever
        # it verifies rests on one quoted string. Reported like every other
        # criterion, which is what keeps the classification a function of them.
        "case_acts_for_itself",
        "targets_resolvable",
        "data_available",
        "outcome_expressible",
        "verification_meaningful",
        "prerequisites_satisfied",
    }, "every criterion is answered for every case, met or not"


def test_each_criterion_carries_its_own_explanation() -> None:
    """A reader sees why, not just what."""
    outcome = only(
        convert(
            qa_case(
                steps=[{"action": "Click the Log in button"}, {"action": "Click Register"}],
                expected_result=READY_EXPECTED,
            )
        )
    )

    actions = next(
        criterion
        for criterion in outcome.assessment.criteria
        if criterion.name == "actions_expressible"
    )
    assert actions.met is False
    assert "1 of 2" in actions.detail, actions.detail


# --- 3. export filtering follows readiness, and nothing else ------------------


def mixed_report() -> Any:
    """One case of each classification, in one suite."""
    return convert(
        qa_case(
            test_id="QA-READY",
            steps=[{"action": "Click the Log in button"}],
            expected_result=READY_EXPECTED,
        ),
        qa_case(
            test_id="QA-EXPLORE",
            steps=[{"action": "Click the Log in button"}],
            expected_result="Something happens",
        ),
        qa_case(
            test_id="QA-NEEDS",
            steps=[{"action": "Click the Save button"}],
            expected_result=READY_EXPECTED,
        ),
        qa_case(
            test_id="QA-MANUAL",
            steps=[{"action": "Observe the banner"}],
            expected_result="It looks right",
        ),
    )


def test_the_default_export_is_execution_ready_only() -> None:
    report = mixed_report()

    assert [case["id"] for case in report.artifact()] == ["QA-READY"]
    assert report.to_dict()["summary"]["exported"] == 1


def test_the_exploratory_tier_is_additive_and_bounded() -> None:
    """Ready plus exploratory, and never anything that is not runnable."""
    report = mixed_report()

    wider = [case["id"] for case in report.artifact(ExportTier.WITH_EXPLORATORY)]
    assert wider == ["QA-READY", "QA-EXPLORE"]
    assert {case["id"] for case in report.artifact()} <= set(wider)
    for tier in ExportTier:
        ids = {case["id"] for case in report.artifact(tier)}
        assert "QA-NEEDS" not in ids and "QA-MANUAL" not in ids


def test_an_exported_case_never_carries_a_blocking_problem() -> None:
    """The invariant that keeps a half-converted case out of every tier."""
    report = mixed_report()

    for tier in ExportTier:
        exported = {case["id"] for case in report.artifact(tier)}
        for outcome in report.outcomes:
            if outcome.test_id in exported:
                assert not [p for p in outcome.problems if p.blocks_execution]


def test_every_case_is_accounted_for_whichever_tier_is_asked_for() -> None:
    report = mixed_report()

    for tier in ExportTier:
        payload = report.to_dict(tier)
        assert [case["test_id"] for case in payload["cases"]] == [
            "QA-READY",
            "QA-EXPLORE",
            "QA-NEEDS",
            "QA-MANUAL",
        ]
        assert payload["summary"]["exported"] == len(report.artifact(tier))
        assert sum(payload["summary"]["readiness"].values()) == 4


def test_the_unmet_criteria_index_names_the_cases_behind_each_gap() -> None:
    """What an operator acts on: which cases one fix would move."""
    report = mixed_report()

    unmet = report.unmet_criteria()
    assert unmet["outcome_expressible"] == ["QA-EXPLORE", "QA-MANUAL", "QA-NEEDS"]
    assert unmet["targets_resolvable"] == ["QA-NEEDS"]
    assert "QA-READY" not in {test_id for ids in unmet.values() for test_id in ids}


# --- 4. prerequisites ---------------------------------------------------------


def test_a_precondition_the_case_already_satisfies_is_not_a_gap() -> None:
    """ "The user is on /" is where the opening navigation puts them.

    Decided against the evidence - the destination it names resolves to the
    URL the case starts on - rather than by reading the sentence for intent.
    """
    outcome = only(
        convert(
            qa_case(
                preconditions=["The user is on http://localhost:8001/"],
                steps=[{"action": "Click the Log in button"}],
                expected_result=READY_EXPECTED,
            )
        )
    )

    assert outcome.readiness is Readiness.EXECUTION_READY
    assert ProblemKind.UNSATISFIED_PREREQUISITE not in {
        problem.kind for problem in outcome.problems
    }


def test_a_precondition_the_runner_cannot_establish_is_reported() -> None:
    """A cold browser is not a logged-in session, and a test that assumes one
    fails for the wrong reason - so it is named and kept out of the export."""
    outcome = only(
        convert(
            qa_case(
                preconditions=["A registered user with an active subscription exists"],
                steps=[{"action": "Click the Log in button"}],
                expected_result=READY_EXPECTED,
            )
        )
    )

    assert outcome.readiness is Readiness.NEEDS_INFORMATION
    assert outcome.export_tier is None
    problem = next(
        problem
        for problem in outcome.problems
        if problem.kind is ProblemKind.UNSATISFIED_PREREQUISITE
    )
    assert problem.path == "preconditions[0]"
    assert "active subscription" in problem.detail
    assert outcome.canonical["preconditions"] == [
        "A registered user with an active subscription exists"
    ]


def test_several_preconditions_are_each_reported() -> None:
    outcome = only(
        convert(
            qa_case(
                preconditions=["Two items are in the cart", "A coupon exists"],
                steps=[{"action": "Click the Log in button"}],
                expected_result=READY_EXPECTED,
            )
        )
    )

    paths = [
        problem.path
        for problem in outcome.problems
        if problem.kind is ProblemKind.UNSATISFIED_PREREQUISITE
    ]
    assert paths == ["preconditions[0]", "preconditions[1]"]


def test_no_preconditions_is_not_a_gap() -> None:
    outcome = only(
        convert(
            qa_case(
                preconditions=[],
                steps=[{"action": "Click the Log in button"}],
                expected_result=READY_EXPECTED,
            )
        )
    )

    assert outcome.readiness is Readiness.EXECUTION_READY


# --- 5. a vacuous assertion can never make a case ready -----------------------


def test_an_assertion_with_nothing_to_compare_is_not_verification() -> None:
    """Belt and braces for a profile that mismarks a claim.

    A profile whose dialog check is declared to need a value would be given an
    empty one, because "no dialog appeared" carries no text. The conversion
    refuses to emit it, so the case is exploratory rather than apparently
    verified - and that holds for any future claim whose value cannot be
    grounded.
    """
    mismarked = RunnerProfile(
        name="mismarked",
        contract_source="test://mismarked",
        locators=LocatorSyntax(role_name_template="{role}:{name}"),
        operations={
            Operation.NAVIGATE: OperationSupport(
                action="open", needs_value=True, accepts_target=False
            ),
            Operation.CLICK: OperationSupport(action="tap", needs_target=True, accepts_value=False),
        },
        claims={Claim.NO_DIALOG: ClaimSupport(assertion="no_dialog", needs_value=True)},
    )

    outcome = only(
        convert(
            qa_case(
                steps=[{"action": "Click the Log in button"}],
                expected_result="No alert is shown",
            ),
            runner=mismarked,
        )
    )

    assert outcome.case is not None and outcome.case.expected == ()
    assert outcome.readiness is Readiness.EXPLORATORY


def test_a_dialog_claim_is_meaningful_without_a_value() -> None:
    """The counterpart: the real profile marks it as needing none."""
    outcome = only(
        convert(
            qa_case(
                steps=[{"action": "Click the Log in button"}],
                expected_result="No alert is shown",
            )
        )
    )

    assert [e.to_dict() for e in outcome.case.expected] == [{"type": "no_dialog", "value": ""}]
    assert outcome.readiness is Readiness.EXECUTION_READY


def test_readiness_does_not_depend_on_the_order_of_the_suite() -> None:
    """A property of each case, so shuffling the suite moves nothing."""
    cases = [
        qa_case(
            test_id="QA-A",
            steps=[{"action": "Click the Log in button"}],
            expected_result=READY_EXPECTED,
        ),
        qa_case(
            test_id="QA-B",
            steps=[{"action": "Observe the banner"}],
            expected_result="Looks fine",
        ),
    ]
    forwards = {o.test_id: o.readiness for o in convert(*cases).outcomes}
    backwards = {o.test_id: o.readiness for o in convert(*reversed(cases)).outcomes}

    assert forwards == backwards


def test_a_case_on_an_unknown_screen_still_gets_a_verdict() -> None:
    """A screen id the flow does not define resolves no scope and no URL.

    The approval gate forbids this, so it should not arrive - and if it does,
    the conversion reports rather than raises.
    """
    report = convert_suite(
        suite_with(qa_case(screen_id="nowhere")),
        flow_with("home", screen_refs=[REF]),
        [segment(REF, "A specification with no URL in it.")],
    )

    outcome = only(report)
    assert outcome.readiness in set(Readiness)
    assert outcome.export_tier is None
    assert outcome.canonical["screen_id"] == "nowhere"
