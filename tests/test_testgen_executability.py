"""Executability triage and deterministic repair, grounded in the real spec.

Offline throughout. No provider is constructed, no budget is touched, and every
verdict comes from the real `app.testgen.quality.check_quality` rather than from
a reimplementation of it.

`SPEC` is the CampusOne UAT specification's own sentences, copied from the
segments of project `d68c4c83` (137 segments, flow v1 approved 2026-10-24). They
are the statements the contract extractor reads, and using the real text is the
point: a repair that cites `seg_1b36be_0030` has to be citing the segment that
actually states BR-03.

**The original 69-case suite did not survive.** A rejected test suite is rolled
back whole and test generation has no debug capture, so the cases below are
*reconstructed* from the reported paths and titles — faithful in shape and
wording, not byte-identical to what the model produced.
"""

from types import SimpleNamespace
from typing import Any

import pytest

from app.schemas.testing import TestSuite
from app.testgen.environment import extract_environment_contract
from app.testgen.executability import (
    Resolution,
    assess_executability,
    repair_executability,
)
from app.testgen.quality import check_quality
from tests.factories import explicit

# --- the real specification text -------------------------------------------------

LOCKOUT_SEG = "seg_1b36be_0030"
ENVIRONMENT_SEG = "seg_1b36be_0021"
ENTRY_SEG = "seg_1b36be_0120"
CONVENTION_SEG = "seg_1b36be_0023"
ATTENDANCE_SEG = "seg_1b36be_0077"
UPLOAD_SEG = "seg_1b36be_0085"

#: Verbatim from the CampusOne UAT specification's segments.
SPEC: list[tuple[str, str]] = [
    (
        ENVIRONMENT_SEG,
        (
            "2.1 Environment assumptions • Desktop and mobile browsers are "
            "supported; layouts may differ but required actions remain available. "
            "• UAT environment has pre-seeded fictional users, terms, course "
            "offerings, assignments, grade data, and fee balances."
        ),
    ),
    (
        CONVENTION_SEG,
        (
            "2.2 Test data conventions Use student IDs such as STU-20481 and course "
            "codes such as CSE210, MAT205, and HUM110. These are fabricated "
            "identifiers. Use the term 2026-FALL for the examples in this document."
        ),
    ),
    (
        LOCKOUT_SEG,
        (
            "Direct URL navigation must not bypass authorization. Security BR-03 "
            "After five consecutive failed sign-in attempts, the account is locked "
            "for 15 minutes. A successful sign-in resets the consecutive-failure "
            "counter."
        ),
    ),
    (
        ATTENDANCE_SEG,
        (
            "Medium Timetable row CO-ATT-02 Attendance shows sessions held, attended "
            "sessions, cancelled sessions, and percentage calculated under BR-08."
        ),
    ),
    (
        UPLOAD_SEG,
        (
            "Medium Version behavior CO-ASG-06 Interrupted upload or failed "
            "submission must not show success or create a phantom submission record. "
            "The student can retry safely."
        ),
    ),
    (
        ENTRY_SEG,
        (
            "14.2 Entry criteria • UAT environment is available and test "
            "accounts are seeded. • The term, course capacity, registration "
            "dates, assignment deadlines, result publication states, and fee "
            "outcomes are configured."
        ),
    ),
]


@pytest.fixture
def segments() -> list[SimpleNamespace]:
    """The spec as the shape `extract_environment_contract` reads."""
    return [SimpleNamespace(segment_id=sid, text=text) for sid, text in SPEC]


def case(
    test_id: str,
    *,
    title: str,
    preconditions: list[str],
    steps: list[dict[str, Any]],
    screen_id: str = "sign-in",
    segment: str = LOCKOUT_SEG,
    **overrides: Any,
) -> dict[str, Any]:
    """A QA case complete in every field the gate checks but the one under test.

    Filled out deliberately: a case missing `assertions`, `objective`,
    `application_area` or `risk` collects four unrelated problems, and a test
    about state setup would then be asserting against noise.
    """
    payload: dict[str, Any] = {
        "test_id": test_id,
        "title": title,
        "objective": f"Verify {title.lower()} behaves as the specification states.",
        "application_area": "Identity",
        "category": "negative",
        "test_level": "system",
        "behavior_support": "explicit",
        "screen_id": screen_id,
        "preconditions": preconditions,
        "steps": steps,
        "expected_result": "A generic authentication error is shown and no session starts.",
        "assertions": [
            {
                "assertion": "The error message does not reveal whether the account exists.",
                "verification_method": "screen text",
            }
        ],
        "priority": "high",
        "risk": {
            "impact": "a revealing error message lets an attacker enumerate accounts",
            "likelihood": "medium",
            "rationale": "the specification states the generic-error requirement",
        },
        "source_refs": [explicit(segment)],
    }
    payload.update(overrides)
    return payload


def suite_of(*cases: dict[str, Any]) -> TestSuite:
    return TestSuite.model_validate({"qa": list(cases), "developer": []})


def kinds_at(suite: TestSuite, path: str) -> set[str]:
    return {p.kind for p in check_quality(suite, None, require_completeness=True) if p.path == path}


# --- the reported failures, reconstructed -----------------------------------------


def lockout_case(test_id: str = "QA-002") -> dict[str, Any]:
    """QA-002 / QA-048: depends on a locked account, says nothing about how.

    `preconditions` is **empty**, which is how the reported cases actually came
    back. `quality._qa_case_problems` builds its `requirement_text` from the
    title as well, so a case titled "Locked account ..." is state dependent
    with nothing in the list — and because
    `quality._case_supplies_a_value_elsewhere` treats any non-empty list as
    proof the inputs are defined, an empty one is also what lets the
    `missing_test_data` problems fire at all.
    """
    return case(
        test_id,
        title="Locked account rejects a correct sign-in",
        preconditions=[],
        steps=[
            {"action": "Open the sign-in page", "target": "sign-in"},
            {"action": "Enter correct password and sign in", "target": "sign-in"},
        ],
    )


def cancelled_session_case() -> dict[str, Any]:
    """QA-069: depends on a cancelled session, says nothing about how."""
    return case(
        "QA-069",
        title="Cancelled session does not reduce attendance percentage",
        preconditions=[],
        steps=[{"action": "Open the attendance view", "target": "attendance"}],
        screen_id="timetable-attendance",
        segment=ATTENDANCE_SEG,
        application_area="Attendance",
        category="positive",
        expected_result="The attendance percentage excludes the cancelled session.",
        assertions=[
            {
                "assertion": "The displayed percentage matches attended over sessions held.",
                "verification_method": "screen text",
            }
        ],
        risk={
            "impact": "a wrong percentage misreports a student's eligibility",
            "likelihood": "medium",
            "rationale": "BR-08 states the calculation",
        },
    )


def network_failure_case() -> dict[str, Any]:
    """QA-025: the step names no value and the source names no mechanism."""
    return case(
        "QA-025",
        title="Upload network failure shows no false success",
        preconditions=[],
        steps=[{"action": "Simulate network failure during upload", "target": "assignments"}],
        screen_id="assignments",
        segment=UPLOAD_SEG,
        application_area="Assignments",
        expected_result="No success message is shown and no submission record is created.",
        assertions=[
            {
                "assertion": "The submission list shows no new entry.",
                "verification_method": "screen text",
            }
        ],
        risk={
            "impact": "a phantom submission record hides a lost assignment",
            "likelihood": "medium",
            "rationale": "CO-ASG-06 states the requirement",
        },
    )


# --- A. input completeness --------------------------------------------------------


def test_a_step_that_consumes_an_input_without_a_value_is_flagged() -> None:
    """QA-003 / QA-048 / QA-050: "Enter correct password" with null `test_data`."""
    suite = suite_of(lockout_case())

    assert "missing_test_data" in kinds_at(suite, "qa[0].steps[1]")


def test_a_step_that_genuinely_needs_no_input_is_not_flagged() -> None:
    """The over-rejection guard. Opening a page consumes nothing.

    Without this, a validator that flagged every null `test_data` would reject
    the majority of correct steps in any suite.
    """
    suite = suite_of(lockout_case())

    assert "missing_test_data" not in kinds_at(suite, "qa[0].steps[0]")


@pytest.mark.parametrize(
    "action",
    [
        "Open the dashboard",
        "Observe the attendance percentage",
        "Click Sign out",
        "Review the displayed error message",
        "Navigate to the results page",
    ],
)
def test_no_input_actions_stay_unflagged(action: str) -> None:
    suite = suite_of(
        case(
            "QA-100",
            title="Observation only",
            preconditions=[],
            steps=[{"action": action, "target": "dashboard"}],
        )
    )

    assert "missing_test_data" not in kinds_at(suite, "qa[0].steps[0]")


def test_a_supplied_value_clears_the_input_problem() -> None:
    suite = suite_of(
        case(
            "QA-101",
            title="Sign-in with a wrong password is rejected",
            preconditions=[],
            steps=[
                {
                    "action": "Enter a valid ID with wrong password",
                    "target": "sign-in",
                    "test_data": "STU-20481 / not-the-real-password",
                }
            ],
        )
    )

    assert "missing_test_data" not in kinds_at(suite, "qa[0].steps[0]")


# --- B. state and fixture completeness --------------------------------------------


def test_an_undefined_lockout_state_is_flagged(segments: list[SimpleNamespace]) -> None:
    suite = suite_of(lockout_case())

    assert "unreproducible_precondition" in kinds_at(suite, "qa[0].preconditions")


def test_the_lockout_state_is_repaired_from_the_source_rule(
    segments: list[SimpleNamespace],
) -> None:
    """The repair the source licenses: BR-03 says how an account becomes locked.

    No fixture is invented. The case drives the state itself, following a rule
    the specification states, and the repaired precondition quotes it.
    """
    outcome = repair_executability(suite_of(lockout_case()), segments)

    assert len(outcome.applied) == 1
    (applied,) = outcome.applied
    assert applied.problem.test_id == "QA-002"
    assert applied.grounded_in is not None
    assert applied.grounded_in.segment_id == LOCKOUT_SEG

    repaired = outcome.suite.qa[0].preconditions[0]
    assert "Locked account" in repaired, "the state the gate named"
    assert "five consecutive failed sign-in attempts" in repaired, "the source's own words"
    assert LOCKOUT_SEG in repaired, "the citation travels with the claim"

    # And it actually satisfies the gate that rejected it.
    assert "unreproducible_precondition" not in kinds_at(outcome.suite, "qa[0].preconditions")


def test_the_repair_is_revalidated_rather_than_assumed(
    segments: list[SimpleNamespace],
) -> None:
    """The returned report comes from re-running the gate on the repaired suite."""
    outcome = repair_executability(suite_of(lockout_case()), segments)

    precondition_problems = [
        t for t in outcome.report.triage if t.problem.path == "qa[0].preconditions"
    ]
    assert precondition_problems == [], "the repaired problem is gone from the report"
    # The step with no value is untouched and still reported: a deterministic
    # repair must not make a suite look executable by fixing a different thing.
    assert any(t.problem.kind == "missing_test_data" for t in outcome.report.triage)
    assert not outcome.report.executable


def test_a_state_the_source_cannot_produce_is_an_environment_gap(
    segments: list[SimpleNamespace],
) -> None:
    """QA-069: the spec mentions cancelled sessions but never how to create one.

    No repair is attempted, and the report says what a test environment has to
    provide. This is the honest outcome, not a failure of the repair.
    """
    outcome = repair_executability(suite_of(cancelled_session_case()), segments)

    assert outcome.applied == (), "nothing was invented"
    assert outcome.suite.qa[0].preconditions == [], "nothing was written in"
    (gap,) = outcome.report.gaps
    assert gap.problem.test_id == "QA-069"
    assert gap.required_capability is not None
    assert "cancelled session" in gap.required_capability.casefold()


def test_an_unrepaired_suite_is_returned_unchanged(
    segments: list[SimpleNamespace],
) -> None:
    """A caller that repairs nothing persists exactly the object it had."""
    suite = suite_of(cancelled_session_case())

    outcome = repair_executability(suite, segments)

    assert outcome.suite is suite
    assert not outcome.changed


def test_a_network_failure_without_a_mechanism_is_a_gap(
    segments: list[SimpleNamespace],
) -> None:
    """QA-025. CO-ASG-06 requires the behaviour and names no way to cause it."""
    report = assess_executability(suite_of(network_failure_case()), segments)

    assert not report.executable
    # The step supplies no value and the source offers no interception hook, so
    # nothing here can be repaired deterministically.
    assert report.of(Resolution.DETERMINISTIC) == ()
    assert "missing_test_data" in {t.problem.kind for t in report.triage}


def test_an_empty_contract_licenses_no_repair() -> None:
    """A source that says nothing about its environment must not yield a repair."""
    outcome = repair_executability(suite_of(lockout_case()), [])

    assert outcome.applied == ()
    assert outcome.suite.qa[0].preconditions == [], "nothing was written in"
    assert outcome.report.contract.is_empty
    assert not outcome.report.executable, "the problem is still reported"


def test_a_repaired_step_problem_survives_the_repair(
    segments: list[SimpleNamespace],
) -> None:
    """Repairing the state must not switch off the input check for the case.

    **This used to be a masking problem and is now a plain one.** When this test
    was written, `quality._case_supplies_a_value_elsewhere` returned True for
    any non-empty `preconditions` list, so writing a precondition stopped the
    gate reporting `missing_test_data` for the same case — six of the ten
    reported CampusOne problems were of that kind. The repair had to carry them
    forward marked `masked` to avoid reading as executable.

    `app.testgen.step_inputs` closed that at the root: the question is now asked
    per step, and a precondition only answers it when it states a value *and* is
    about that step's input. The repaired precondition does neither, so the step
    problem is simply still reported — no masking involved.
    """
    suite = suite_of(lockout_case())
    assert "missing_test_data" in kinds_at(suite, "qa[0].steps[1]")

    outcome = repair_executability(suite, segments)

    # The state problem is fixed; the step's missing value is untouched and the
    # gate still says so of its own accord.
    assert "unreproducible_precondition" not in kinds_at(outcome.suite, "qa[0].preconditions")
    assert "missing_test_data" in kinds_at(outcome.suite, "qa[0].steps[1]")

    reported = [t for t in outcome.report.triage if t.problem.kind == "missing_test_data"]
    assert [t.problem.path for t in reported] == ["qa[0].steps[1]"]
    assert not any(t.masked for t in reported), "nothing needs masking any more"
    assert not outcome.report.executable


def test_the_masking_safety_net_still_catches_a_suppressed_problem(
    segments: list[SimpleNamespace],
) -> None:
    """`_carry_masked` is kept as a guard, not retired with the bug it caught.

    The specific loophole is closed, but the property it threatened — a repair
    to one problem silencing another — is a shape any future gate change could
    reintroduce. This drives the mechanism directly: a problem present before
    and absent after, which nothing repaired, must come back marked `masked`.
    """
    from app.testgen.executability import (
        ExecutabilityReport,
        Resolution,
        Triage,
        _carry_masked,
    )
    from app.testgen.quality import QualityProblem

    vanished = QualityProblem(
        path="qa[0].steps[1]",
        test_id="QA-002",
        kind="missing_test_data",
        detail="the action consumes an input",
    )
    repaired = QualityProblem(
        path="qa[0].preconditions",
        test_id="QA-002",
        kind="unreproducible_precondition",
        detail="the case depends on a 'Locked account' state",
    )
    empty = extract_environment_contract(segments)
    before = ExecutabilityReport(
        triage=(
            Triage(vanished, Resolution.MODEL),
            Triage(repaired, Resolution.DETERMINISTIC),
        ),
        contract=empty,
    )
    after = ExecutabilityReport(triage=(), contract=empty)

    carried = _carry_masked(before, after, [Triage(repaired, Resolution.DETERMINISTIC)])

    assert [t.problem.kind for t in carried] == ["missing_test_data"]
    assert carried[0].masked is True


def test_a_case_with_an_existing_precondition_is_appended_to_not_replaced(
    segments: list[SimpleNamespace],
) -> None:
    """The other shape: a bare state already written as a precondition."""
    stated = lockout_case()
    stated["preconditions"] = ["Account is in a locked state"]

    outcome = repair_executability(suite_of(stated), segments)

    assert len(outcome.applied) == 1
    repaired = outcome.suite.qa[0].preconditions[0]
    assert repaired.startswith("Account is in a locked state")
    assert LOCKOUT_SEG in repaired


# --- the contract extractor -------------------------------------------------------


def test_the_contract_is_read_out_of_the_source(segments: list[SimpleNamespace]) -> None:
    contract = extract_environment_contract(segments)

    assert not contract.is_empty
    assert {f.segment_id for f in contract.provisioned} == {ENVIRONMENT_SEG, ENTRY_SEG}
    assert any(f.segment_id == LOCKOUT_SEG for f in contract.thresholds)
    assert "STU-20481" in contract.identifiers
    assert "CSE210" in contract.identifiers


def test_every_contract_fact_carries_its_citation(
    segments: list[SimpleNamespace],
) -> None:
    """A repair built on the contract has to be as traceable as generation was."""
    contract = extract_environment_contract(segments)

    for fact in contract.facts:
        assert fact.segment_id.startswith("seg_")
        assert fact.quote
        assert fact.segment_id in fact.cite()


def test_the_matcher_requires_full_coverage_not_best_overlap(
    segments: list[SimpleNamespace],
) -> None:
    """The two false matches an earlier draft produced on this exact text.

    "cancelled session" must not match a rule that merely says "session", and
    "network failure during upload" must not match BR-03 because both say
    "fail". A confidently wrong citation is worse than none.
    """
    contract = extract_environment_contract(segments)

    assert contract.threshold_for("locked account") is not None
    assert contract.threshold_for("Account lockout") is not None, "inflection is folded"
    assert contract.threshold_for("network failure during upload") is None
    assert contract.threshold_for("cancelled session") is None
    assert contract.simulation_for("network failure during upload") is None


def test_an_unrelated_specification_yields_no_false_contract() -> None:
    """Ordinary product prose is not an environment contract."""
    prose = [
        SimpleNamespace(
            segment_id="seg_x_0001",
            text=(
                "The dashboard shows pending tasks. Users can configure their "
                "notification preferences. The system is available during business hours."
            ),
        )
    ]

    contract = extract_environment_contract(prose)

    assert contract.provisioned == ()
    assert contract.simulations == ()


# --- C. independent execution and no-fabrication ----------------------------------


def test_no_credential_value_is_ever_fabricated(segments: list[SimpleNamespace]) -> None:
    """The hard line. A working password is not derivable from the source.

    The lockout repair is allowed because BR-03 states the *procedure*. No
    repair may fill in a value the specification never gives, so the step that
    needs a correct password stays unrepaired and reported.
    """
    outcome = repair_executability(suite_of(lockout_case()), segments)

    repaired_text = " ".join(outcome.suite.qa[0].preconditions)
    for step in outcome.suite.qa[0].steps:
        assert step.test_data is None, "no value was invented"
    assert "password is" not in repaired_text.casefold()
    assert any(t.problem.kind == "missing_test_data" for t in outcome.report.triage)


def test_a_repair_only_ever_appends(segments: list[SimpleNamespace]) -> None:
    """The author's wording survives; the mechanism is added beside it."""
    original = lockout_case()
    original["preconditions"] = ["Account is in a locked state", "Browser cache is clear"]
    # Two entries: the repair must touch exactly the one naming the state.

    outcome = repair_executability(suite_of(original), segments)
    repaired = outcome.suite.qa[0].preconditions

    assert len(repaired) == 2, "no entry was added or dropped"
    assert repaired[0].startswith("Account is in a locked state")
    assert repaired[1] == "Browser cache is clear", "untouched entries stay identical"


def test_source_refs_and_citations_survive_repair(
    segments: list[SimpleNamespace],
) -> None:
    """Traceability must be exactly what it was: repair touches prose only."""
    suite = suite_of(lockout_case())
    before = [(r.segment_id, r.confidence) for r in suite.qa[0].source_refs]

    outcome = repair_executability(suite, segments)
    after = [(r.segment_id, r.confidence) for r in outcome.suite.qa[0].source_refs]

    assert after == before
    assert outcome.suite.qa[0].behavior_support == suite.qa[0].behavior_support
    assert outcome.suite.qa[0].priority == suite.qa[0].priority
    assert outcome.suite.qa[0].test_id == "QA-002"
    assert outcome.suite.qa[0].assertions == suite.qa[0].assertions


def test_a_valid_case_is_left_completely_alone(segments: list[SimpleNamespace]) -> None:
    """The over-rejection guard for the whole layer."""
    good = case(
        "QA-200",
        title="Wrong password is rejected without revealing the account",
        preconditions=[
            (f"The UAT environment's pre-seeded test student STU-20481 exists ({ENVIRONMENT_SEG})")
        ],
        steps=[
            {
                "action": "Enter a valid ID with wrong password",
                "target": "sign-in",
                "test_data": "STU-20481 / not-the-real-password",
            }
        ],
    )

    report = assess_executability(suite_of(good), segments)

    assert report.executable
    assert report.triage == ()


# --- reporting: a draft is never mislabeled executable ----------------------------


def test_executable_is_false_whenever_anything_is_reported(
    segments: list[SimpleNamespace],
) -> None:
    report = assess_executability(suite_of(network_failure_case()), segments)

    assert report.triage
    assert not report.executable


def test_the_report_metrics_are_json_safe(segments: list[SimpleNamespace]) -> None:
    import json

    report = assess_executability(
        suite_of(lockout_case(), cancelled_session_case(), network_failure_case()),
        segments,
    )

    blob = json.dumps(report.to_metrics())
    assert "environment_contract" in blob
    assert "required_capabilities" in blob
    metrics = json.loads(blob)
    assert metrics["executable"] is False
    assert metrics["problem_count"] == len(report.triage)
    assert set(metrics["by_resolution"]) <= {"deterministic", "model", "environment_gap"}


def test_each_triage_entry_names_the_case_the_path_and_the_fix(
    segments: list[SimpleNamespace],
) -> None:
    """Requirement: test ID, field path, issue, required correction."""
    report = assess_executability(suite_of(lockout_case()), segments)

    for item in report.triage:
        row = item.to_dict()
        assert row["test_id"] == "QA-002"
        assert row["path"].startswith("qa[0]")
        assert row["detail"]
        assert row["resolution"] in {"deterministic", "model", "environment_gap"}


# --- bounded and provider-free ----------------------------------------------------


def test_repair_makes_no_provider_call(
    segments: list[SimpleNamespace], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A deterministic repair must not be able to spend budget.

    `get_provider` is the one seam every provider call goes through, and
    `BudgetedProvider` wraps whatever it returns — so a call here would both
    cost money and be invisible to this layer's own contract.
    """
    from app.llm import factory

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the executability layer must not call a provider")

    monkeypatch.setattr(factory, "get_provider", forbidden)

    outcome = repair_executability(suite_of(lockout_case()), segments)

    assert outcome.changed


def test_repair_is_a_single_pass(segments: list[SimpleNamespace]) -> None:
    """Idempotent: running it again finds nothing more to do, and does not stack.

    Without this a repaired precondition could be re-matched and appended to on
    every pass, growing without bound.
    """
    first = repair_executability(suite_of(lockout_case()), segments)
    second = repair_executability(first.suite, segments)

    assert second.applied == ()
    assert second.suite.qa[0].preconditions == first.suite.qa[0].preconditions
