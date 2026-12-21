"""The readiness diagnostic: structured, total, and unable to contradict itself.

**The finding.** A ParcelPilot suite reported 54 QA cases that would not
execute, and the diagnosis it offered was `missing_locator` for 16 of them,
`no_resolved_steps` for most of the rest. Both were true and neither was
actionable, because the same slug covered six different causes owed to four
different people: a generator that invented an element id, a reconstruction
that described a container where the case meant an item inside it, a source
that never recorded the control, a role table that had not been taught a
spelling, a runner with no double-click, and seeded data nobody could arrange.
A reader given one slug for all six goes looking for locators, and for two
thirds of the cases there is no locator to find.

So a diagnostic answers five questions, and four of them are data:

* `kind` - what went wrong;
* `path`, and `part` read from it - which part of the case;
* `responsible_stage` - the **earliest** stage that could have prevented it;
* `limitation` - what sort of shortfall it is;
* `blocks_execution` - whether the case can run at all. **Derived.**

**Why that last word is the point of this file.** `blocks_execution` used to be
a constructor argument. A call site could therefore declare a *step* problem
non-blocking, and one did: an unaddressable inspection, on the reasoning that
an inspection performs no action. The case was emitted with a canonical step
that had produced no runner step, `canonical_steps_converted` rose, and nothing
new had been expressed. The §3 requirement is that a reason category cannot
vary independently of the actual conversion outcome, and the way this file
enforces it is that no caller can say.

Offline: synthetic suites. No provider, no database, no browser.
"""

from __future__ import annotations

from typing import Any

import pytest

from app.testgen.phase2 import ExportTier
from app.testgen.phase2.problems import (
    DIAGNOSIS,
    EXECUTION_PARTS,
    CasePart,
    ConversionProblem,
    LimitationCategory,
    ProblemKind,
    ResponsibleStage,
    part_of,
)
from tests.test_testgen_readiness_hardening import (
    case,
    convert,
    flow_with_element,
    outcome_of,
)

# --- 1. the table is total and closed -----------------------------------------


def test_every_problem_kind_has_a_diagnosis() -> None:
    """A new kind cannot be added without deciding who owes it.

    The whole value of the stage field is that a reader can act on it, so a
    kind with no stage would be a sixth slug meaning "unknown cause" - the
    thing this replaced.
    """
    missing = [kind.value for kind in ProblemKind if kind not in DIAGNOSIS]
    assert missing == [], f"these kinds have no diagnosis: {missing}"


def test_the_diagnosis_table_names_no_kind_that_does_not_exist() -> None:
    """The other direction, so a renamed kind cannot leave a dead row."""
    assert set(DIAGNOSIS) == set(ProblemKind)


@pytest.mark.parametrize("kind", list(ProblemKind))
def test_a_problem_reports_the_kinds_own_limitation(kind: ProblemKind) -> None:
    """`limitation` is a property of the kind alone and cannot be overridden.

    Deliberately not a constructor argument: "what sort of shortfall is a
    missing locator" has one answer, and letting a call site say otherwise is
    how the same slug came to mean six things.
    """
    problem = ConversionProblem(test_id="QA-001", path="steps[0]", kind=kind, detail="x")

    assert problem.limitation is DIAGNOSIS[kind].limitation
    assert problem.limitation in set(LimitationCategory)


@pytest.mark.parametrize("kind", list(ProblemKind))
def test_a_problem_defaults_to_the_stage_its_kind_declares(kind: ProblemKind) -> None:
    """Omitting the stage is allowed; getting an unintended one is not."""
    problem = ConversionProblem(test_id="QA-001", path="steps[0]", kind=kind, detail="x")

    assert problem.responsible_stage is DIAGNOSIS[kind].default_stage
    assert problem.responsible_stage in set(ResponsibleStage)


def test_a_stage_the_kind_does_not_permit_is_refused() -> None:
    """Closed, because a reader acts on this field.

    `missing_locator` may legitimately name three stages and the conversion
    chooses between them per case. It may not name `environment`: there is no
    branch that would mean it, so one appearing is a caller bug and must fail
    where it is written rather than mislead a reader downstream.
    """
    with pytest.raises(ValueError, match="cannot be attributed to"):
        ConversionProblem(
            test_id="QA-001",
            path="steps[0]",
            kind=ProblemKind.MISSING_LOCATOR,
            detail="x",
            responsible_stage=ResponsibleStage.ENVIRONMENT,
        )


@pytest.mark.parametrize("kind", list(ProblemKind))
def test_every_stage_a_kind_permits_is_accepted(kind: ProblemKind) -> None:
    """The permitted set must be usable, or a branch has nothing to record."""
    diagnosis = DIAGNOSIS[kind]
    for stage in {diagnosis.default_stage, *diagnosis.stages}:
        problem = ConversionProblem(
            test_id="QA-001",
            path="steps[0]",
            kind=kind,
            detail="x",
            responsible_stage=stage,
        )
        assert problem.responsible_stage is stage


# --- 2. blocking is derived, not declared -------------------------------------


def test_blocks_execution_cannot_be_passed_to_a_problem() -> None:
    """The constructor argument is gone, and that is the enforcement.

    Not a style preference. With the argument present, the non-blocking
    inspection was a one-word change at a call site; without it, the same
    change requires moving the problem to a different part of the case, which
    is a claim a reader can check.
    """
    with pytest.raises(TypeError):
        ConversionProblem(  # type: ignore[call-arg]
            test_id="QA-001",
            path="steps[0]",
            kind=ProblemKind.MISSING_LOCATOR,
            detail="x",
            blocks_execution=False,
        )


@pytest.mark.parametrize(
    ("path", "part"),
    [
        ("url", CasePart.URL),
        ("steps", CasePart.STEPS),
        ("steps[0]", CasePart.STEPS),
        ("steps[12].test_data", CasePart.STEPS),
        ("steps[3].test_data.Email", CasePart.STEPS),
        ("preconditions[1]", CasePart.PRECONDITIONS),
        ("assertions[0]", CasePart.ASSERTIONS),
        ("expected_result", CasePart.EXPECTED_RESULT),
    ],
)
def test_the_path_root_decides_which_part_is_at_fault(path: str, part: CasePart) -> None:
    """A deeper path cannot change the answer.

    `steps[2].test_data` is a problem with a step however specifically it is
    addressed, so the index and the field are addressing detail and the root is
    the classification.
    """
    assert part_of(path) is part


@pytest.mark.parametrize("path", ["", "nonsense", "whatever[0]", "steps_total"])
def test_an_unrecognised_path_is_treated_as_blocking(path: str) -> None:
    """The safe answer to "we do not know".

    A path shape nobody taught this module is likelier a new way for a case to
    be unrunnable than a new way for it to be unverifiable, and calling an
    unknown fault harmless is how a case ships that cannot run.
    """
    assert part_of(path) is CasePart.UNKNOWN
    assert CasePart.UNKNOWN in EXECUTION_PARTS
    problem = ConversionProblem(
        test_id="QA-001", path=path, kind=ProblemKind.MISSING_LOCATOR, detail="x"
    )
    assert problem.blocks_execution


@pytest.mark.parametrize(
    ("path", "blocks"),
    [
        ("url", True),
        ("steps", True),
        ("steps[0]", True),
        ("preconditions[0]", True),
        ("assertions[0]", False),
        ("expected_result", False),
    ],
)
def test_what_a_case_needs_to_run_blocks_and_what_it_needs_to_verify_does_not(
    path: str, blocks: bool
) -> None:
    """The rule, stated once.

    A URL, the preconditions and the steps are what a case needs to *run*. Its
    assertions and its expected result are what it needs to *verify*. The
    second kind of gap leaves a case that runs and does what it says, which is
    worth exporting on the exploratory tier; conflating the two is what made an
    earlier exporter report fifteen cases and ship none.
    """
    problem = ConversionProblem(
        test_id="QA-001",
        path=path,
        kind=ProblemKind.UNSUPPORTED_CAPABILITY,
        detail="x",
    )
    assert problem.blocks_execution is blocks


def test_one_kind_blocks_or_not_according_to_the_part_it_is_about() -> None:
    """The case the derivation has to get right, or it is not expressive enough.

    `unsupported_capability` is raised twice: for a step operation this runner
    cannot perform, which stops the case running, and for an assertion it
    cannot express, which does not. A rule keyed on the kind would have to pick
    one and be wrong about the other - which is why the key is the part.
    """
    step = ConversionProblem(
        test_id="QA-001",
        path="steps[1]",
        kind=ProblemKind.UNSUPPORTED_CAPABILITY,
        detail="no double click",
    )
    assertion = ConversionProblem(
        test_id="QA-001",
        path="assertions[0]",
        kind=ProblemKind.UNSUPPORTED_CAPABILITY,
        detail="no assertion expresses it",
    )

    assert step.blocks_execution and not assertion.blocks_execution
    assert step.kind is assertion.kind, "one kind, two outcomes, decided by the part"


def test_an_unaddressable_inspection_blocks_because_it_is_a_step() -> None:
    """The withdrawn change, now unexpressible rather than merely undone.

    The reasoning was not silly - an inspection performs no action - and it was
    still wrong, because the case was emitted with a canonical step that
    produced no runner step. Marking it non-blocking now requires claiming it
    is not a problem with a step.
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

    (problem,) = [p for p in report.problems if p.kind is ProblemKind.UNVERIFIABLE_INSPECTION]
    assert problem.part is CasePart.STEPS
    assert problem.blocks_execution
    assert outcome_of(report).case is None


# --- 3. the stage follows the branch that produced it -------------------------


def test_a_target_the_flow_declares_elsewhere_is_the_generators_fault() -> None:
    """The evidence exists; the case was written against the wrong screen."""
    flow = flow_with_element("el-1", element_type="button", label="Confirm")
    extra = flow.model_dump()
    extra["screens"].append(
        {
            "screen_id": "s02-other",
            "name": "Other",
            "elements": [
                {
                    "element_id": "el-2",
                    "label": "Dispatch",
                    "element_type": "button",
                    "source_refs": extra["screens"][0]["source_refs"],
                }
            ],
            "source_refs": extra["screens"][0]["source_refs"],
        }
    )
    report = convert(
        type(flow).model_validate(extra),
        case(steps=[{"step_number": 1, "action": "Click the control", "target": "el-2"}]),
    )

    (problem,) = [p for p in report.problems if p.kind is ProblemKind.MISSING_LOCATOR]
    assert problem.responsible_stage is ResponsibleStage.TEST_GENERATION
    assert "s02-other" in problem.detail, "and the prose names the screen"


def test_a_container_the_flow_declares_here_is_the_reconstructions_fault() -> None:
    """The case is right, the evidence names the thing, and its kind is wrong.

    This is the 16-case group. No locator will be found by looking, because
    what is needed is evidence identifying the *item* inside the container -
    which is a reconstruction change, not a locator hunt.
    """
    report = convert(
        flow_with_element("el-1", element_type="list", label="available slots"),
        case(steps=[{"step_number": 1, "action": "Click the control", "target": "el-1"}]),
    )

    (problem,) = [p for p in report.problems if p.kind is ProblemKind.MISSING_LOCATOR]
    assert problem.responsible_stage is ResponsibleStage.FLOW_RECONSTRUCTION


def test_an_invented_element_id_is_the_generators_fault() -> None:
    """Written as an id, declared on no screen: the generator made it up."""
    report = convert(
        flow_with_element("el-1", element_type="button", label="Confirm"),
        case(steps=[{"step_number": 1, "action": "Click the control", "target": "el-99"}]),
    )

    (problem,) = [p for p in report.problems if p.kind is ProblemKind.MISSING_LOCATOR]
    assert problem.responsible_stage is ResponsibleStage.TEST_GENERATION
    assert "generation fault" in problem.detail


def test_a_prose_target_naming_no_declared_element_is_the_sources_fault() -> None:
    """A logical target nothing recorded: no later stage could have produced it."""
    report = convert(
        flow_with_element("el-1", element_type="button", label="Confirm"),
        case(
            steps=[
                {
                    "step_number": 1,
                    "action": "Click the control",
                    "target": "the dispatch window selector",
                }
            ]
        ),
    )

    (problem,) = [p for p in report.problems if p.kind is ProblemKind.MISSING_LOCATOR]
    assert problem.responsible_stage is ResponsibleStage.INGESTION


def test_a_step_naming_no_target_at_all_is_the_generators_fault() -> None:
    """A generated step that did not say what it acts on."""
    report = convert(
        flow_with_element("el-1", element_type="button", label="Confirm"),
        case(steps=[{"step_number": 1, "action": "Click the thing"}]),
    )

    problems = [p for p in report.problems if p.kind is ProblemKind.MISSING_LOCATOR]
    assert problems, "a click with no object needs a target"
    assert problems[0].responsible_stage is ResponsibleStage.TEST_GENERATION


def test_one_kind_splits_across_three_stages_in_one_suite() -> None:
    """The finding, reproduced: the same slug, three different jobs.

    This is what the 54 looked like and why the slug alone was not a plan.
    """
    report = convert(
        flow_with_element("el-1", element_type="list", label="available slots"),
        case(
            test_id="QA-001",
            steps=[{"step_number": 1, "action": "Click the control", "target": "el-1"}],
        ),
        case(
            test_id="QA-002",
            steps=[{"step_number": 1, "action": "Click the control", "target": "el-77"}],
        ),
        case(
            test_id="QA-003",
            steps=[
                {
                    "step_number": 1,
                    "action": "Click the control",
                    "target": "the dispatch window selector",
                }
            ],
        ),
    )

    stages = {
        p.test_id: p.responsible_stage
        for p in report.problems
        if p.kind is ProblemKind.MISSING_LOCATOR
    }

    assert stages == {
        "QA-001": ResponsibleStage.FLOW_RECONSTRUCTION,
        "QA-002": ResponsibleStage.TEST_GENERATION,
        "QA-003": ResponsibleStage.INGESTION,
    }
    assert len(set(stages.values())) == 3, "one kind, three jobs, three people"


# --- 4. the report carries it -------------------------------------------------


def _suite_of_three() -> Any:
    return convert(
        flow_with_element("el-1", element_type="list", label="available slots"),
        case(
            test_id="QA-001",
            steps=[{"step_number": 1, "action": "Click the control", "target": "el-1"}],
        ),
        case(
            test_id="QA-002",
            steps=[{"step_number": 1, "action": "Click the control", "target": "el-77"}],
        ),
        case(
            test_id="QA-003",
            preconditions=["A dispatch account already exists with seeded parcels"],
            steps=[{"step_number": 1, "action": "Click the control", "target": "el-1"}],
        ),
    )


def test_the_report_groups_blocked_cases_by_who_owes_the_fix() -> None:
    """The grouping an operator plans from."""
    payload = _suite_of_three().to_dict(ExportTier.EXECUTION_READY)
    stages = payload["summary"]["responsible_stages"]

    assert ResponsibleStage.FLOW_RECONSTRUCTION.value in stages
    assert ResponsibleStage.TEST_GENERATION.value in stages
    assert "QA-002" in stages[ResponsibleStage.TEST_GENERATION.value]


def test_the_report_groups_blocked_cases_by_what_sort_of_shortfall_it_is() -> None:
    """Whether the work is possible at all, which the kind does not say."""
    payload = _suite_of_three().to_dict(ExportTier.EXECUTION_READY)
    limitations = payload["summary"]["limitations"]

    assert LimitationCategory.EVIDENCE_ABSENT.value in limitations
    assert LimitationCategory.ENVIRONMENT_REQUIRED.value in limitations
    assert "QA-003" in limitations[LimitationCategory.ENVIRONMENT_REQUIRED.value]


def test_the_three_groupings_describe_one_population() -> None:
    """The invariant that keeps them honest.

    Three cuts of the same set of blocked cases. If a stage grouping listed a
    case no blocker grouping did, one of them would be counting something else
    - which is how a readiness figure starts flattering itself.
    """
    payload = _suite_of_three().to_dict(ExportTier.EXECUTION_READY)
    summary = payload["summary"]

    def union(grouped: dict[str, list[str]]) -> set[str]:
        return {test_id for ids in grouped.values() for test_id in ids}

    blocked = union(summary["blockers"])
    assert blocked, "the fixture must block something, or nothing is compared"
    assert union(summary["responsible_stages"]) == blocked
    assert union(summary["limitations"]) == blocked


def test_every_reported_problem_carries_the_structured_diagnosis() -> None:
    """Per problem, in the payload, for every case - not only the blocked ones."""
    payload = _suite_of_three().to_dict(ExportTier.EXECUTION_READY)
    seen = 0
    for entry in payload["cases"]:
        for problem in entry["problems"]:
            seen += 1
            assert problem["case_part"] in {part.value for part in CasePart}
            assert problem["responsible_stage"] in {s.value for s in ResponsibleStage}
            assert problem["limitation"] in {c.value for c in LimitationCategory}
            assert isinstance(problem["blocks_execution"], bool)
            assert problem["detail"], "and the prose a reader acts on survives"
    assert seen, "the fixture must report problems, or nothing is checked"


def test_the_structured_diagnosis_agrees_with_the_prose_it_replaces() -> None:
    """Neither is authoritative alone, and they may not disagree.

    `blocks_execution` is derived from the path, and the path is set by the
    branch that wrote the sentence. A problem whose prose explains a step and
    whose path says `expected_result` would be a real inconsistency, so the
    agreement is asserted rather than assumed.
    """
    for problem in _suite_of_three().problems:
        assert problem.blocks_execution == (problem.part in EXECUTION_PARTS)
        assert DIAGNOSIS[problem.kind].permits(problem.responsible_stage)


# --- 5. the diagnosis names the step and the evidence, as §3 requires ---------


def test_a_blocker_names_the_exact_step_and_what_evidence_exists() -> None:
    """Five things in one diagnostic: what, where, which stage, what sort, and
    what the evidence does say.

    The last is the one that was missing. "No control matches" sent a reader
    looking for a missing element when the flow declared it plainly; saying
    *what the flow does declare* is the difference between an actionable
    diagnosis and a dead end.
    """
    report = convert(
        flow_with_element("el-1", element_type="list", label="available slots"),
        case(
            steps=[
                {"step_number": 1, "action": "Click the control", "target": "el-1"},
            ]
        ),
    )

    (problem,) = [p for p in report.problems if p.kind is ProblemKind.MISSING_LOCATOR]

    assert problem.path.startswith("steps["), "the exact step"
    assert problem.part is CasePart.STEPS
    assert problem.responsible_stage is ResponsibleStage.FLOW_RECONSTRUCTION
    assert problem.limitation is LimitationCategory.EVIDENCE_ABSENT
    assert "el-1" in problem.detail, "what the flow does declare"
    assert "'list'" in problem.detail, "and in what kind, which is the obstacle"


def test_a_prerequisite_blocker_names_the_environment_not_a_missing_locator() -> None:
    """Seeded data is nobody's locator bug.

    Two of the 54 were here, and reporting them alongside locator gaps implied
    a fix that does not exist.
    """
    report = convert(
        flow_with_element("el-1", element_type="button", label="Confirm"),
        case(
            preconditions=["A dispatch account already exists with seeded parcels"],
            steps=[{"step_number": 1, "action": "Click the control", "target": "el-1"}],
        ),
    )

    (problem,) = [p for p in report.problems if p.kind is ProblemKind.UNSATISFIED_PREREQUISITE]
    assert problem.part is CasePart.PRECONDITIONS
    assert problem.blocks_execution
    assert problem.responsible_stage is ResponsibleStage.ENVIRONMENT
    assert problem.limitation is LimitationCategory.ENVIRONMENT_REQUIRED


def test_a_runner_gap_is_attributed_to_the_runner_not_to_the_case() -> None:
    """Double-click reads fine; Playwright's vendored runner has no such action.

    Reporting it as an unreadable verb pointed at the generator, which had
    written a perfectly clear step.
    """
    report = convert(
        flow_with_element("el-1", element_type="button", label="Confirm"),
        case(
            steps=[
                {
                    "step_number": 1,
                    "action": "Double-click the control",
                    "target": "el-1",
                }
            ]
        ),
    )

    (problem,) = [p for p in report.problems if p.kind is ProblemKind.UNSUPPORTED_CAPABILITY]
    assert problem.responsible_stage is ResponsibleStage.RUNNER_CAPABILITY
    assert problem.limitation is LimitationCategory.CAPABILITY_ABSENT
    assert problem.blocks_execution, "the step is on the running half of the case"
