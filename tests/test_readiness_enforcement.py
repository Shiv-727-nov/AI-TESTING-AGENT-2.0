"""The readiness gate is a condition of dispatch, not a label beside it.

The gap this closes: `ExecutionService._split` decided what to run from
`Readiness` alone - the conversion's own verdict, which knows nothing about the
deployment. A case the gate had classified `NEEDS_AUTH` could therefore be
dispatched and run signed out against a page it cannot reach, and one
classified `NEEDS_LOCATOR` could be dispatched with a selector nothing
resolves. The status was computed, shown on the readiness screen, and then not
consulted by the component whose decision it describes.

These are invariants over `ReadinessStatus`, so they hold for every caller and
would fail for a new execution path that decided eligibility for itself.
"""

from __future__ import annotations

import pytest

from app.testgen.phase2.gate import (
    AuthRequirement,
    ReadinessStatus,
    assess_gate,
)
from app.testgen.phase2.problems import ConversionProblem, ProblemKind
from app.testgen.phase2.readiness import Assessment, Criterion, Readiness
from app.testgen.phase2.report import CaseOutcome, ConversionStatus, ExportTier


def _problem(kind: ProblemKind, *, blocks: bool = True) -> ConversionProblem:
    return ConversionProblem(test_id="QA-001", path="steps[0]", kind=kind, detail="because")


def _outcome(readiness: Readiness, **gate_kwargs) -> CaseOutcome:
    """An outcome with a real case and a real gate, as the conversion builds it."""
    from app.testgen.phase2.artifact import Phase2Case, Phase2Expectation, Phase2Step

    assessment = Assessment(
        readiness=readiness,
        criteria=(Criterion(name="verifies_something", met=True, detail="it asserts a URL"),),
    )
    problems = gate_kwargs.pop("problems", ())
    case = Phase2Case(
        id="QA-001",
        name="A case",
        url="https://example.test/",
        steps=(Phase2Step(action="goto", value="https://example.test/"),),
        expected=(Phase2Expectation(type="url_contains", value="/"),),
    )
    return CaseOutcome(
        test_id="QA-001",
        status=ConversionStatus.CONVERTED,
        assessment=assessment,
        case=case,
        problems=tuple(problems),
        gate=assess_gate(assessment, problems, **gate_kwargs),
    )


# --- 1. which statuses block ----------------------------------------------------


@pytest.mark.parametrize(
    ("status", "blocks"),
    [
        (ReadinessStatus.READY, False),
        (ReadinessStatus.NEEDS_REVIEW, False),
        (ReadinessStatus.NEEDS_DATA, True),
        (ReadinessStatus.NEEDS_AUTH, True),
        (ReadinessStatus.NEEDS_LOCATOR, True),
        (ReadinessStatus.UNSUPPORTED, True),
    ],
)
def test_a_status_naming_a_missing_input_blocks_dispatch(status, blocks) -> None:
    """Four of six mean "cannot run here"; no tier supplies what they lack."""
    assert status.blocks_dispatch is blocks


def test_every_status_answers_the_question() -> None:
    """A new status would otherwise default to dispatchable by omission."""
    for status in ReadinessStatus:
        assert isinstance(status.blocks_dispatch, bool), status


def test_needs_review_is_the_only_non_ready_status_that_runs() -> None:
    """Because it means "runs and verifies less", which is the exploratory
    tier's whole purpose. Refusing it would delete a feature."""
    runnable = {status for status in ReadinessStatus if not status.blocks_dispatch}
    assert runnable == {ReadinessStatus.READY, ReadinessStatus.NEEDS_REVIEW}


# --- 2. the outcome enforces it ---------------------------------------------------


def test_a_case_needing_a_session_is_not_dispatched_although_it_is_exportable() -> None:
    """The exact defect. Its conversion verdict is execution-ready, so the
    export tier contains it - and running it would run it signed out."""
    outcome = _outcome(
        Readiness.EXECUTION_READY,
        auth=AuthRequirement(required=True, satisfied=False, profile="member"),
    )

    assert outcome.gate_status is ReadinessStatus.NEEDS_AUTH
    assert outcome.exported_in(ExportTier.EXECUTION_READY) is True
    assert outcome.dispatchable_in(ExportTier.EXECUTION_READY) is False
    assert outcome.dispatchable_in(ExportTier.WITH_EXPLORATORY) is False


def test_an_established_session_makes_the_same_case_dispatchable() -> None:
    outcome = _outcome(
        Readiness.EXECUTION_READY,
        auth=AuthRequirement(required=True, satisfied=True, profile="member"),
    )
    assert outcome.gate_status is ReadinessStatus.READY
    assert outcome.dispatchable_in(ExportTier.EXECUTION_READY) is True


def test_a_case_with_an_unresolved_locator_is_not_dispatched() -> None:
    outcome = _outcome(
        Readiness.EXECUTION_READY, problems=(_problem(ProblemKind.AMBIGUOUS_LOCATOR),)
    )
    assert outcome.gate_status is ReadinessStatus.NEEDS_LOCATOR
    assert outcome.dispatchable_in(ExportTier.WITH_EXPLORATORY) is False


def test_an_exploratory_case_still_runs_when_the_operator_asks_for_the_tier() -> None:
    """The feature the enforcement must not delete."""
    outcome = _outcome(Readiness.EXPLORATORY)
    assert outcome.gate_status is ReadinessStatus.NEEDS_REVIEW
    assert outcome.dispatchable_in(ExportTier.EXECUTION_READY) is False, "not in the default tier"
    assert outcome.dispatchable_in(ExportTier.WITH_EXPLORATORY) is True


def test_export_is_unchanged_by_the_enforcement() -> None:
    """A reviewer downloading an artifact still sees what is not ready - that
    is how the gap is visible at all."""
    needs_auth = _outcome(
        Readiness.EXECUTION_READY,
        auth=AuthRequirement(required=True, satisfied=False, profile="member"),
    )
    assert needs_auth.exported_in(ExportTier.EXECUTION_READY) is True


def test_a_case_with_no_runner_case_is_neither_exported_nor_dispatched() -> None:
    outcome = CaseOutcome(
        test_id="QA-001",
        status=ConversionStatus.UNCONVERTIBLE,
        assessment=Assessment(
            readiness=Readiness.NEEDS_INFORMATION,
            criteria=(Criterion(name="has_a_case", met=False, detail="nothing converted"),),
        ),
        case=None,
    )
    assert outcome.exported_in(ExportTier.WITH_EXPLORATORY) is False
    assert outcome.dispatchable_in(ExportTier.WITH_EXPLORATORY) is False


# --- 3. the one place that decides ------------------------------------------------


def test_the_execution_service_asks_the_outcome_rather_than_deciding_itself() -> None:
    """An invariant over the source, because a second execution path that
    filtered on `readiness` would reintroduce the gap silently.

    Read rather than mocked: the point is that no caller writes its own
    eligibility rule, and that is a property of the text.
    """
    import inspect

    from app.execution.service import ExecutionService

    source = inspect.getsource(ExecutionService._split)
    assert "dispatchable_in" in source
    assert "exported_in" not in source, (
        "eligibility is decided by `dispatchable_in`; using `exported_in` here is the gap"
    )
