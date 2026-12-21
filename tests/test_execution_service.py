"""Executing an approved suite: eligibility, recording, isolation, errors.

Driven by a fake transport, so nothing here reaches the execution service, a
browser or a website. What is pinned is the part this backend owns:

* **eligibility** is the Phase 2 conversion's answer and nothing else. A case
  runs exactly when the export artifact for that tier contains it, so a
  blocking semantic problem, an unresolved locator or an unsupported operation
  keeps a case off the browser.
* **recording** happens beside the approved suite. The suite's own artifact is
  byte-identical afterwards and every case in it still says `NOT_RUN`.
* **isolation**: a run belongs to one project and one suite version, and
  reading one never answers with another's.
* **failures that are not results**: an unreachable service writes nothing.
"""

import json
import uuid
from collections.abc import Iterator
from typing import Any

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.execution.client import ExecutionClient, ExecutionUnavailable
from app.execution.records import latest_execution_statuses
from app.execution.service import EXECUTION_STAGE, ExecutionService, NoEligibleTests
from app.models.artifact import TestCaseVersion as SuiteVersionRow
from app.models.processing import ProcessingRun
from app.schemas.enums import ExecutionStatus
from app.schemas.testing import TestSuite
from app.testgen.phase2 import ExportTier, convert_suite
from tests.execution_fixtures import ExecutionSeed, seed_executable_project

# --- a transport that answers from a script ----------------------------------


class FakeTransport:
    """Answers each POST from a per-test script, and records what it was sent."""

    def __init__(
        self, answers: dict[str, dict[str, Any]] | None = None, error: Exception | None = None
    ):
        self.answers = answers or {}
        self.error = error
        self.sent: list[dict[str, Any]] = []

    def post_case(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.sent.append(payload)
        if self.error is not None:
            raise self.error
        test_id = str(payload.get("id") or payload.get("test_id"))
        answer = self.answers.get(test_id)
        if answer is None:
            answer = passing(test_id, assertions=len(payload.get("expected") or []))
        return {"message": "Functional test completed", "result": answer}


def passing(test_id: str, *, assertions: int = 1) -> dict[str, Any]:
    steps: list[dict[str, Any]] = [{"step": 1, "action": "goto", "status": "passed"}]
    for index in range(assertions):
        steps.append(
            {"step": f"Expected {index + 1}", "action": "url_contains", "status": "passed"}
        )
    return {
        "test_id": test_id,
        "name": test_id,
        "status": "passed",
        "runner_contract_version": 2,
        "evidence_dir": f"/evidence/{test_id}_1",
        "screenshots": [f"/evidence/{test_id}_1/step_1_after.png"],
        "steps": steps,
    }


def failing(test_id: str, kind: str, code: str, detail: str = "boom") -> dict[str, Any]:
    return {
        "test_id": test_id,
        "name": test_id,
        "status": "failed",
        "runner_contract_version": 2,
        "error": detail,
        "failure": {"kind": kind, "code": code, "detail": detail, "step": 2, "action": "click"},
        "steps": [
            {"step": 1, "action": "goto", "status": "passed"},
            {
                "step": 2,
                "action": "click",
                "status": "failed",
                "error": detail,
                "kind": kind,
                "code": code,
            },
        ],
    }


def service_with(transport: FakeTransport, *, concurrency: int = 1) -> ExecutionService:
    return ExecutionService(ExecutionClient(transport=transport, max_concurrency=concurrency))


# --- fixtures ----------------------------------------------------------------


@pytest.fixture
def approved(db_session: Session) -> ExecutionSeed:
    """The real walkthrough project: approved, with execution-ready cases."""
    return seed_executable_project(db_session)


def stored_suite(db_session: Session, project_id: uuid.UUID) -> dict[str, Any]:
    row = db_session.execute(
        sa.select(SuiteVersionRow).where(
            SuiteVersionRow.project_id == project_id, SuiteVersionRow.is_current
        )
    ).scalar_one()
    return row.artifact


def eligible_ids(db_session: Session, seeded: ExecutionSeed, tier: ExportTier) -> list[str]:
    """What the export artifact for this tier contains, computed independently."""
    from app.api.v1.tests_review import _project_segments
    from app.testgen.approval_service import TestSuiteApprovalService

    detail = TestSuiteApprovalService().approved_suite(db_session, project_id=seeded.project_id)
    report = convert_suite(
        detail.test_suite, seeded.flow, _project_segments(db_session, seeded.project_id)
    )
    return [case["id"] for case in report.artifact(tier)]


# --- 1. eligibility is the conversion's answer -------------------------------


def test_only_the_tier_s_cases_are_dispatched(db_session: Session, approved: ExecutionSeed) -> None:
    """The dispatched set is exactly the export artifact for that tier."""
    transport = FakeTransport()
    wanted = eligible_ids(db_session, approved, ExportTier.EXECUTION_READY)

    run = service_with(transport).execute_approved(db_session, project_id=approved.project_id)

    assert wanted, "the fixture must have something execution-ready"
    assert [payload["id"] for payload in transport.sent] == wanted
    assert [record.test_id for record in run.cases] == wanted


def test_a_case_outside_the_tier_is_recorded_as_blocked_with_its_reason(
    db_session: Session, approved: ExecutionSeed
) -> None:
    """Every canonical case is accounted for, dispatched or not."""
    run = service_with(FakeTransport()).execute_approved(db_session, project_id=approved.project_id)

    suite = TestSuite.model_validate(stored_suite(db_session, approved.project_id))
    accounted = {record.test_id for record in (*run.cases, *run.not_eligible)}
    assert accounted == {case.test_id for case in suite.qa}

    for record in run.not_eligible:
        assert record.status == ExecutionStatus.BLOCKED.value
        assert record.dispatched is False
        assert record.detail, "a withheld case says why"


def test_the_exploratory_tier_dispatches_more_but_passes_nothing_extra(
    db_session: Session, approved: ExecutionSeed
) -> None:
    """An exploratory case runs and verifies nothing, so it cannot be `PASSED`.

    The fake answers each dispatched case with as many assertions as its
    payload carries - which is zero for an exploratory case, because that is
    exactly what makes it exploratory.
    """
    ready = eligible_ids(db_session, approved, ExportTier.EXECUTION_READY)
    exploratory = eligible_ids(db_session, approved, ExportTier.WITH_EXPLORATORY)
    assert len(exploratory) > len(ready), "the fixture must have an exploratory case"

    run = service_with(FakeTransport()).execute_approved(
        db_session, project_id=approved.project_id, tier=ExportTier.WITH_EXPLORATORY
    )

    by_id = {record.test_id: record for record in run.cases}
    for test_id in set(exploratory) - set(ready):
        record = by_id[test_id]
        assert record.status == ExecutionStatus.INCONCLUSIVE.value
        assert "verified" in record.detail


def test_nothing_eligible_is_an_error_rather_than_an_empty_run(db_session: Session) -> None:
    """A suite with nothing runnable gets a reason, not a run of zero cases.

    Seeded with every case rewritten as an inspection with nothing quotable -
    the shape Phase 2 converts to no runner case at all. Seeded that way
    rather than edited afterwards, because the stored version is immutable.
    """
    inspection_only = seed_executable_project(db_session, inspection_only=True)
    transport = FakeTransport()
    with pytest.raises(NoEligibleTests) as exc:
        service_with(transport).execute_approved(db_session, project_id=inspection_only.project_id)

    assert transport.sent == [], "nothing was dispatched"
    assert exc.value.details["tier"] == ExportTier.EXECUTION_READY.value
    assert exc.value.details["withheld"] > 0


def test_an_unapproved_project_is_a_not_found(db_session: Session, project_id: uuid.UUID) -> None:
    from app.core.errors import NotFoundError

    with pytest.raises(NotFoundError):
        service_with(FakeTransport()).execute_approved(db_session, project_id=project_id)


# --- 2. what is recorded, and where --------------------------------------------


def test_the_approved_artifact_is_untouched_by_a_run(
    db_session: Session, approved: ExecutionSeed
) -> None:
    """The suite is immutable. Execution records live beside it."""
    before = json.dumps(stored_suite(db_session, approved.project_id), sort_keys=True)

    service_with(FakeTransport()).execute_approved(db_session, project_id=approved.project_id)

    after = json.dumps(stored_suite(db_session, approved.project_id), sort_keys=True)
    assert after == before
    suite = TestSuite.model_validate(json.loads(after))
    assert {case.status for case in suite.qa} == {ExecutionStatus.NOT_RUN}


def test_the_run_is_stored_as_a_processing_run_with_the_stage_marker(
    db_session: Session, approved: ExecutionSeed
) -> None:
    """The table's own purpose: one row per stage run, with its summary."""
    run = service_with(FakeTransport()).execute_approved(db_session, project_id=approved.project_id)

    row = db_session.get(ProcessingRun, run.run_id)
    assert row is not None
    assert row.project_id == approved.project_id
    assert row.test_case_version_id is not None, "the approved version is pinned"
    assert row.started_at is not None and row.completed_at is not None
    assert row.input_summary["stage"] == EXECUTION_STAGE
    assert row.input_summary["suite_version_no"] == 1
    assert row.input_summary["tier"] == ExportTier.EXECUTION_READY.value


def test_each_record_keeps_its_provenance_and_the_runner_s_own_steps(
    db_session: Session, approved: ExecutionSeed
) -> None:
    run = service_with(FakeTransport()).execute_approved(db_session, project_id=approved.project_id)

    for record in run.cases:
        assert record.test_id
        assert record.source_refs, "the segments behind the dispatched steps"
        assert all(ref.startswith("seg_") for ref in record.source_refs)
        assert record.steps, "the runner's per-step outcome is preserved"
        assert record.steps[0]["action"] == "goto"
        assert record.evidence_dir
        assert record.screenshots


def test_a_failure_is_recorded_with_its_classification(
    db_session: Session, approved: ExecutionSeed
) -> None:
    wanted = eligible_ids(db_session, approved, ExportTier.EXECUTION_READY)
    transport = FakeTransport(
        {wanted[0]: failing(wanted[0], "automation_error", "locator_ambiguous", "3 elements match")}
    )

    run = service_with(transport).execute_approved(db_session, project_id=approved.project_id)

    record = next(r for r in run.cases if r.test_id == wanted[0])
    assert record.status == ExecutionStatus.AUTOMATION_ERROR.value
    assert record.failure_classification == "LOCATOR_ISSUE"
    assert record.detail == "3 elements match"
    assert "could not act on the element" in record.qualification


def test_a_case_the_service_answered_nothing_for_is_blocked(
    db_session: Session, approved: ExecutionSeed
) -> None:
    """A missing result is not a pass, and not silently dropped."""

    class Silent(FakeTransport):
        def post_case(self, payload):
            self.sent.append(payload)
            return {"message": "ok", "result": {"test_id": "SOMETHING-ELSE", "status": "passed"}}

    run = service_with(Silent()).execute_approved(db_session, project_id=approved.project_id)

    assert all(record.status == ExecutionStatus.BLOCKED.value for record in run.cases)
    assert all("returned no result" in record.detail for record in run.cases)


def test_a_case_whose_request_failed_is_recorded_as_sent(
    db_session: Session, approved: ExecutionSeed
) -> None:
    """The service failed mid-batch: the case it failed on was still sent."""
    wanted = eligible_ids(db_session, approved, ExportTier.EXECUTION_READY)
    assert len(wanted) >= 2

    class FailsSecond(FakeTransport):
        def post_case(self, payload):
            if len(self.sent) == 1:
                self.sent.append(payload)
                raise ExecutionUnavailable("down", details={})
            return super().post_case(payload)

    transport = FailsSecond()
    run = service_with(transport).execute_approved(db_session, project_id=approved.project_id)

    by_id = {record.test_id: record for record in run.cases}
    first, second = (str(p.get("id") or p.get("test_id")) for p in transport.sent[:2])
    assert by_id[first].status == ExecutionStatus.PASSED.value
    assert by_id[second].status == ExecutionStatus.BLOCKED.value
    assert by_id[second].dispatched is True, "it may have acted on the application"
    assert "may have run" in by_id[second].detail
    for test_id in wanted:
        if test_id not in {first, second}:
            assert by_id[test_id].dispatched is False, "never started"


def test_answers_are_paired_with_cases_by_position(
    db_session: Session, approved: ExecutionSeed
) -> None:
    """A result with no test_id still lands on the case it answered."""
    wanted = eligible_ids(db_session, approved, ExportTier.EXECUTION_READY)
    target = wanted[0]

    class Anonymous(FakeTransport):
        def post_case(self, payload):
            body = super().post_case(payload)
            if str(payload.get("id") or payload.get("test_id")) == target:
                body["result"] = failing("", "automation_error", "locator_ambiguous", "2 match")
            return body

    run = service_with(Anonymous()).execute_approved(db_session, project_id=approved.project_id)
    record = next(r for r in run.cases if r.test_id == target)
    assert record.status == ExecutionStatus.AUTOMATION_ERROR.value
    assert record.detail == "2 match"


# --- 3. a service that is not there is not a result ---------------------------


def test_an_unreachable_service_writes_no_record(
    db_session: Session, approved: ExecutionSeed
) -> None:
    transport = FakeTransport(error=ExecutionUnavailable("down", details={}))

    with pytest.raises(ExecutionUnavailable):
        service_with(transport).execute_approved(db_session, project_id=approved.project_id)

    runs = (
        db_session.execute(
            sa.select(ProcessingRun).where(
                ProcessingRun.project_id == approved.project_id,
                ProcessingRun.input_summary["stage"].astext == EXECUTION_STAGE,
            )
        )
        .scalars()
        .all()
    )
    assert runs == [], "nothing was learned, so nothing was recorded"


def test_the_first_transport_failure_stops_the_run(
    db_session: Session, approved: ExecutionSeed
) -> None:
    """A page of identical transport errors is not a page of test results."""
    transport = FakeTransport(error=ExecutionUnavailable("down", details={}))

    with pytest.raises(ExecutionUnavailable):
        service_with(transport).execute_approved(db_session, project_id=approved.project_id)

    assert len(transport.sent) == 1


# --- 4. isolation -------------------------------------------------------------


def test_runs_are_scoped_to_their_project(db_session: Session, approved: ExecutionSeed) -> None:
    other = seed_executable_project(db_session)

    service_with(FakeTransport()).execute_approved(db_session, project_id=approved.project_id)

    mine = ExecutionService.runs_for(db_session, project_id=approved.project_id)
    theirs = ExecutionService.runs_for(db_session, project_id=other.project_id)
    assert len(mine) == 1
    assert theirs == []


def test_runs_are_scoped_to_their_suite_version(
    db_session: Session, approved: ExecutionSeed
) -> None:
    service_with(FakeTransport()).execute_approved(db_session, project_id=approved.project_id)

    assert (
        len(
            ExecutionService.runs_for(
                db_session, project_id=approved.project_id, suite_version_no=1
            )
        )
        == 1
    )
    assert (
        ExecutionService.runs_for(db_session, project_id=approved.project_id, suite_version_no=2)
        == []
    )


def test_a_generation_run_is_not_reported_as_an_execution(
    db_session: Session, approved: ExecutionSeed
) -> None:
    """`processing_runs` holds every stage; the marker is what separates them."""
    before = ExecutionService.runs_for(db_session, project_id=approved.project_id)
    assert before == [], "the generation run that made this suite is not an execution"

    service_with(FakeTransport()).execute_approved(db_session, project_id=approved.project_id)

    after = ExecutionService.runs_for(db_session, project_id=approved.project_id)
    assert len(after) == 1


def test_the_latest_run_wins_per_case(db_session: Session, approved: ExecutionSeed) -> None:
    wanted = eligible_ids(db_session, approved, ExportTier.EXECUTION_READY)
    failing_first = FakeTransport(
        {wanted[0]: failing(wanted[0], "assertion_failed", "assertion_failed")}
    )
    service_with(failing_first).execute_approved(db_session, project_id=approved.project_id)
    assert (
        latest_execution_statuses(db_session, project_id=approved.project_id, suite_version_no=1)[
            wanted[0]
        ]
        == ExecutionStatus.FAILED.value
    )

    service_with(FakeTransport()).execute_approved(db_session, project_id=approved.project_id)

    statuses = latest_execution_statuses(
        db_session, project_id=approved.project_id, suite_version_no=1
    )
    assert statuses[wanted[0]] == ExecutionStatus.PASSED.value


def test_a_status_lookup_for_another_version_is_empty(
    db_session: Session, approved: ExecutionSeed
) -> None:
    service_with(FakeTransport()).execute_approved(db_session, project_id=approved.project_id)

    assert (
        latest_execution_statuses(db_session, project_id=approved.project_id, suite_version_no=2)
        == {}
    )


# --- 5. determinism -----------------------------------------------------------


def test_two_runs_of_the_same_suite_dispatch_the_same_cases(
    db_session: Session, approved: ExecutionSeed
) -> None:
    first, second = FakeTransport(), FakeTransport()

    service_with(first).execute_approved(db_session, project_id=approved.project_id)
    service_with(second).execute_approved(db_session, project_id=approved.project_id)

    assert [p["id"] for p in first.sent] == [p["id"] for p in second.sent]
    assert first.sent == second.sent, "the payloads are identical too"


def test_the_dispatched_payload_is_the_export_artifact(
    db_session: Session, approved: ExecutionSeed
) -> None:
    """What runs is what `?download=true` hands over - no extra keys, no fewer."""
    transport = FakeTransport()
    from app.api.v1.tests_review import _project_segments
    from app.testgen.approval_service import TestSuiteApprovalService

    detail = TestSuiteApprovalService().approved_suite(db_session, project_id=approved.project_id)
    artifact = convert_suite(
        detail.test_suite, approved.flow, _project_segments(db_session, approved.project_id)
    ).artifact(ExportTier.EXECUTION_READY)

    service_with(transport).execute_approved(db_session, project_id=approved.project_id)

    assert transport.sent == artifact


@pytest.fixture(autouse=True)
def _no_real_http(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Belt and braces: a real HTTP call from this module is a test bug."""

    def forbidden(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("this module must not make an HTTP request")

    monkeypatch.setattr("app.execution.client.HttpTransport.post_case", forbidden)
    yield
