"""Run the approved suite's execution-ready cases, and record what happened.

The order is the whole design:

1. the **approved** suite and the flow version it was pinned to - never the
   project's newest artifacts, for the reason `approved_suite` exists;
2. `convert_suite`, the same pure conversion the export endpoint serves, so
   what is executed is exactly what `?download=true` hands over;
3. **eligibility**, decided by the conversion report and nothing else: a case
   runs when its own `export_tier` reaches the requested tier. A case with a
   blocking problem has no tier and is never dispatched;
4. dispatch, one case at a time up to the concurrency limit, with no retries;
5. `map_result`, which refuses to call a result a pass unless it shows a
   verifying assertion that held;
6. a record beside the suite - never inside it.

**Nothing here writes to the approved artifact.** `test_case_versions` rows are
immutable once approved, and a case's canonical `status` stays `NOT_RUN` in the
artifact exactly as the schema says it must. An execution record is a separate
observation *about* a case, carrying the project, the suite version, the test
ID, the timestamps, the segments behind the steps that ran, the runner's own
diagnostics and the classification - so a reviewer can read what happened
without the signed-off suite having changed.
"""

from __future__ import annotations

import hashlib
import logging
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Self

import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.config import get_settings
from app.core.errors import AppError, NotFoundError
from app.execution.client import ExecutionClient, ExecutionUnavailable
from app.execution.configuration import (
    _NAVIGATION_ACTIONS,
    apply_base_url,
    resolve_settings,
)
from app.execution.contract import RUNNER_CONTRACT_VERSION, CaseResult
from app.execution.diagnosis import ControlEvidence, observed_controls
from app.execution.mapping import Verdict, blocked_verdict, map_result
from app.execution.target import resolve_target
from app.execution.url_safety import TargetPolicy, unsafe_reason
from app.models import Document as DocumentRow
from app.models import SourceSegment as SourceSegmentRow
from app.models.artifact import FlowVersion as FlowVersionRow
from app.models.enums import ProcessingRunStatus
from app.models.processing import ProcessingRun
from app.schemas.flow import Flow
from app.schemas.source import SourceSegment as SourceSegmentSchema
from app.testgen.approval_service import TestSuiteApprovalService
from app.testgen.phase2 import CaseOutcome, ConversionReport, ExportTier, convert_suite

__all__ = [
    "EXECUTION_STAGE",
    "ExecutionInProgress",
    "ExecutionRun",
    "ExecutionService",
    "NoEligibleTests",
]

#: The `input_summary["stage"]` marker, following `"test_generation"`. It is
#: how an execution run is told from a generation run on the same table.
EXECUTION_STAGE = "execution"

#: Namespace for the per-project advisory lock that makes a run exclusive.
#: A constant first key keeps execution's locks from colliding with any other
#: advisory lock this application might take.
_LOCK_NAMESPACE = 0x4558_4543  # "EXEC"


logger = logging.getLogger(__name__)


class NoEligibleTests(AppError):
    """The approved suite has nothing the requested tier may execute."""

    code = "no_eligible_tests"
    http_status = 422


class ExecutionInProgress(AppError):
    """This project is already being executed, so a second run is refused.

    409 rather than 422: the request is well-formed and will succeed once the
    run in flight finishes. Double-clicking "Run" must not dispatch every case
    twice - each case is a real browser performing real actions against an
    application, and some of those actions change its state.
    """

    code = "execution_in_progress"
    http_status = 409


@dataclass(frozen=True)
class CaseRecord:
    """One case's execution record: the verdict plus its provenance.

    Deliberately compact. The per-step diagnostics are summarised rather than
    stored whole - the execution service keeps the screenshots and network logs
    and serves them from its own evidence directory, and this record is what a
    reviewer reads here.
    """

    test_id: str
    status: str
    detail: str
    failure_classification: str | None = None
    qualification: str = ""
    verified_assertions: tuple[str, ...] = ()
    #: The segments behind the steps that were dispatched, from the conversion.
    source_refs: tuple[str, ...] = ()
    #: The runner's own per-step outcome, truncated to keep the record bounded.
    steps: tuple[dict[str, Any], ...] = ()
    evidence_dir: str = ""
    screenshots: tuple[str, ...] = ()
    dispatched: bool = True
    #: Whether the runner actually answered for this case. A dispatched case
    #: the runner returned nothing for is `False`, which is what makes a run
    #: `partial` instead of `completed` - the request succeeded and this case
    #: was still not judged.
    dispatched_result: bool = True
    #: Why it failed, in `app.execution.diagnosis`'s vocabulary. Kept beside
    #: the classification rather than folded into it: "whose problem is this"
    #: and "what exactly went wrong" are different questions, and a report that
    #: answers only the first sends a reviewer to read nine identical sentences.
    diagnosis: dict[str, Any] | None = None
    #: The runner's evidence URLs by name (R-R4); see `CaseResult`.
    evidence_links: tuple[tuple[str, str], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "test_id": self.test_id,
            "status": self.status,
            "detail": self.detail,
            "dispatched": self.dispatched,
            "source_refs": list(self.source_refs),
        }
        if self.dispatched:
            # Only meaningful for a case that was sent: "the runner did not
            # answer" is a different statement from "it was never asked".
            payload["answered"] = self.dispatched_result
        if self.failure_classification is not None:
            payload["failure_classification"] = self.failure_classification
        if self.qualification:
            payload["qualification"] = self.qualification
        if self.verified_assertions:
            payload["verified_assertions"] = list(self.verified_assertions)
        if self.diagnosis is not None:
            payload["diagnosis"] = dict(self.diagnosis)
        if self.steps:
            payload["steps"] = [dict(step) for step in self.steps]
        if self.evidence_dir:
            payload["evidence_dir"] = self.evidence_dir
        if self.screenshots:
            payload["screenshots"] = list(self.screenshots)
        if self.evidence_links:
            payload["evidence_links"] = dict(self.evidence_links)
        return payload


@dataclass(frozen=True)
class ExecutionRun:
    """One execution of one approved suite version."""

    run_id: uuid.UUID
    project_id: uuid.UUID
    suite_version_no: int
    flow_version_no: int
    tier: ExportTier
    started_at: datetime
    completed_at: datetime
    cases: tuple[CaseRecord, ...] = ()
    runner_contract_version: int = RUNNER_CONTRACT_VERSION
    #: Cases the conversion did not make eligible, by test ID and reason. Kept
    #: so the run accounts for the whole suite rather than only what it ran.
    not_eligible: tuple[CaseRecord, ...] = field(default_factory=tuple)
    #: The origin every dispatched case's URL was rewritten onto, when one was
    #: configured. Recorded because a result obtained against a different
    #: deployment from the one the suite cites must say so.
    base_url_override: str | None = None
    #: The operator's label for the environment. No behaviour depends on it.
    environment_label: str | None = None
    #: Who started the run: the authenticated actor, `None` with auth off.
    requested_by: str | None = None
    #: How the runner was reached: `http` or `local`. Part of the provenance of
    #: a result, not a setting the run chose.
    runner_mode: str = "http"
    #: The project-level target the conversion resolved, for the cases whose
    #: evidence recorded no URL of their own. Recorded for the same reason
    #: `base_url_override` is: a result obtained against a URL that came from
    #: the project record rather than from the suite's own evidence must say
    #: so, or a later reader cannot tell which application answered.
    target: dict[str, Any] | None = None
    #: Developer cases in the approved suite, which no browser run can contain.
    #: Counted here so the run accounts for the whole suite rather than
    #: silently omitting a third of it.
    developer_unsupported: tuple[str, ...] = field(default_factory=tuple)
    #: Why the run stopped before every case was sent, if it did (R-15/R-16):
    #: `"execution_unavailable"` or `"deadline"`.
    interrupted: str | None = None

    def counts(self) -> dict[str, int]:
        tally: dict[str, int] = {}
        for record in (*self.cases, *self.not_eligible):
            tally[record.status] = tally.get(record.status, 0) + 1
        return dict(sorted(tally.items()))

    @property
    def lifecycle(self) -> str:
        """What became of the run, from the records rather than from the HTTP.

        `completed` only when every dispatched case came back with a verdict.
        A case the runner answered nothing for leaves the run `partial`: the
        request succeeded, and part of the suite was still not judged. Neither
        word is ever chosen because a request was accepted.
        """
        if not self.cases:
            return "completed" if self.not_eligible else "empty"
        if self.interrupted is not None:
            return "partial"
        if any(not record.dispatched_result for record in self.cases):
            return "partial"
        return "completed"

    def summary(self) -> dict[str, Any]:
        """The run's `input_summary` payload, in the convention M5 established."""
        return {
            "stage": EXECUTION_STAGE,
            "lifecycle": self.lifecycle,
            "tier": self.tier.value,
            "suite_version_no": self.suite_version_no,
            "flow_version_no": self.flow_version_no,
            "runner_contract_version": self.runner_contract_version,
            "runner_mode": self.runner_mode,
            "base_url_override": self.base_url_override,
            "environment_label": self.environment_label,
            "requested_by": self.requested_by,
            "target": self.target,
            "developer_unsupported": list(self.developer_unsupported),
            "interrupted": self.interrupted,
            "dispatched": sum(1 for record in self.cases if record.dispatched),
            "not_eligible": len(self.not_eligible),
            "statuses": self.counts(),
            "results": [record.to_dict() for record in (*self.cases, *self.not_eligible)],
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": str(self.run_id),
            "project_id": str(self.project_id),
            "suite_version_no": self.suite_version_no,
            "flow_version_no": self.flow_version_no,
            "tier": self.tier.value,
            "lifecycle": self.lifecycle,
            "started_at": self.started_at.isoformat(),
            "completed_at": self.completed_at.isoformat(),
            "runner_contract_version": self.runner_contract_version,
            "runner_mode": self.runner_mode,
            "base_url_override": self.base_url_override,
            "environment_label": self.environment_label,
            "requested_by": self.requested_by,
            "target": self.target,
            "developer_unsupported": list(self.developer_unsupported),
            "interrupted": self.interrupted,
            "statuses": self.counts(),
            "results": [record.to_dict() for record in self.cases],
            "not_eligible": [record.to_dict() for record in self.not_eligible],
        }


class ExecutionService:
    """Executes an approved suite's eligible cases through the runner."""

    def __init__(
        self,
        client: ExecutionClient,
        *,
        approvals: TestSuiteApprovalService | None = None,
        target_policy: TargetPolicy | None = None,
        before_dispatch: Callable[[Session], None] | None = None,
        run_deadline_seconds: float | None = None,
    ) -> None:
        self._client = client
        #: Called once everything is read and before the first case is sent,
        #: so the caller can end the read transaction (R-16): a run takes
        #: minutes, and a transaction open that long holds a connection and a
        #: snapshot for nothing. The API passes `Session.commit`.
        self._before_dispatch = before_dispatch
        self._run_deadline_seconds = run_deadline_seconds
        self._approvals = approvals or TestSuiteApprovalService()
        if target_policy is None:
            from app.config import get_settings

            target_policy = TargetPolicy.from_settings(get_settings())
        self._target_policy = target_policy

    # --- the one public operation ------------------------------------------

    def execute_approved(
        self,
        session: Session,
        *,
        project_id: uuid.UUID,
        tier: ExportTier = ExportTier.EXECUTION_READY,
        base_url_override: str | None = None,
        environment_label: str | None = None,
        runner_mode: str = "http",
        requested_by: str | None = None,
    ) -> ExecutionRun:
        """Convert, filter, dispatch, map and record. Flushes; never commits.

        Raises `NotFoundError` when nothing is approved, `NoEligibleTests` when
        the tier has nothing to run, `ExecutionInProgress` when this project is
        already being executed, and `ExecutionUnavailable` when the service
        cannot be reached - none of which writes a result, because none of them
        learned anything about the application.

        `base_url_override` re-origins each dispatched case's URL, keeping the
        path the approved suite cites. It is applied to the *payload*, never to
        the conversion, so the artifact the export endpoint serves is unchanged
        - and it is recorded on the run, because a result obtained against a
        different deployment must say which one.
        """
        with self.project_lock(_engine_of(session), project_id):
            return self._execute_locked(
                session,
                project_id=project_id,
                tier=tier,
                base_url_override=base_url_override,
                environment_label=environment_label,
                runner_mode=runner_mode,
                requested_by=requested_by,
            )

    def _execute_locked(
        self,
        session: Session,
        *,
        project_id: uuid.UUID,
        tier: ExportTier,
        base_url_override: str | None,
        environment_label: str | None,
        runner_mode: str,
        requested_by: str | None,
    ) -> ExecutionRun:
        # The export's rule: a case runs only if the export would ship it.
        approved = self._approvals.approved_suite(
            session, project_id=project_id, require_live_flow=True
        )
        approved_id = approved.id
        flow = self._pinned_flow(session, approved)
        segments = self._segments(session, project_id)
        # Resolved here, at dispatch, from the database - never taken from a
        # readiness response the browser is holding. A target saved or cleared
        # since that screen loaded is the one this run must honour, which is
        # the whole reason both paths call the same resolver rather than one
        # passing its answer to the other.
        target = resolve_target(session, project_id=project_id)
        # The project's own authentication declaration, read from the database
        # at dispatch for the same reason the target is: a policy saved since
        # the readiness screen loaded is the one this run must honour.
        resolved = resolve_settings(session, project_id=project_id, settings=get_settings())
        policy_problems = resolved.authentication.problems()
        if policy_problems:
            # **Validated before the run starts, never during it.** A policy
            # naming a profile the project does not declare produces a
            # `NEEDS_AUTH` nobody can satisfy, and an operator reading it would
            # see a correct-looking classification rather than their own
            # mistake.
            raise ExecutionUnavailable(
                "this project's authentication declaration is not usable, so no run was "
                "started: " + "; ".join(policy_problems),
                details={"authentication": resolved.authentication.to_dict()},
            )
        report = convert_suite(
            approved.test_suite,
            flow,
            segments,
            fallback_target=target.fallback,
            policy=resolved.authentication,
        )

        eligible, withheld = self._split(report, tier)
        if not eligible:
            raise NoEligibleTests(
                "the approved suite has no case this tier may execute",
                details={
                    "project_id": str(project_id),
                    "suite_version_no": approved.version_no,
                    "tier": tier.value,
                    "withheld": len(withheld),
                    # Named here because "nothing is executable" and "nothing
                    # says where to execute it" are different problems with
                    # different fixes, and the second one is invisible without
                    # this.
                    "target": target.to_dict(),
                },
            )

        started_at = datetime.now(UTC)
        # **The last check before a browser is involved** (review R-03/R-05):
        # every start URL and navigation target of every case, after conversion
        # and after the base-URL rewrite, so no earlier stage can route around
        # it. A refused case is not dispatched and is recorded as blocked with
        # the reason - never dropped, never counted as an application failure.
        dispatchable: list[tuple[CaseOutcome, dict[str, Any]]] = []
        refused: list[CaseRecord] = []
        for outcome in eligible:
            payload = apply_base_url(outcome.case.to_dict(), base_url_override)
            reason = self._unsafe_target(payload)
            if reason is None:
                dispatchable.append((outcome, payload))
                continue
            refused.append(
                CaseRecord(
                    test_id=outcome.test_id,
                    status=blocked_verdict(outcome.test_id, "").status.value,
                    detail=f"not dispatched: unsafe target URL - {reason}",
                    failure_classification=None,
                    qualification="not dispatched",
                    source_refs=_case_refs(outcome),
                    dispatched=False,
                    dispatched_result=False,
                )
            )
        observed = observed_controls(segments)
        if self._before_dispatch is not None:
            self._before_dispatch(session)
        batch = (
            self._client.run_batch(
                [payload for _, payload in dispatchable],
                deadline_seconds=self._run_deadline_seconds,
            )
            if dispatchable
            else None
        )
        completed_at = datetime.now(UTC)
        results = batch.results if batch is not None else []
        if batch is not None and batch.error is not None and not results:
            # Nothing was learned about the application, so nothing is
            # recorded - the same contract as before partial results existed.
            raise batch.error

        # R-15: what ran is kept. Each case is paired with its answer by
        # position; an answer that names a different case is not taken as this
        # one's result (it is "no result", never a borrowed pass). A case whose
        # request failed was still sent - it may have acted on the application -
        # so it is recorded as dispatched without an answer; only a case the
        # batch never started is recorded as not dispatched.
        interrupted = batch.stopped_reason if batch is not None else None
        answers = batch.answers if batch is not None else ()
        failed = batch.failed if batch is not None else frozenset()
        answers = tuple(
            _own_answer(outcome, answers[index] if index < len(answers) else None)
            for index, (outcome, _) in enumerate(dispatchable)
        )
        records = tuple(
            self._record(outcome, answers[index], observed)
            if answers[index] is not None
            else _sent_unanswered(outcome)
            if index in failed
            else _not_started(outcome, interrupted)
            if interrupted is not None
            else self._record(outcome, None, observed)
            for index, (outcome, _) in enumerate(dispatchable)
        ) + tuple(refused)

        run = ExecutionRun(
            run_id=uuid.uuid4(),
            project_id=project_id,
            suite_version_no=approved.version_no,
            flow_version_no=approved.flow_version_no,
            tier=tier,
            started_at=started_at,
            completed_at=completed_at,
            cases=records,
            not_eligible=withheld,
            base_url_override=base_url_override,
            environment_label=environment_label,
            runner_mode=runner_mode,
            requested_by=requested_by,
            target=target.to_dict(),
            developer_unsupported=tuple(case.test_id for case in approved.test_suite.developer),
            interrupted=interrupted,
        )
        self._persist(session, run, approved_version_id=approved_id)
        return run

    def _unsafe_target(self, payload: Mapping[str, Any]) -> str | None:
        """Why this case must not be sent to a browser, or `None`."""
        urls: list[str] = []
        if isinstance(payload.get("url"), str):
            urls.append(payload["url"])
        for step in payload.get("steps") or []:
            if not isinstance(step, Mapping):
                continue
            action = str(step.get("action", "")).strip().lower()
            value = step.get("value")
            if action in _NAVIGATION_ACTIONS and isinstance(value, str) and _is_absolute(value):
                urls.append(value)
        for url in urls:
            reason = unsafe_reason(url, self._target_policy)
            if reason is not None:
                return reason
        return None

    # --- one run at a time, per project -------------------------------------

    @staticmethod
    def project_lock(engine: sa.Engine, project_id: uuid.UUID) -> _ProjectLock:
        """This project's execution lock, held for a `with` block (R-16).

        A Postgres **session-level** advisory lock on a connection of its own,
        not a transaction-scoped one on the request's session: the run must not
        keep a transaction open while browsers run for minutes, and the lock
        must survive the commit that ends the read phase. It still needs no row,
        and a crash still releases it - the connection goes with the process.

        Keyed on 64 bits of the project id rather than 32, so two projects
        practically never share a lock. Non-blocking: a second request gets
        `ExecutionInProgress` at once.
        """
        return _ProjectLock(engine, project_id)

    @staticmethod
    def active_run(session: Session, *, project_id: uuid.UUID) -> dict[str, Any] | None:
        """Whether a run of this project is dispatching right now.

        **Reads `pg_locks` rather than trying to take the lock.** Taking it
        would be the obvious way to ask, and it is wrong: the probe would hold
        the lock for the rest of its own transaction, so a readiness request
        and a `POST /tests/execute` arriving together would make the run be
        refused 409 by the page that was only asking whether it could run.

        A single-bigint advisory lock - the form `_ProjectLock` takes - stores
        the key's high 32 bits in `classid`, its low 32 bits in `objid`, and
        `objsubid = 1` (the two-int form uses 2). Granted locks only: a waiter
        is not a run.
        """
        held = session.execute(
            sa.text(
                "SELECT 1 FROM pg_locks "
                "WHERE locktype = 'advisory' AND granted "
                "AND classid = :high AND objid = :low AND objsubid = 1 "
                "LIMIT 1"
            ),
            {
                # The bigint form stores the key's high and low 32 bits in
                # `classid` and `objid`, both unsigned.
                "high": (_lock_key(project_id) % (2**64)) >> 32,
                "low": _lock_key(project_id) % (2**32),
            },
        ).scalar()
        if held is None:
            return None
        return {
            "project_id": str(project_id),
            "detail": "an execution run of this project is dispatching now",
        }

    # --- eligibility --------------------------------------------------------

    @staticmethod
    def _split(
        report: ConversionReport, tier: ExportTier
    ) -> tuple[list[CaseOutcome], tuple[CaseRecord, ...]]:
        """`(dispatchable, withheld)`, decided by the conversion and nothing else.

        `CaseOutcome.dispatchable_in` is the predicate: the export tier the
        operator chose **and** an execution-readiness status that does not
        block. A case with a blocking problem has no export tier at all, and a
        case the gate classified `NEEDS_AUTH`, `NEEDS_LOCATOR`, `NEEDS_DATA` or
        `UNSUPPORTED` is refused even when its conversion verdict would have
        exported it - which is the enforcement that was missing. Before this,
        the gate's status was computed, shown on the readiness screen, and then
        not consulted by the component whose decision it describes, so a case
        needing a sign-in could be dispatched and run signed out.
        """
        eligible: list[CaseOutcome] = []
        withheld: list[CaseRecord] = []
        for outcome in report.outcomes:
            if outcome.case is not None and outcome.dispatchable_in(tier):
                eligible.append(outcome)
                continue
            withheld.append(
                CaseRecord(
                    test_id=outcome.test_id,
                    status=blocked_verdict(outcome.test_id, "").status.value,
                    detail=_withheld_reason(outcome, tier),
                    failure_classification=None,
                    qualification="not dispatched",
                    source_refs=_case_refs(outcome),
                    dispatched=False,
                    dispatched_result=False,
                )
            )
        return eligible, tuple(withheld)

    # --- recording ----------------------------------------------------------

    @staticmethod
    def _record(
        outcome: CaseOutcome,
        result: CaseResult | None,
        observed: Mapping[tuple[str, str], ControlEvidence] | None = None,
    ) -> CaseRecord:
        """One dispatched case's record, from the runner's answer.

        `observed` is the capture's own record of where each control was seen,
        which is what lets a locator miss be reported as "recorded on another
        screen" rather than as nine copies of "no element matches".
        """
        if result is None:
            verdict = blocked_verdict(
                outcome.test_id,
                "the execution service returned no result for this case",
            )
            return CaseRecord(
                test_id=outcome.test_id,
                status=verdict.status.value,
                detail=verdict.detail,
                failure_classification=(
                    verdict.classification.value if verdict.classification else None
                ),
                qualification=verdict.qualification,
                source_refs=_case_refs(outcome),
                dispatched_result=False,
            )

        verdict: Verdict = map_result(
            result,
            dispatched=outcome.case.to_dict() if outcome.case else None,
            canonical=outcome.canonical,
            observed=observed,
        )
        return CaseRecord(
            test_id=outcome.test_id,
            status=verdict.status.value,
            detail=verdict.detail,
            failure_classification=(
                verdict.classification.value if verdict.classification else None
            ),
            qualification=verdict.qualification,
            verified_assertions=verdict.verified,
            source_refs=_case_refs(outcome),
            diagnosis=verdict.diagnosis.to_dict() if verdict.diagnosis else None,
            steps=tuple(step.to_dict() for step in result.steps[:_MAX_RECORDED_STEPS]),
            evidence_dir=result.evidence_dir,
            screenshots=result.screenshots[:_MAX_RECORDED_SCREENSHOTS],
            evidence_links=result.evidence_links,
        )

    @staticmethod
    def _persist(session: Session, run: ExecutionRun, *, approved_version_id: uuid.UUID) -> None:
        """The run, as a `processing_runs` row.

        The table's own purpose: one row per stage run, with the project, the
        status, the timestamps, the artifact version it worked on and a summary
        of what it did. `test_case_version_id` pins the approved suite, so a
        later suite version's runs are separate rows and a reader can never
        confuse the two.
        """
        session.add(
            ProcessingRun(
                id=run.run_id,
                project_id=run.project_id,
                status=ProcessingRunStatus.SUCCEEDED,
                test_case_version_id=approved_version_id,
                input_summary=run.summary(),
                started_at=run.started_at,
                completed_at=run.completed_at,
            )
        )
        session.flush()

    # --- reads --------------------------------------------------------------

    @staticmethod
    def runs_for(
        session: Session,
        *,
        project_id: uuid.UUID,
        suite_version_no: int | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Execution runs of this project, newest first.

        Filtered on the stage marker, so a generation run on the same table is
        not reported as an execution. `suite_version_no` narrows it further,
        which is what keeps one suite version's results out of another's. Both
        filters run in SQL, so `limit`/`offset` page the filtered list (R-R1);
        `count_of(session, runs_query(...))` gives its full size.

        Ordered by `started_at` - when the run actually began - rather than by
        `created_at`. `created_at` defaults to `now()`, which Postgres fixes per
        *transaction*, so two runs recorded in one transaction share it and
        "newest" becomes a coin toss. `started_at` is taken from the clock when
        dispatch began, so it orders two runs a second apart correctly.
        """
        ordering = sa.func.coalesce(ProcessingRun.started_at, ProcessingRun.created_at)
        query = (
            ExecutionService.runs_query(project_id, suite_version_no)
            .order_by(ordering.desc(), ProcessingRun.created_at.desc(), ProcessingRun.id)
            .offset(offset)
        )
        if limit is not None:
            query = query.limit(limit)
        return [
            {
                "run_id": str(row.id),
                "project_id": str(row.project_id),
                "started_at": row.started_at.isoformat() if row.started_at else None,
                "completed_at": row.completed_at.isoformat() if row.completed_at else None,
                **{
                    key: value for key, value in (row.input_summary or {}).items() if key != "stage"
                },
            }
            for row in session.execute(query).scalars()
        ]

    @staticmethod
    def runs_query(project_id: uuid.UUID, suite_version_no: int | None = None) -> sa.Select:
        """This project's execution runs, unordered - for `runs_for` and counts."""
        query = sa.select(ProcessingRun).where(
            ProcessingRun.project_id == project_id,
            ProcessingRun.input_summary["stage"].astext == EXECUTION_STAGE,
        )
        if suite_version_no is not None:
            query = query.where(
                ProcessingRun.input_summary["suite_version_no"].astext == str(suite_version_no)
            )
        return query

    @staticmethod
    def run_detail(session: Session, *, project_id: uuid.UUID, run_id: uuid.UUID) -> dict[str, Any]:
        """One recorded run, by ID, scoped to its project.

        Project-scoped on purpose: a run ID from another project is reported as
        missing rather than returned across the boundary, which is the same rule
        `get_version` applies to a suite version. The stage marker is checked
        too, so a generation run's ID cannot be read back as an execution.

        This is what makes a result survive a refresh: the Execution and
        Developer Report screens re-read the run they were showing instead of
        holding it in the browser.
        """
        row = session.get(ProcessingRun, run_id)
        summary = (row.input_summary or {}) if row is not None else {}
        if row is None or row.project_id != project_id or summary.get("stage") != EXECUTION_STAGE:
            raise NotFoundError(
                f"project {project_id} has no execution run {run_id}",
                details={"project_id": str(project_id), "run_id": str(run_id)},
            )
        return {
            "run_id": str(row.id),
            "project_id": str(row.project_id),
            "started_at": row.started_at.isoformat() if row.started_at else None,
            "completed_at": row.completed_at.isoformat() if row.completed_at else None,
            **{key: value for key, value in summary.items() if key != "stage"},
        }

    # --- loading ------------------------------------------------------------

    @staticmethod
    def _pinned_flow(session: Session, approved: Any) -> Flow:
        """The flow version the approved suite was generated against.

        The pinned one, never the project's current flow: a case's `screen_id`
        names a screen of the flow it was written for. The same rule the Phase 2
        export applies, for the same reason.
        """
        row = session.get(FlowVersionRow, approved.flow_version_id)
        if row is None:  # pragma: no cover - the pin is a foreign key
            raise NotFoundError(
                "the flow version this suite was generated against is missing",
                details={"flow_version_id": str(approved.flow_version_id)},
            )
        return Flow.model_validate(row.artifact)

    @staticmethod
    def _segments(session: Session, project_id: uuid.UUID) -> list[SourceSegmentSchema]:
        """Every segment of the project, in catalogue order."""
        rows = session.execute(
            sa.select(SourceSegmentRow)
            .join(DocumentRow, DocumentRow.id == SourceSegmentRow.document_id)
            .where(DocumentRow.project_id == project_id)
            .order_by(DocumentRow.created_at, SourceSegmentRow.ordinal)
        ).scalars()
        return [
            SourceSegmentSchema.model_validate(
                {
                    "segment_id": row.segment_id,
                    "text": row.text,
                    "source_type": row.source_type.value,
                    "page": row.page,
                    "start_time": row.start_time,
                    "end_time": row.end_time,
                    "ordinal": row.ordinal,
                    "metadata": row.metadata_,
                }
            )
            for row in rows
        ]


#: Bounds on what one record keeps, so a long case cannot make the run summary
#: unbounded. The execution service holds the full evidence either way.
_MAX_RECORDED_STEPS = 40
_MAX_RECORDED_SCREENSHOTS = 12


def _case_refs(outcome: CaseOutcome) -> tuple[str, ...]:
    """Every segment behind this case's steps, assertions and URL.

    Provenance travels with the result: a reviewer reading "this failed" can
    get to the recorded observations the steps were built from.
    """
    if outcome.case is None:
        return ()
    refs: list[str] = list(outcome.case.url_source_refs)
    for step in outcome.case.steps:
        refs.extend(step.source_refs)
    for expectation in outcome.case.expected:
        refs.extend(expectation.source_refs)
    seen: dict[str, None] = {}
    for ref in refs:
        seen.setdefault(ref, None)
    return tuple(seen)


def _gate_reason(outcome: CaseOutcome) -> str:
    """Why the gate refused to dispatch this case, in the gate's own words."""
    status = outcome.gate_status
    reasons = list(outcome.gate.reasons) if outcome.gate is not None else []
    first = reasons[0] if reasons else "no reason was recorded"
    return f"execution readiness is {status.value}: {first}"


def _withheld_reason(outcome: CaseOutcome, tier: ExportTier) -> str:
    """Why a case was not dispatched, in the conversion's own words."""
    if outcome.case is None:
        blocking = [problem for problem in outcome.problems if problem.blocks_execution]
        kinds = ", ".join(sorted({problem.kind.value for problem in blocking})) or "none"
        return (
            f"the conversion produced no runner case for this test "
            f"(readiness {outcome.readiness.value}; blocking: {kinds})"
        )
    if outcome.gate_status.blocks_dispatch:
        # **The gate refused it, and that is a different sentence.** A case
        # whose readiness is outside the tier was simply not asked for; one the
        # gate blocks was asked for and cannot run, and telling an operator the
        # tier was wrong would send them to change the wrong setting.
        return _gate_reason(outcome)
    return (
        f"readiness {outcome.readiness.value} is outside the {tier.value} tier, "
        "so this case was not executed"
    )


def _is_absolute(value: str) -> bool:
    """A URL with a scheme or a host. A relative path ("/checkout") is resolved
    by the runner against the page it is on, whose origin was already checked."""
    text = value.strip()
    if text.startswith("//"):
        return True
    head = text.split("/", 1)[0]
    return ":" in head and not head.startswith(("?", "#"))


def _lock_key(project_id: uuid.UUID) -> int:
    """A project's advisory-lock key: a signed 64-bit int (R-16).

    Hashed with the "EXEC" namespace so an execution lock cannot share a key
    with any other advisory lock this application takes.
    """
    digest = hashlib.sha256(_LOCK_NAMESPACE.to_bytes(4, "big") + project_id.bytes).digest()
    return int.from_bytes(digest[:8], "big", signed=True)


def _engine_of(session: Session) -> sa.Engine:
    bind = session.get_bind()
    return bind if isinstance(bind, sa.Engine) else bind.engine


class _ProjectLock:
    """The context manager behind `ExecutionService.project_lock`."""

    def __init__(self, engine: sa.Engine, project_id: uuid.UUID) -> None:
        self._engine = engine
        self._project_id = project_id
        self.connection: sa.Connection | None = None

    def __enter__(self) -> Self:
        connection = self._engine.connect().execution_options(isolation_level="AUTOCOMMIT")
        try:
            acquired = connection.execute(
                sa.select(sa.func.pg_try_advisory_lock(_lock_key(self._project_id)))
            ).scalar()
        except BaseException:
            connection.close()
            raise
        if not acquired:
            connection.close()
            raise ExecutionInProgress(
                "an execution run of this project is already in progress",
                details={"project_id": str(self._project_id)},
            )
        self.connection = connection
        return self

    def __exit__(self, *exc: object) -> None:
        connection, self.connection = self.connection, None
        if connection is None:
            return
        released = False
        try:
            if not connection.invalidated:
                released = bool(
                    connection.execute(
                        sa.select(sa.func.pg_advisory_unlock(_lock_key(self._project_id)))
                    ).scalar()
                )
        except sa.exc.SQLAlchemyError:
            # The run's outcome is already recorded; failing it now would
            # misreport it. The connection is discarded below instead.
            logger.warning(
                "advisory unlock failed for project %s; discarding the connection",
                self._project_id,
                exc_info=True,
            )
        finally:
            # A session-level lock lives as long as the database session, and
            # `close()` only returns the connection to the pool - with the lock
            # still held, for whichever request checks it out next (locks are
            # reentrant, so that request would also slip past the exclusion).
            # Unless the unlock verifiably succeeded, discard the connection:
            # invalidating closes the session, which is what releases the lock.
            # Also covers a cancellation arriving mid-unlock.
            if not released and not connection.invalidated:
                connection.invalidate()
            connection.close()


def _own_answer(outcome: CaseOutcome, answer: CaseResult | None) -> CaseResult | None:
    """The answer at this case's position, unless it names another case."""
    if answer is None or not answer.test_id or answer.test_id == outcome.test_id:
        return answer
    return None


def _sent_unanswered(outcome: CaseOutcome) -> CaseRecord:
    """A case that was sent, but whose request failed before an answer came back.

    Dispatched, because the runner may have started it and acted on the
    application; unanswered, because nothing about the outcome is known.
    """
    verdict = blocked_verdict(
        outcome.test_id,
        "sent, but the execution service failed before answering; "
        "the case may have run - check the application before re-running it",
    )
    return CaseRecord(
        test_id=outcome.test_id,
        status=verdict.status.value,
        detail=verdict.detail,
        failure_classification=(verdict.classification.value if verdict.classification else None),
        qualification=verdict.qualification,
        source_refs=_case_refs(outcome),
        dispatched=True,
        dispatched_result=False,
    )


def _not_started(outcome: CaseOutcome, reason: str) -> CaseRecord:
    """A case the run stopped before sending (R-15, R-16)."""
    why = {
        "execution_unavailable": "execution service unavailable mid-run",
        "deadline": "the run deadline was reached",
    }.get(reason, reason)
    return CaseRecord(
        test_id=outcome.test_id,
        status=blocked_verdict(outcome.test_id, "").status.value,
        detail=f"not dispatched: {why}",
        failure_classification=None,
        qualification="not dispatched",
        source_refs=_case_refs(outcome),
        dispatched=False,
        dispatched_result=False,
    )
