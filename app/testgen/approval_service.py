"""Test-suite approval service (M6).

The human approval checkpoint for a test suite::

    TestSuiteApprovalRequest -> current TestCaseVersion -> row in approval_records

The counterpart of `app.flow.approval_service.FlowApprovalService`, on the same
terms and against the same table: `approval_records` has been polymorphic since
M1 (`artifact_type` plus a bare `artifact_version_id`, because no single
foreign key can point at two tables), and `ArtifactType.TEST_CASES` has existed
unused since then. This is its first writer. No migration is involved.

**Nothing about the suite changes.** An approval is a decision *about* an
artifact, not a new artifact: no `TestCaseVersion` is written, no version is
promoted or demoted, no `ProcessingRun` or `LLMCall` is recorded, and the
approved version's `artifact` is never touched. `test_case_versions` stays
append-only and immutable exactly as M5 left it — the only row this service
writes is the audit row.

**No model is involved.** Approval is a human decision recorded verbatim; this
module imports no provider, no prompt and no vendor SDK.

**What is checked, in order.** The project must exist; `version_no` must name a
version *of that project* (`NotFoundError` -> 404); that version must still be
current (`VersionConflictError` -> 409), so a reviewer never records a verdict
on an artifact that has since been superseded; and — for `approved` only — the
stored artifact must still be fit to export.

**What "fit to export" means, and why it is stricter than editing.** Approving
is the assertion that downstream may consume this suite, so approval is where
the generation-grade bars are re-applied:

* the artifact must read back through `app.schemas.TestSuite` — a corrupt one
  fails loudly here rather than being rubber-stamped;
* it must carry **both** kinds of case, and at least one of each, because a
  suite missing its developer section is not the deliverable;
* every `screen_id` must name a screen of the flow the suite is **pinned** to
  (`app.testgen.flow_pin`), never of whatever flow is approved now;
* it must satisfy traceability, run at the version's own origin so a
  human-edited suite keeps the M4 exemptions (an unsourced case a reviewer
  wrote is their prerogative) while an AI-generated one is held to the full
  rules;
* it must pass the M5.2 deterministic quality gate (`app.testgen.quality`) —
  no case claiming data it does not supply, no unreproducible precondition, no
  unasserted expected result, no assertion against an undefined value.

`app.testgen.review` deliberately applies neither the quality gate nor the
per-screen size limits to an *edit*: a reviewer must be able to save work in
progress. Approval is where that debt is settled, which is also why the editing
bar being lower costs nothing — an unusable suite simply cannot be approved,
and therefore cannot be exported.

The per-screen **minimum** is deliberately *not* re-applied at approval. It
bounds what one generation must produce; a reviewer who deliberately deletes a
redundant case must not be blocked from approving the result, and the count is
visible in the response summary either way.

`rejected` and `changes_requested` skip every one of those gates and do not
even require the artifact to parse: a reviewer must be able to reject a suite
*because* it is wrong, and an artifact that no longer reads back as a
`TestSuite` is precisely the kind of thing worth rejecting. Such a verdict is
recorded with the artifact's counts reported as zero rather than being
impossible to file.

**Repeated approvals.** `approval_records` is an append-only audit log — the
migration installs a trigger forbidding UPDATE and DELETE — and carries no
uniqueness constraint. Approving the same version twice appends a second row
rather than replacing or de-duplicating the first. No duplicate-handling
semantics are invented here.

**Transactions.** Flushes, never commits: the caller owns the transaction, so a
refused approval leaves nothing behind.
"""

import uuid
from typing import Any

import sqlalchemy as sa
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.core.errors import (
    NotFoundError,
    TestSuiteQualityError,
    TestSuiteValidationError,
    VersionConflictError,
)
from app.flow.schemas import ApprovalRecordSummary, ReviewAction
from app.flow.scope import require_project
from app.models.approval import ApprovalRecord
from app.models.artifact import TestCaseVersion
from app.models.enums import ApprovalAction, ArtifactType
from app.models.project import Project
from app.review_status import refresh_project_status
from app.schemas.testing import TestSuite
from app.testgen.flow_pin import PinnedFlow, pinned_flow, suite_citable_ids
from app.testgen.quality import check_quality, problem_lines
from app.testgen.review import validate_screen_ids
from app.testgen.schemas import (
    ApprovedTestSuiteDetail,
    TestSuiteApprovalRequest,
    TestSuiteApprovalResponse,
)
from app.testgen.traceability import Origin, validate_traceability
from app.testgen.versioning import require_current_version, version_summary

#: How many problem lines reach an error payload, matching
#: `app.testgen.service.STORED_PROBLEM_LIMIT`: these details are returned to a
#: client and a suite can fail many ways at once.
STORED_PROBLEM_LIMIT = 50


def _parsed_or_none(artifact: dict[str, Any]) -> TestSuite | None:
    """The stored artifact, or `None` when it no longer reads back as a suite.

    Used only where an unreadable artifact must not block the operation —
    recording a rejection of it. Every path that endorses or returns an
    artifact calls `TestSuite.model_validate` directly, so corruption fails
    loudly there instead.
    """
    try:
        return TestSuite.model_validate(artifact)
    except ValidationError:
        return None


def _approval_summary(record: ApprovalRecord, version_no: int) -> ApprovalRecordSummary:
    """ORM row -> the wire contract.

    `approval_records` stores only the version's UUID, so `version_no` is
    supplied by the caller, which has already resolved the row.
    """
    return ApprovalRecordSummary(
        id=record.id,
        artifact_version_id=record.artifact_version_id,
        action=ReviewAction(record.action.value),
        actor=record.actor,
        comment=record.comment,
        created_at=record.created_at,
        version_no=version_no,
    )


def _require_both_kinds(suite: TestSuite) -> None:
    """Both sections, non-empty. The deliverable is QA *and* developer cases.

    `TestSuite` itself asks only that one of the two be filled, because that is
    right for a half-finished edit. Approval is the assertion that the suite is
    complete, so it is the right place to insist on both — the same rule
    `TestGenerationService._check_against_flow` applies to generated output.
    """
    missing = [
        kind for kind, cases in (("qa", suite.qa), ("developer", suite.developer)) if not cases
    ]
    if not missing:
        return
    problems = [
        f"the suite carries no {kind} test cases; both kinds are required for approval"
        for kind in missing
    ]
    raise TestSuiteValidationError(
        "test suite cannot be approved: it is missing a whole kind of case",
        details={
            "missing_case_kinds": missing,
            "problem_count": len(problems),
            "problems": problems,
        },
        problems=problems,
    )


def _require_quality(suite: TestSuite) -> None:
    """The M5.2 gate, re-applied to whatever a human is about to sign off.

    Generation refuses to persist an unexecutable suite; approval refuses to
    endorse one, whoever wrote it. The checks are the same code, so a reviewer
    cannot approve past a bar the generator was held to — and nothing is
    trimmed or rewritten to get there.
    """
    problems = check_quality(suite)
    if not problems:
        return

    lines = problem_lines(problems)
    kinds: dict[str, int] = {}
    for problem in problems:
        kinds[problem.kind] = kinds.get(problem.kind, 0) + 1
    raise TestSuiteQualityError(
        "test suite cannot be approved: it is not executable as written",
        details={
            "problem_count": len(problems),
            "problem_kinds": dict(sorted(kinds.items())),
            "affected_test_ids": sorted({problem.test_id for problem in problems}),
            "quality_problems": [p.to_dict() for p in problems[:STORED_PROBLEM_LIMIT]],
            "problems": lines[:STORED_PROBLEM_LIMIT],
            "problems_truncated": len(problems) > STORED_PROBLEM_LIMIT,
        },
        problems=lines,
    )


def _require_current_flow_approval(
    session: Session, *, project_id: uuid.UUID, pin: PinnedFlow, purpose: str = "approved"
) -> None:
    """A suite is approved only while the flow it was written from still is.

    Review item R-20: once the flow was edited and re-approved, or its approval
    withdrawn, a suite generated from the old flow could still be approved and
    exported - tests for screens and rules the reviewer had since replaced.
    """
    from app.flow.approval_service import FlowApprovalService

    try:
        approved = FlowApprovalService().approved_flow(session, project_id=project_id)
    except NotFoundError as exc:
        raise VersionConflictError(
            f"test suite cannot be {purpose}: its project has no approved flow now",
            details={"flow_version_no": pin.version_no, "reason": exc.message},
        ) from exc
    if approved.id != pin.version_id:
        raise VersionConflictError(
            f"test suite cannot be {purpose}: it was generated from flow version "
            f"{pin.version_no}, and version {approved.version_no} is the approved flow "
            "now. Generate the tests again from the approved flow.",
            details={
                "flow_version_no": pin.version_no,
                "approved_flow_version_no": approved.version_no,
            },
        )


class TestSuiteApprovalService:
    """Records a reviewer's verdict on one exact `TestCaseVersion`.

    Stateless and provider-free, so it is constructed with no arguments and
    needs no API key, no settings and no network.
    """

    # Not a pytest test class, despite the name.
    __test__ = False

    def submit_approval(
        self,
        session: Session,
        *,
        project_id: uuid.UUID,
        request: TestSuiteApprovalRequest,
    ) -> TestSuiteApprovalResponse:
        """Record one approval action against the project's current test suite.

        Flushes but never commits. Raises `NotFoundError` (unknown project or
        version), `VersionConflictError` (the version is no longer current),
        `TestSuiteValidationError` (missing a kind of case, or a `screen_id`
        the pinned flow does not declare), `TraceabilityError` or
        `TestSuiteQualityError`. Approving an artifact that no longer parses
        raises too. Nothing is written in any of those cases.

        Rejecting or requesting changes never depends on the artifact being
        readable, or on any of those gates — see the module docstring.
        """
        require_project(session, project_id)
        # R-20: the same project-row lock `append_version` takes, so an
        # approval and a concurrent edit serialise: the version checked as
        # current here cannot be superseded before the verdict is written.
        session.execute(sa.select(Project.id).where(Project.id == project_id).with_for_update())
        version = require_current_version(session, project_id, request.version_no)

        pin: PinnedFlow | None
        if request.action is ReviewAction.APPROVED:
            suite = TestSuite.model_validate(version.artifact)
            pin = pinned_flow(session, project_id=project_id, version=version)

            _require_current_flow_approval(session, project_id=project_id, pin=pin)
            _require_both_kinds(suite)
            validate_screen_ids(suite, flow=pin.flow)
            validate_traceability(
                suite,
                # R-17: the generation catalogue, not every project segment.
                suite_citable_ids(session, project_id=project_id, version=version),
                origin=Origin(version.origin.value),
            )
            _require_quality(suite)
        else:
            # A verdict that endorses nothing stays recordable whatever state
            # the artifact — or its lineage — is in.
            suite = _parsed_or_none(version.artifact)
            pin = self._pin_or_none(session, project_id=project_id, version=version)

        record = ApprovalRecord(
            project_id=project_id,
            artifact_type=ArtifactType.TEST_CASES,
            artifact_version_id=version.id,
            action=ApprovalAction(request.action.value),
            actor=request.actor,
            comment=request.comment,
            # The statement's own clock, not the transaction's `now()`: two
            # verdicts recorded in one transaction must still order, because a
            # later rejection is what withdraws an approval.
            created_at=sa.func.clock_timestamp(),
        )
        session.add(record)
        session.flush()
        # The verdict is visible now, so the status is derived from it.
        refresh_project_status(session, project_id)
        session.flush()
        session.refresh(record)

        return TestSuiteApprovalResponse(
            approval=_approval_summary(record, version.version_no),
            test_suite_version=version_summary(version, suite),
            flow_version_id=pin.version_id if pin else None,
            flow_version_no=pin.version_no if pin else None,
        )

    @staticmethod
    def _pin_or_none(
        session: Session, *, project_id: uuid.UUID, version: TestCaseVersion
    ) -> PinnedFlow | None:
        """The pinned flow, or `None` when the lineage cannot be resolved.

        Only for the verdicts that endorse nothing: a suite whose generation
        run is missing is exactly the sort of thing a reviewer should be able
        to reject, so a broken pin must not make the rejection impossible.
        """
        try:
            return pinned_flow(session, project_id=project_id, version=version)
        except NotFoundError:
            return None

    def approved_suite(
        self, session: Session, *, project_id: uuid.UUID, require_live_flow: bool = False
    ) -> ApprovedTestSuiteDetail:
        """The test suite this project has approved, with the approval that pinned it.

        Deliberately not "the current version": a project may have been edited
        or regenerated since, and what the exporter ships is the artifact a
        human signed off, not whatever is newest. That distinction is the whole
        reason this method exists rather than the exporter reading
        `current_version`.

        The latest approval wins. `created_at` defaults to `now()`, which
        Postgres fixes per transaction, so ties are broken by the approved
        version's `version_no` to keep the answer deterministic.

        Raises `NotFoundError` when the project has approved no suite — which
        is what the export endpoint turns into an actionable 404 rather than an
        empty workbook.
        """
        require_project(session, project_id)

        row = session.execute(
            sa.select(ApprovalRecord, TestCaseVersion)
            .join(TestCaseVersion, TestCaseVersion.id == ApprovalRecord.artifact_version_id)
            .where(
                ApprovalRecord.project_id == project_id,
                ApprovalRecord.artifact_type == ArtifactType.TEST_CASES,
                ApprovalRecord.action == ApprovalAction.APPROVED,
            )
            .order_by(ApprovalRecord.created_at.desc(), TestCaseVersion.version_no.desc())
            .limit(1)
        ).first()

        if row is None:
            raise NotFoundError(
                f"project {project_id} has no approved test suite; approve a version "
                "before exporting"
            )

        record, version = row
        # R-20: a later rejection or change request on the same version
        # withdraws its approval, as it does for a flow.
        withdrawn = session.execute(
            sa.select(ApprovalRecord.id)
            .where(
                ApprovalRecord.project_id == project_id,
                ApprovalRecord.artifact_type == ArtifactType.TEST_CASES,
                ApprovalRecord.artifact_version_id == version.id,
                ApprovalRecord.action != ApprovalAction.APPROVED,
                ApprovalRecord.created_at > record.created_at,
            )
            .limit(1)
        ).first()
        if withdrawn is not None:
            raise NotFoundError(
                f"project {project_id} has no approved test suite: the approval of "
                f"version {version.version_no} was withdrawn by a later review"
            )
        suite = TestSuite.model_validate(version.artifact)
        pin = pinned_flow(session, project_id=project_id, version=version)
        if require_live_flow:
            # R-20: what ships must still rest on the flow a reviewer approves
            # now - not on one since edited and re-approved, or withdrawn.
            _require_current_flow_approval(
                session, project_id=project_id, pin=pin, purpose="exported"
            )
        return ApprovedTestSuiteDetail(
            **version_summary(version, suite).model_dump(),
            test_suite=suite,
            approval=_approval_summary(record, version.version_no),
            flow_version_id=pin.version_id,
            flow_version_no=pin.version_no,
        )
