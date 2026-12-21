"""Flow approval service (M4).

The human approval checkpoint::

    ApprovalRequest -> current FlowVersion -> row in approval_records

**Nothing about the flow changes.** An approval is a decision *about* an
artifact, not a new artifact: no `FlowVersion` is written, no version is
promoted or demoted, no `ProcessingRun` or `LLMCall` is recorded, and the
approved version's `artifact` is never touched. `flow_versions` stays append-
only and immutable exactly as M3 left it — the only row this service writes is
the audit row.

**No model is involved.** Approval is a human decision recorded verbatim; this
module imports no provider, no prompt and no vendor SDK.

**What is checked, in order.** The project must exist; `version_no` must name a
version *of that project* (`NotFoundError`, mapped to 404); that version must
still be current (`VersionConflictError`, mapped to 409), so a reviewer never
records a verdict on an artifact that has since been superseded; and — for
`approved` only — the stored artifact must still satisfy the traceability
contract (`TraceabilityError`, mapped to 422).

That last gate matters because approval is what M5 will consume: approving is
not allowed to be the way an untraceable flow enters the pipeline. It reuses
M3's `validate_traceability` against the version's own origin, so a
human-edited version keeps the M4 exemptions (unsourced items are a human's
prerogative) while an AI-generated one is held to the full rules.

`rejected` and `changes_requested` deliberately skip that gate, and do not even
require the artifact to parse: a reviewer must be able to reject a flow
*because* it is wrong, and an artifact that no longer reads back as a `Flow` is
precisely the kind of thing worth rejecting. Such a verdict is recorded with
the artifact's counts reported as zero rather than being impossible to file.
Only `approved` asserts anything about the artifact, so only `approved`
demands that it be readable. They are recorded as audit
events and, per the schema, neither un-approves anything.

**Repeated approvals.** `approval_records` is an append-only audit log — the
migration installs a trigger forbidding UPDATE and DELETE — and carries no
uniqueness constraint. Approving the same version twice therefore appends a
second row rather than replacing, rejecting or de-duplicating the first. No
duplicate-handling semantics are invented here.

**Transactions.** Like every service here, it flushes and never commits: the
caller owns the transaction, so a refused approval leaves nothing behind.
"""

import uuid
from typing import Any

import sqlalchemy as sa
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.core.errors import NotFoundError
from app.flow.schemas import (
    ApprovalRecordSummary,
    ApprovalRequest,
    ApprovalResponse,
    ApprovedFlowDetail,
    ReviewAction,
)
from app.flow.scope import (
    allowed_segment_ids,
    project_evidence,
    require_complete,
    require_project,
)
from app.flow.traceability import Origin, validate_traceability
from app.flow.versioning import require_current_version, version_summary
from app.models.approval import ApprovalRecord
from app.models.artifact import FlowVersion
from app.models.enums import ApprovalAction, ArtifactType
from app.models.project import Project
from app.review_status import refresh_project_status
from app.schemas.flow import Flow


def _parsed_or_none(artifact: dict[str, Any]) -> Flow | None:
    """The stored artifact, or `None` when it no longer reads back as a `Flow`.

    Used only where an unreadable artifact must not block the operation. Every
    path that endorses or returns an artifact calls `Flow.model_validate`
    directly, so corruption fails loudly there instead.
    """
    try:
        return Flow.model_validate(artifact)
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


class FlowApprovalService:
    """Records a reviewer's verdict on one exact `FlowVersion`.

    Stateless and provider-free, so it is constructed with no arguments and
    needs no API key, no settings and no network.
    """

    def submit_approval(
        self,
        session: Session,
        *,
        project_id: uuid.UUID,
        request: ApprovalRequest,
    ) -> ApprovalResponse:
        """Record one approval action against the project's current flow.

        Flushes but never commits. Raises `NotFoundError` (unknown project or
        version), `VersionConflictError` (the version is no longer current) or
        `TraceabilityError` (an approval of an artifact that no longer honours
        the traceability contract) or `CompletenessError` (an approval of a
        flow that leaves recorded evidence unrepresented). Approving an artifact that no longer parses
        raises too. Nothing is written in any of those cases.

        Rejecting or requesting changes never depends on the artifact being
        readable — see the module docstring.
        """
        require_project(session, project_id)
        # The same project-row lock `append_version` and the suite approval
        # take, so a verdict and a concurrent edit serialise: the version
        # checked as current below cannot be superseded before it is recorded.
        session.execute(sa.select(Project.id).where(Project.id == project_id).with_for_update())
        version = require_current_version(session, project_id, request.version_no)

        if request.action is ReviewAction.APPROVED:
            # Approving asserts the artifact is good, so it must both read back
            # through the stored contract — a corrupt one fails loudly here
            # rather than being rubber-stamped — and still be traceable. Both
            # raise before anything is written.
            flow = Flow.model_validate(version.artifact)
            validate_traceability(
                flow,
                allowed_segment_ids(session, project_id),
                origin=Origin(version.origin.value),
            )
            # R-R9: approving asserts the flow represents what the source
            # recorded, so the AI path's completeness guard applies in full.
            require_complete(flow, project_evidence(session, project_id, version=version))
        else:
            # A verdict that endorses nothing stays recordable whatever state
            # the artifact is in.
            flow = _parsed_or_none(version.artifact)

        record = ApprovalRecord(
            project_id=project_id,
            artifact_type=ArtifactType.FLOW,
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

        return ApprovalResponse(
            approval=_approval_summary(record, version.version_no),
            flow_version=version_summary(version, flow),
        )

    def approved_flow(self, session: Session, *, project_id: uuid.UUID) -> ApprovedFlowDetail:
        """The flow this project has approved, with the approval that pinned it.

        Deliberately not "the current version": a project may have been edited
        or regenerated since, and what M5 consumes is the artifact a human
        signed off, not whatever is newest.

        The latest approval wins. `created_at` defaults to `now()`, which
        Postgres fixes per transaction, so ties are broken by the approved
        version's `version_no` to keep the answer deterministic.
        """
        require_project(session, project_id)

        row = session.execute(
            sa.select(ApprovalRecord, FlowVersion)
            .join(FlowVersion, FlowVersion.id == ApprovalRecord.artifact_version_id)
            .where(
                ApprovalRecord.project_id == project_id,
                ApprovalRecord.artifact_type == ArtifactType.FLOW,
                ApprovalRecord.action == ApprovalAction.APPROVED,
            )
            .order_by(ApprovalRecord.created_at.desc(), FlowVersion.version_no.desc())
            .limit(1)
        ).first()

        if row is None:
            raise NotFoundError(f"project {project_id} has no approved flow")

        record, version = row
        # A later rejection or change request on the same version withdraws
        # its approval (review item R-20). It used to be ignored: the latest
        # *approval* won whatever came after it, so a reviewer who rejected a
        # flow they had approved by mistake could not stop generation from it.
        withdrawn = session.execute(
            sa.select(ApprovalRecord.id)
            .where(
                ApprovalRecord.project_id == project_id,
                ApprovalRecord.artifact_type == ArtifactType.FLOW,
                ApprovalRecord.artifact_version_id == version.id,
                ApprovalRecord.action != ApprovalAction.APPROVED,
                ApprovalRecord.created_at > record.created_at,
            )
            .limit(1)
        ).first()
        if withdrawn is not None:
            raise NotFoundError(
                f"project {project_id} has no approved flow: the approval of version "
                f"{version.version_no} was withdrawn by a later review"
            )
        flow = Flow.model_validate(version.artifact)
        return ApprovedFlowDetail(
            **version_summary(version, flow).model_dump(),
            flow=flow,
            approval=_approval_summary(record, version.version_no),
        )
