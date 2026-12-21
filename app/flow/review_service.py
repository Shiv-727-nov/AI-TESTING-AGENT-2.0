"""Flow review service (M4).

The DB-aware half of human review::

    FlowEditRequest -> parent FlowVersion -> review validation -> FlowVersion

**No model is involved.** A reviewer's edit is accepted or rejected by rules
alone (`app.flow.review`), so this module imports no provider, no prompt and
no vendor SDK. It is the reason review is deterministic: the same edit against
the same parent always produces the same verdict.

**What "applying an edit" means here.** `FlowEditRequest` submits the whole
document, not a patch — see its docstring — so there are no edit operations to
interpret and none are invented. The submitted `Flow` *is* the candidate; it
has already been validated against the stored contract by the envelope, and
this service decides whether it may replace the version it was based on.

**What is checked, in order.** The project must exist; `base_version_no` must
name a version *of that project* (`NotFoundError` otherwise, which the
endpoint maps to 404); that version must still be current
(`VersionConflictError`, mapped to 409); and the candidate must pass
`validate_edit` against the parent artifact and the project's real segment
IDs. Only then is anything written, so an invalid edit can never be
persisted.

Each failure mode raises its own error type, so the router maps rather than
re-checks — no lookup is performed twice. The first two checks are
`require_current_version`, shared with the approval service so both writes
agree on what "the version you were looking at" means.

**Versioning is not reimplemented.** `app.flow.versioning.append_version` —
the same function `FlowReconstructionService` uses — assigns `version_no`,
chains `parent_version_id` and performs the clear-then-promote dance the
non-deferrable unique index requires. The parent row itself is never rewritten:
`flow_versions` is append-only, and only its `is_current` flag moves, which is
what the database trigger permits.

**Two entry points, one verdict.** `submit_edit` validates and persists;
`validate_candidate` runs the same resolution and the same check and returns
the report without writing. They differ only in which half of `app.flow.review`
they call - `validate_edit` raises, `check_edit` reports - so a candidate
cannot be called valid by one and refused by the other. The dry run exists
because the problems were previously reachable only by attempting a save.

**Transactions.** Like `app.flow.service` and `app.ingestion.service`, this
module flushes and never commits: the caller owns the transaction, so a
rejected edit leaves nothing behind. The dry run writes nothing at all and does
not even flush.
"""

import uuid

from sqlalchemy.orm import Session

from app.flow.review import check_edit, validate_edit
from app.flow.schemas import (
    FlowEditRequest,
    FlowValidationRequest,
    FlowValidationResponse,
    FlowVersionDetail,
    TraceabilityReport,
)
from app.flow.scope import (
    allowed_segment_ids,
    project_evidence,
    require_complete,
    require_project,
)
from app.flow.versioning import append_version, require_current_version, version_summary
from app.models.enums import ArtifactOrigin
from app.schemas.flow import Flow

#: Recorded in `flow_versions.created_by` when a request names no actor.
#: `created_by` is NOT NULL, and authentication does not exist yet, so the
#: edit is attributed to an unidentified human rather than to the AI — the
#: counterpart of M3's `ai:{model}`.
DEFAULT_ACTOR = "human"


class FlowReviewService:
    """Turns a reviewer's edit into the next `FlowVersion`.

    Stateless and provider-free, so it is constructed with no arguments and
    needs no API key, no settings and no network.
    """

    def validate_candidate(
        self,
        session: Session,
        *,
        project_id: uuid.UUID,
        request: FlowValidationRequest,
    ) -> FlowValidationResponse:
        """Judge a candidate edit without writing anything.

        **The same verdict the save would reach, by construction.** It resolves
        the project and the base version through the identical
        `require_project` / `require_current_version` pair, loads the identical
        parent artifact, and calls `check_edit` with the identical allowed-id
        set. The only difference from `submit_edit` is which of the two review
        entry points is used: `check_edit` returns the whole problem list, where
        `validate_edit` raises on the first unclean report. So a reviewer cannot
        be told "valid" here and refused there.

        **Writes nothing, and cannot approve anything.** No `FlowVersion`, no
        `ApprovalRecord`, no `ProcessingRun`, no `LLMCall`; it does not even
        flush, because it has nothing to flush. The session is used for reads
        only.

        **No model is involved**, for the reason the whole module is
        provider-free: a reviewer's edit is judged by rules.

        Raises `NotFoundError` when the project or the base version does not
        exist, and `VersionConflictError` when the base version has been
        superseded - the same two preconditions a save has, because a verdict
        against a parent that is no longer current would answer a question
        nobody asked. A candidate that simply *fails* the contract is not an
        error here: it comes back as `ok=False` with the problems, which is the
        result the caller asked for.
        """
        require_project(session, project_id)
        parent_row = require_current_version(
            session, project_id, request.base_version_no, field="base_version_no"
        )
        parent_flow = Flow.model_validate(parent_row.artifact)

        report = check_edit(
            request.flow,
            allowed_segment_ids(session, project_id),
            parent=parent_flow,
        )
        return FlowValidationResponse(
            ok=report.ok,
            base_version_no=parent_row.version_no,
            report=TraceabilityReport.from_report(report),
        )

    def submit_edit(
        self,
        session: Session,
        *,
        project_id: uuid.UUID,
        request: FlowEditRequest,
    ) -> FlowVersionDetail:
        """Validate a human edit and persist it as a new flow version.

        Flushes but never commits. Raises `NotFoundError` when the project or
        the base version does not exist, `VersionConflictError` when the base
        version is no longer current, `TraceabilityError` when the edit
        breaks the traceability contract — including silently dropping refs
        the parent carried — and `CompletenessError` when it leaves recorded
        evidence unrepresented that the parent represented. No `FlowVersion` is written in any of those cases.
        """
        project = require_project(session, project_id)
        parent_row = require_current_version(
            session, project_id, request.base_version_no, field="base_version_no"
        )
        parent_flow = Flow.model_validate(parent_row.artifact)

        # Deterministic and pure: the rules, never a model. Raises before
        # anything is written.
        validate_edit(
            request.flow,
            allowed_segment_ids(session, project_id),
            parent=parent_flow,
        )
        # R-R9: the completeness guard the AI path runs. An edit may not leave
        # recorded evidence unrepresented that the parent version represented;
        # gaps it inherited do not block it.
        require_complete(
            request.flow,
            project_evidence(session, project_id, version=parent_row),
            parent=parent_flow,
        )

        version = append_version(
            session,
            project_id=project.id,
            flow=request.flow,
            origin=ArtifactOrigin.HUMAN_EDITED,
            created_by=request.created_by or DEFAULT_ACTOR,
            base_version_no=request.base_version_no,
        )
        session.flush()
        session.refresh(version)

        flow = Flow.model_validate(version.artifact)
        return FlowVersionDetail(**version_summary(version, flow).model_dump(), flow=flow)
