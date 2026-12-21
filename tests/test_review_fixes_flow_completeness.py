"""R-R9: human flow edits and approvals run the AI path's completeness guard."""

from __future__ import annotations

import uuid

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.core.errors import CompletenessError
from app.flow.approval_service import FlowApprovalService
from app.flow.completeness import SourceEvidence
from app.flow.review_service import FlowReviewService
from app.flow.schemas import ApprovalRequest, FlowEditRequest, ReviewAction
from app.flow.scope import project_evidence, require_complete
from app.flow.staged import FlowDraft, NavigationPlan, assemble_flow
from app.flow.versioning import append_version
from app.models.approval import ApprovalRecord
from app.models.enums import ArtifactOrigin
from app.models.processing import ProcessingRun
from app.schemas.flow import Flow
from tests.completeness_fixtures import (
    complete_draft_data,
    complete_navigation_data,
    draft_dropping_interaction,
    walkthrough_segments,
)
from tests.test_flow_staged import seed_walkthrough


def _flow(draft_data=None) -> Flow:
    return assemble_flow(
        FlowDraft.model_validate(draft_data or complete_draft_data()),
        NavigationPlan.model_validate(complete_navigation_data()),
    )


def _evidence() -> SourceEvidence:
    return SourceEvidence.from_segments(walkthrough_segments())


# --- the rule itself ---------------------------------------------------------------


def test_a_complete_flow_passes() -> None:
    require_complete(_flow(), _evidence())


def test_a_flow_that_drops_an_interaction_is_refused() -> None:
    with pytest.raises(CompletenessError) as caught:
        require_complete(_flow(draft_dropping_interaction(2)), _evidence())
    assert caught.value.details["problem_count"] >= 1
    assert caught.value.problems, "the full problem list, as the AI path gives it"


def test_an_edit_is_not_blocked_by_a_gap_it_inherited() -> None:
    parent = _flow(draft_dropping_interaction(2))
    require_complete(parent, _evidence(), parent=parent)


def test_an_edit_that_opens_a_new_gap_is_refused() -> None:
    parent = _flow(draft_dropping_interaction(2))
    with pytest.raises(CompletenessError):
        require_complete(_flow(draft_dropping_interaction(3)), _evidence(), parent=parent)


def test_prose_makes_no_demand() -> None:
    require_complete(_flow(draft_dropping_interaction(2)), SourceEvidence.from_segments([]))


# --- wired into the services ----------------------------------------------------------


def _store(db_session: Session, project_id: uuid.UUID, flow: Flow):
    version = append_version(
        db_session,
        project_id=project_id,
        flow=flow,
        origin=ArtifactOrigin.AI_GENERATED,
        created_by="ai:test",
    )
    db_session.flush()
    return version


def _approve(db_session: Session, project_id: uuid.UUID, version_no: int):
    return FlowApprovalService().submit_approval(
        db_session,
        project_id=project_id,
        request=ApprovalRequest(
            version_no=version_no, action=ReviewAction.APPROVED, actor="human:qa-lead"
        ),
    )


def _approvals(db_session: Session, project_id: uuid.UUID) -> int:
    return db_session.execute(
        sa.select(sa.func.count())
        .select_from(ApprovalRecord)
        .where(ApprovalRecord.project_id == project_id)
    ).scalar_one()


def test_approving_an_incomplete_flow_is_refused(
    db_session: Session, project_id: uuid.UUID
) -> None:
    seed_walkthrough(db_session, project_id)
    version = _store(db_session, project_id, _flow(draft_dropping_interaction(2)))

    with pytest.raises(CompletenessError):
        _approve(db_session, project_id, version.version_no)
    assert _approvals(db_session, project_id) == 0


def test_rejecting_an_incomplete_flow_is_still_allowed(
    db_session: Session, project_id: uuid.UUID
) -> None:
    seed_walkthrough(db_session, project_id)
    version = _store(db_session, project_id, _flow(draft_dropping_interaction(2)))

    FlowApprovalService().submit_approval(
        db_session,
        project_id=project_id,
        request=ApprovalRequest(
            version_no=version.version_no, action=ReviewAction.REJECTED, actor="human:qa-lead"
        ),
    )
    assert _approvals(db_session, project_id) == 1


def test_approving_a_complete_flow_is_allowed(db_session: Session, project_id: uuid.UUID) -> None:
    seed_walkthrough(db_session, project_id)
    version = _store(db_session, project_id, _flow())
    _approve(db_session, project_id, version.version_no)
    assert _approvals(db_session, project_id) == 1


def test_a_human_edit_that_completes_the_flow_is_accepted(
    db_session: Session, project_id: uuid.UUID
) -> None:
    seed_walkthrough(db_session, project_id)
    version = _store(db_session, project_id, _flow(draft_dropping_interaction(2)))

    detail = FlowReviewService().submit_edit(
        db_session,
        project_id=project_id,
        request=FlowEditRequest(
            base_version_no=version.version_no, flow=_flow(), created_by="human:qa"
        ),
    )
    assert detail.version_no == version.version_no + 1


def test_evidence_is_scoped_to_the_documents_the_flow_was_generated_from(
    db_session: Session, project_id: uuid.UUID
) -> None:
    seed_walkthrough(db_session, project_id)
    version = _store(db_session, project_id, _flow())
    assert not project_evidence(db_session, project_id, version=version).is_empty

    # A run that read some other document produced this version: the capture
    # is out of its scope and makes no demand of it.
    db_session.add(
        ProcessingRun(
            project_id=project_id,
            flow_version_id=version.id,
            input_summary={"document_ids": [str(uuid.uuid4())]},
        )
    )
    db_session.flush()
    assert project_evidence(db_session, project_id, version=version).is_empty
