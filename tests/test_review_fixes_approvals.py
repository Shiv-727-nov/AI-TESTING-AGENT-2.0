"""Approvals that no longer stand are not honoured (R-20); edits keep their scope (R-18)."""

from __future__ import annotations

import datetime as dt

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.core.errors import NotFoundError, VersionConflictError
from app.flow.approval_service import FlowApprovalService
from app.flow.schemas import ApprovalRequest, ReviewAction
from app.models.approval import ApprovalRecord
from app.models.artifact import TestCaseVersion
from app.models.enums import ApprovalAction, ArtifactType
from app.schemas.flow import Flow
from app.schemas.testing import TestSuite
from app.testgen.approval_service import TestSuiteApprovalService
from app.testgen.review_service import TestSuiteReviewService
from app.testgen.schemas import TestSuiteEditRequest
from tests.testgen_fixtures import (
    approve_flow,
    generate_suite,
    seed_approved,
    superseding_flow_data,
)


def _approve_suite(db_session: Session, project_id, version_no: int = 1):
    return TestSuiteApprovalService().submit_approval(
        db_session,
        project_id=project_id,
        request=ApprovalRequest(
            version_no=version_no, action=ReviewAction.APPROVED, actor="human:qa-lead"
        ),
    )


def test_a_suite_from_a_replaced_flow_cannot_be_approved(db_session: Session) -> None:
    seeded = seed_approved(db_session)
    generate_suite(db_session, seeded)
    # The reviewer edits the flow and approves the new version.
    approve_flow(
        db_session, seeded.project_id, Flow.model_validate(superseding_flow_data(seeded.seg))
    )

    with pytest.raises(VersionConflictError, match="approved flow"):
        _approve_suite(db_session, seeded.project_id)


def test_a_later_rejection_withdraws_the_flow_approval(db_session: Session) -> None:
    seeded = seed_approved(db_session)
    approval = db_session.execute(
        sa.select(ApprovalRecord).where(
            ApprovalRecord.project_id == seeded.project_id,
            ApprovalRecord.artifact_type == ArtifactType.FLOW,
        )
    ).scalar_one()
    db_session.add(
        ApprovalRecord(
            project_id=seeded.project_id,
            artifact_type=ArtifactType.FLOW,
            artifact_version_id=approval.artifact_version_id,
            action=ApprovalAction.REJECTED,
            actor="human:qa-lead",
            created_at=approval.created_at + dt.timedelta(seconds=1),
        )
    )
    db_session.flush()

    with pytest.raises(NotFoundError, match="withdrawn"):
        FlowApprovalService().approved_flow(db_session, project_id=seeded.project_id)


def test_a_suite_from_the_approved_flow_is_still_approvable(db_session: Session) -> None:
    seeded = seed_approved(db_session)
    generate_suite(db_session, seeded)
    assert _approve_suite(db_session, seeded.project_id).approval.action.value == "approved"


def test_an_edit_keeps_the_generation_scope_of_its_parent(db_session: Session) -> None:
    seeded = seed_approved(db_session)
    generate_suite(db_session, seeded)
    parent = db_session.execute(
        sa.select(TestCaseVersion).where(
            TestCaseVersion.project_id == seeded.project_id, TestCaseVersion.is_current
        )
    ).scalar_one()
    scope = {"screen_ids": ["SCR-001"], "whole_flow": False}
    # The rows are append-only except `is_current`, so the scope is set the way
    # a subset generation would have set it: on a fresh version.
    db_session.execute(sa.text("ALTER TABLE test_case_versions DISABLE TRIGGER USER"))
    db_session.execute(
        sa.update(TestCaseVersion)
        .where(TestCaseVersion.id == parent.id)
        .values(generation_scope=scope)
    )
    db_session.execute(sa.text("ALTER TABLE test_case_versions ENABLE TRIGGER USER"))
    db_session.refresh(parent)

    edited = TestSuiteReviewService().submit_edit(
        db_session,
        project_id=seeded.project_id,
        request=TestSuiteEditRequest(
            test_suite=TestSuite.model_validate(parent.artifact),
            base_version_no=parent.version_no,
        ),
    )
    row = db_session.get(TestCaseVersion, edited.id)
    assert row.generation_scope == scope


def test_a_later_rejection_withdraws_the_suite_approval(db_session: Session) -> None:
    seeded = seed_approved(db_session)
    generate_suite(db_session, seeded)
    _approve_suite(db_session, seeded.project_id)
    approval = db_session.execute(
        sa.select(ApprovalRecord).where(
            ApprovalRecord.project_id == seeded.project_id,
            ApprovalRecord.artifact_type == ArtifactType.TEST_CASES,
        )
    ).scalar_one()
    db_session.add(
        ApprovalRecord(
            project_id=seeded.project_id,
            artifact_type=ArtifactType.TEST_CASES,
            artifact_version_id=approval.artifact_version_id,
            action=ApprovalAction.CHANGES_REQUESTED,
            actor="human:qa-lead",
            created_at=approval.created_at + dt.timedelta(seconds=1),
        )
    )
    db_session.flush()

    with pytest.raises(NotFoundError, match="withdrawn"):
        TestSuiteApprovalService().approved_suite(db_session, project_id=seeded.project_id)


def test_an_export_needs_the_flow_it_rests_on_to_be_approved_still(
    db_session: Session,
) -> None:
    seeded = seed_approved(db_session)
    generate_suite(db_session, seeded)
    _approve_suite(db_session, seeded.project_id)
    service = TestSuiteApprovalService()
    assert service.approved_suite(db_session, project_id=seeded.project_id, require_live_flow=True)

    # The flow is edited and the new version approved: the suite no longer ships.
    approve_flow(
        db_session, seeded.project_id, Flow.model_validate(superseding_flow_data(seeded.seg))
    )
    with pytest.raises(VersionConflictError, match="approved flow"):
        service.approved_suite(db_session, project_id=seeded.project_id, require_live_flow=True)
    # Reading what was approved is still allowed.
    assert service.approved_suite(db_session, project_id=seeded.project_id)


def test_suite_verdicts_move_the_project_status(db_session: Session) -> None:
    from app.models.enums import ProjectStatus
    from app.models.project import Project

    seeded = seed_approved(db_session)
    generate_suite(db_session, seeded)
    _approve_suite(db_session, seeded.project_id)
    assert db_session.get(Project, seeded.project_id).status is ProjectStatus.TESTS_APPROVED

    TestSuiteApprovalService().submit_approval(
        db_session,
        project_id=seeded.project_id,
        request=ApprovalRequest(
            version_no=1, action=ReviewAction.CHANGES_REQUESTED, actor="human:qa-lead"
        ),
    )
    assert db_session.get(Project, seeded.project_id).status is ProjectStatus.TESTS_REVIEW


def test_withdrawing_the_flow_approval_takes_the_project_out_of_tests_approved(
    db_session: Session,
) -> None:
    """The status follows what can be exported, not the last verdict's stage."""
    from app.models.enums import ProjectStatus
    from app.models.project import Project

    seeded = seed_approved(db_session)
    generate_suite(db_session, seeded)
    _approve_suite(db_session, seeded.project_id)
    assert db_session.get(Project, seeded.project_id).status is ProjectStatus.TESTS_APPROVED

    flow_version_no = (
        FlowApprovalService().approved_flow(db_session, project_id=seeded.project_id).version_no
    )
    FlowApprovalService().submit_approval(
        db_session,
        project_id=seeded.project_id,
        request=ApprovalRequest(
            version_no=flow_version_no, action=ReviewAction.REJECTED, actor="human:qa-lead"
        ),
    )
    assert db_session.get(Project, seeded.project_id).status is ProjectStatus.FLOW_REVIEW


def test_a_verdict_never_overwrites_an_in_flight_generation(db_session: Session) -> None:
    from app.models.enums import ProjectStatus
    from app.models.project import Project
    from app.review_status import refresh_project_status

    seeded = seed_approved(db_session)
    project = db_session.get(Project, seeded.project_id)
    project.status = ProjectStatus.FLOW_GENERATING
    db_session.flush()
    refresh_project_status(db_session, seeded.project_id)
    assert project.status is ProjectStatus.FLOW_GENERATING
