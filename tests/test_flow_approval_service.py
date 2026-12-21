"""Flow approval service tests (M4).

DB-backed: they run against the throwaway `<database>_test` database and roll
back after every test (see `tests/conftest.py`).

No provider is involved: an approval is a human decision recorded verbatim, so
there is not even a `FakeProvider` here.

`seed_document` is reused from the M3 service tests — the canonical fixture
project is the same one, and its segment IDs are what a stored flow's
`source_refs` must resolve against when an approval re-checks traceability.
"""

import uuid
from pathlib import Path

import pytest
import sqlalchemy as sa
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.core.errors import NotFoundError, TraceabilityError, VersionConflictError
from app.flow.approval_service import FlowApprovalService
from app.flow.review_service import FlowReviewService
from app.flow.schemas import (
    ApprovalRequest,
    ApprovalResponse,
    ApprovedFlowDetail,
    FlowEditRequest,
    ReviewAction,
)
from app.models import ApprovalRecord, FlowVersion, LLMCall, ProcessingRun, Project, Website
from app.models.enums import ApprovalAction, ArtifactOrigin, ArtifactType, ProjectStatus
from app.schemas.flow import Flow
from tests.flow_fixtures import (
    approval_payload,
    canonical_flow,
    edit_renaming_a_screen,
    edit_request_payload,
    flow_missing_refs,
    flow_unknown_ref,
)
from tests.test_flow_service import seed_document

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def seeded(db_session: Session, project_id: uuid.UUID) -> uuid.UUID:
    """A project with the eight canonical segments the fixtures cite."""
    seed_document(db_session, project_id)
    return project_id


def seed_version(
    session: Session,
    project_id: uuid.UUID,
    flow: Flow | None = None,
    *,
    version_no: int = 1,
    parent_version_id: uuid.UUID | None = None,
    origin: ArtifactOrigin = ArtifactOrigin.AI_GENERATED,
    created_by: str = "ai:claude-opus-5",
    is_current: bool = True,
    artifact: dict[str, object] | None = None,
) -> FlowVersion:
    """An existing flow version, written directly rather than generated."""
    row = FlowVersion(
        project_id=project_id,
        parent_version_id=parent_version_id,
        version_no=version_no,
        origin=origin,
        artifact=(
            artifact
            if artifact is not None
            else (flow if flow is not None else canonical_flow()).model_dump(mode="json")
        ),
        created_by=created_by,
        is_current=is_current,
    )
    session.add(row)
    session.flush()
    session.refresh(row)
    return row


@pytest.fixture
def approvable(db_session: Session, seeded: uuid.UUID) -> uuid.UUID:
    """A project whose current flow (version 1) is ready for a verdict."""
    seed_version(db_session, seeded)
    return seeded


def approve(session: Session, project_id: uuid.UUID, **overrides: object) -> ApprovalResponse:
    request = ApprovalRequest.model_validate(approval_payload(**overrides))
    return FlowApprovalService().submit_approval(session, project_id=project_id, request=request)


def approvals_of(session: Session, project_id: uuid.UUID) -> list[ApprovalRecord]:
    return list(
        session.execute(
            sa.select(ApprovalRecord)
            .where(ApprovalRecord.project_id == project_id)
            .order_by(ApprovalRecord.created_at)
        ).scalars()
    )


def versions_of(session: Session, project_id: uuid.UUID) -> list[FlowVersion]:
    return list(
        session.execute(
            sa.select(FlowVersion)
            .where(FlowVersion.project_id == project_id)
            .order_by(FlowVersion.version_no)
        ).scalars()
    )


# --- 1. a successful approval ------------------------------------------------------


def test_successful_approval_returns_the_response_schema(
    db_session: Session, approvable: uuid.UUID
) -> None:
    result = approve(db_session, approvable)

    assert isinstance(result, ApprovalResponse)
    assert result.approval.action is ReviewAction.APPROVED
    assert result.approval.actor == "reviewer@example.com"
    assert result.approval.version_no == 1
    assert result.flow_version.version_no == 1
    assert result.flow_version.is_current is True


def test_approval_writes_one_audit_row(db_session: Session, approvable: uuid.UUID) -> None:
    version = versions_of(db_session, approvable)[0]
    result = approve(db_session, approvable, comment="looks right")

    rows = approvals_of(db_session, approvable)
    assert len(rows) == 1
    row = rows[0]

    assert row.id == result.approval.id
    assert row.project_id == approvable
    assert row.artifact_type is ArtifactType.FLOW
    assert row.artifact_version_id == version.id
    assert row.action is ApprovalAction.APPROVED
    assert row.actor == "reviewer@example.com"
    assert row.comment == "looks right"
    assert row.created_at is not None


def test_the_actor_is_preserved_verbatim(db_session: Session, approvable: uuid.UUID) -> None:
    result = approve(db_session, approvable, actor="  lead@example.com  ")
    assert result.approval.actor == "lead@example.com"
    assert approvals_of(db_session, approvable)[0].actor == "lead@example.com"


def test_a_comment_is_optional(db_session: Session, approvable: uuid.UUID) -> None:
    assert approve(db_session, approvable).approval.comment is None


def test_the_timestamp_is_recorded(db_session: Session, approvable: uuid.UUID) -> None:
    result = approve(db_session, approvable)
    assert result.approval.created_at is not None
    assert result.approval.created_at == approvals_of(db_session, approvable)[0].created_at


# --- 2. the flow itself is untouched --------------------------------------------------


def test_the_flow_version_artifact_is_unchanged(db_session: Session, approvable: uuid.UUID) -> None:
    """Approval is a decision *about* an artifact, never a change to it."""
    before = versions_of(db_session, approvable)[0]
    snapshot = dict(before.artifact)

    approve(db_session, approvable)

    after = versions_of(db_session, approvable)[0]
    db_session.refresh(after)
    assert after.artifact == snapshot == canonical_flow().model_dump()
    assert after.version_no == 1
    assert after.origin is ArtifactOrigin.AI_GENERATED
    assert after.created_by == "ai:claude-opus-5"
    assert after.is_current is True


def test_no_new_flow_version_is_created(db_session: Session, approvable: uuid.UUID) -> None:
    approve(db_session, approvable)
    assert [row.version_no for row in versions_of(db_session, approvable)] == [1]


def test_no_processing_run_or_llm_call_is_created(
    db_session: Session, approvable: uuid.UUID
) -> None:
    approve(db_session, approvable)

    runs = db_session.execute(
        sa.select(sa.func.count())
        .select_from(ProcessingRun.__table__)
        .where(ProcessingRun.project_id == approvable)
    ).scalar_one()
    calls = db_session.execute(
        sa.select(sa.func.count())
        .select_from(LLMCall.__table__)
        .where(LLMCall.project_id == approvable)
    ).scalar_one()
    assert (runs, calls) == (0, 0)


def test_approval_moves_the_project_to_flow_approved(
    db_session: Session, approvable: uuid.UUID
) -> None:
    """The FLOW_REVIEW -> FLOW_APPROVED transition, now specified: the dashboard
    counts projects by this column, and it never moved past `flow_review`."""
    approve(db_session, approvable)
    assert db_session.get(Project, approvable).status is ProjectStatus.FLOW_APPROVED


# --- 3. unknown project and version ------------------------------------------------------


def test_an_unknown_project_is_rejected(db_session: Session) -> None:
    with pytest.raises(NotFoundError, match="does not exist"):
        approve(db_session, uuid.uuid4())


def test_an_unknown_version_is_rejected(db_session: Session, approvable: uuid.UUID) -> None:
    with pytest.raises(NotFoundError, match="has no flow version 9"):
        approve(db_session, approvable, version_no=9)


def test_a_project_with_no_flow_is_rejected(db_session: Session, seeded: uuid.UUID) -> None:
    with pytest.raises(NotFoundError, match="has no flow version 1"):
        approve(db_session, seeded)


def test_another_projects_version_is_not_approvable_here(
    db_session: Session, seeded: uuid.UUID
) -> None:
    other = Project(
        website=Website(name=f"Other {uuid.uuid4().hex[:8]}", base_url="https://other.test"),
        name="Other project",
    )
    db_session.add(other)
    db_session.flush()
    seed_version(db_session, other.id)

    with pytest.raises(NotFoundError, match="has no flow version 1"):
        approve(db_session, seeded)
    assert approvals_of(db_session, other.id) == []


# --- 4. only the current version may be acted on ---------------------------------------------


def test_approving_a_superseded_version_is_a_conflict(
    db_session: Session, seeded: uuid.UUID
) -> None:
    first = seed_version(db_session, seeded, version_no=1, is_current=False)
    seed_version(db_session, seeded, version_no=2, parent_version_id=first.id, is_current=True)

    with pytest.raises(VersionConflictError) as exc:
        approve(db_session, seeded, version_no=1)

    assert exc.value.code == "version_conflict"
    assert exc.value.details == {"version_no": 1, "current_version_no": 2}


def test_a_conflict_writes_no_audit_row(db_session: Session, seeded: uuid.UUID) -> None:
    first = seed_version(db_session, seeded, version_no=1, is_current=False)
    seed_version(db_session, seeded, version_no=2, parent_version_id=first.id, is_current=True)

    with pytest.raises(VersionConflictError):
        approve(db_session, seeded, version_no=1)
    assert approvals_of(db_session, seeded) == []


# --- 5. repeated and non-approval actions ------------------------------------------------------


def test_repeated_approval_appends_a_second_row(db_session: Session, approvable: uuid.UUID) -> None:
    """`approval_records` is an append-only audit log with no uniqueness
    constraint, so a second approval is recorded, not rejected or merged."""
    first = approve(db_session, approvable, comment="first pass")
    second = approve(db_session, approvable, comment="second pass")

    rows = approvals_of(db_session, approvable)
    assert len(rows) == 2
    assert {row.id for row in rows} == {first.approval.id, second.approval.id}
    assert [row.action for row in rows] == [ApprovalAction.APPROVED, ApprovalAction.APPROVED]
    assert {row.artifact_version_id for row in rows} == {rows[0].artifact_version_id}


@pytest.mark.parametrize(
    ("action", "expected"),
    [
        ("rejected", ApprovalAction.REJECTED),
        ("changes_requested", ApprovalAction.CHANGES_REQUESTED),
    ],
)
def test_other_verdicts_are_recorded_too(
    db_session: Session, approvable: uuid.UUID, action: str, expected: ApprovalAction
) -> None:
    result = approve(db_session, approvable, action=action)
    assert result.approval.action.value == action
    assert approvals_of(db_session, approvable)[0].action is expected


def test_a_later_rejection_withdraws_but_does_not_erase_an_approval(
    db_session: Session, approvable: uuid.UUID
) -> None:
    """The log is append-only: a rejection is a new event, not an undo.

    Both records stay. The rejection withdraws the approval (R-20), so no flow
    is approved afterwards. This used to pass the other way only because both
    verdicts, recorded in one transaction, shared one `now()` timestamp.
    """
    approve(db_session, approvable)
    approve(db_session, approvable, action="rejected")

    assert len(approvals_of(db_session, approvable)) == 2
    with pytest.raises(NotFoundError, match="withdrawn"):
        FlowApprovalService().approved_flow(db_session, project_id=approvable)


# --- 6. approval does not bypass traceability ----------------------------------------------------


def test_approving_an_untraceable_flow_is_refused(db_session: Session, seeded: uuid.UUID) -> None:
    """The stored artifact cites a segment this project does not own, so it
    may not become the approved artifact M5 consumes."""
    seed_version(db_session, seeded, flow_unknown_ref())

    with pytest.raises(TraceabilityError) as exc:
        approve(db_session, seeded)

    assert "unknown_segment" in exc.value.details["problem_kinds"]
    assert approvals_of(db_session, seeded) == []


def test_rejecting_an_untraceable_flow_is_allowed(db_session: Session, seeded: uuid.UUID) -> None:
    """A reviewer must be able to reject a flow *because* it is wrong."""
    seed_version(db_session, seeded, flow_unknown_ref())
    approve(db_session, seeded, action="rejected")
    assert len(approvals_of(db_session, seeded)) == 1


def test_a_human_edited_flow_with_unsourced_items_can_be_approved(
    db_session: Session, seeded: uuid.UUID
) -> None:
    """The M4 origin exemption is preserved: `missing_refs` is an AI-only
    rule, so approval does not retroactively impose it on a human."""
    seed_version(
        db_session,
        seeded,
        flow_missing_refs(),
        origin=ArtifactOrigin.HUMAN_EDITED,
        created_by="reviewer@example.com",
    )
    assert approve(db_session, seeded).approval.action is ReviewAction.APPROVED


def test_approving_a_corrupt_artifact_fails_loudly(db_session: Session, seeded: uuid.UUID) -> None:
    """An artifact that no longer parses as a `Flow` must never be rubber-
    stamped, and must not be reported as a missing version either."""
    seed_version(db_session, seeded, artifact={"name": "not a flow"})

    with pytest.raises(ValidationError):
        approve(db_session, seeded)
    assert approvals_of(db_session, seeded) == []


@pytest.mark.parametrize("action", ["rejected", "changes_requested"])
def test_a_corrupt_artifact_can_still_be_rejected(
    db_session: Session, seeded: uuid.UUID, action: str
) -> None:
    """Being unreadable is precisely the kind of thing a reviewer rejects, so
    filing that verdict may not depend on the artifact parsing."""
    version = seed_version(db_session, seeded, artifact={"name": "not a flow"})

    result = approve(db_session, seeded, action=action, comment="artifact is corrupt")

    assert result.approval.action.value == action
    assert result.approval.version_no == 1
    assert result.flow_version.id == version.id

    rows = approvals_of(db_session, seeded)
    assert len(rows) == 1
    assert rows[0].artifact_version_id == version.id
    assert rows[0].comment == "artifact is corrupt"


@pytest.mark.parametrize("action", ["rejected", "changes_requested"])
def test_an_unreadable_artifact_reports_no_counts(
    db_session: Session, seeded: uuid.UUID, action: str
) -> None:
    """Zero is what the summary can honestly say about an artifact nothing can
    read; the verdict itself is still recorded in full."""
    seed_version(db_session, seeded, artifact={"name": "not a flow"})
    summary = approve(db_session, seeded, action=action).flow_version

    assert (summary.screen_count, summary.rule_count, summary.cited_segment_count) == (0, 0, 0)
    assert summary.version_no == 1
    assert summary.is_current is True


@pytest.mark.parametrize("action", ["approved", "rejected", "changes_requested"])
def test_a_readable_artifact_always_reports_its_real_counts(
    db_session: Session, approvable: uuid.UUID, action: str
) -> None:
    """The corrupt-artifact path must not have changed the normal one."""
    summary = approve(db_session, approvable, action=action).flow_version

    assert summary.screen_count == 2
    assert summary.rule_count == 2
    assert summary.cited_segment_count == 8


def test_a_corrupt_artifact_is_still_not_approvable_after_being_rejected(
    db_session: Session, seeded: uuid.UUID
) -> None:
    """Recording a rejection changes nothing about whether it may be approved."""
    seed_version(db_session, seeded, artifact={"name": "not a flow"})
    approve(db_session, seeded, action="rejected")

    with pytest.raises(ValidationError):
        approve(db_session, seeded)
    assert [row.action for row in approvals_of(db_session, seeded)] == [ApprovalAction.REJECTED]


# --- 7. the approved flow ----------------------------------------------------------------------------


def test_approved_flow_returns_the_version_and_its_approval(
    db_session: Session, approvable: uuid.UUID
) -> None:
    result = approve(db_session, approvable, comment="ship it")
    approved = FlowApprovalService().approved_flow(db_session, project_id=approvable)

    assert isinstance(approved, ApprovedFlowDetail)
    assert approved.version_no == 1
    assert approved.flow == canonical_flow()
    assert approved.approval.id == result.approval.id
    assert approved.approval.comment == "ship it"
    assert approved.approval.version_no == 1


def test_approved_flow_is_not_necessarily_the_current_version(
    db_session: Session, approvable: uuid.UUID
) -> None:
    """What M5 consumes is what a human signed off, not whatever is newest."""
    approve(db_session, approvable)
    FlowReviewService().submit_edit(
        db_session,
        project_id=approvable,
        request=FlowEditRequest.model_validate(edit_request_payload(edit_renaming_a_screen(), 1)),
    )

    approved = FlowApprovalService().approved_flow(db_session, project_id=approvable)
    assert approved.version_no == 1
    assert approved.is_current is False
    assert approved.flow == canonical_flow()
    assert [row.version_no for row in versions_of(db_session, approvable)] == [1, 2]


def test_approved_flow_without_an_approval_is_not_found(
    db_session: Session, approvable: uuid.UUID
) -> None:
    with pytest.raises(NotFoundError, match="has no approved flow"):
        FlowApprovalService().approved_flow(db_session, project_id=approvable)


def test_approved_flow_ignores_rejections(db_session: Session, approvable: uuid.UUID) -> None:
    approve(db_session, approvable, action="rejected")
    approve(db_session, approvable, action="changes_requested")

    with pytest.raises(NotFoundError, match="has no approved flow"):
        FlowApprovalService().approved_flow(db_session, project_id=approvable)


def test_approved_flow_for_an_unknown_project_is_not_found(db_session: Session) -> None:
    with pytest.raises(NotFoundError, match="does not exist"):
        FlowApprovalService().approved_flow(db_session, project_id=uuid.uuid4())


# --- 8. transactions ------------------------------------------------------------------------------------


def test_the_service_does_not_commit(db_session: Session, approvable: uuid.UUID) -> None:
    def boom() -> None:
        raise AssertionError("the service must not commit; the caller owns the transaction")

    db_session.commit = boom  # type: ignore[method-assign]
    approve(db_session, approvable)


def test_service_source_contains_no_commit_call() -> None:
    source = (PROJECT_ROOT / "app" / "flow" / "approval_service.py").read_text(encoding="utf-8")
    assert ".commit()" not in source
