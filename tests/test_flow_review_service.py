"""Flow review service tests (M4, step 3).

DB-backed: they run against the throwaway `<database>_test` database and roll
back after every test (see `tests/conftest.py`).

No provider is involved at all — review is decided by rules, not by a model —
so unlike the M3 service tests there is not even a `FakeProvider` here.

`seed_document` is reused from the M3 service tests rather than copied: the
canonical fixture project is the same one, and its segment IDs are what an
edit's `source_refs` must resolve against.
"""

import uuid
from pathlib import Path

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.core.errors import NotFoundError, TraceabilityError, VersionConflictError
from app.flow.review_service import DEFAULT_ACTOR, FlowReviewService
from app.flow.schemas import (
    FlowEditRequest,
    FlowValidationRequest,
    FlowVersionDetail,
    ReviewAction,
)
from app.flow.traceability import Origin
from app.models import FlowVersion, LLMCall, ProcessingRun, Project, Website
from app.models.enums import ArtifactOrigin
from app.schemas.flow import Flow
from tests.flow_fixtures import (
    canonical_flow,
    edit_adding_ref,
    edit_adding_unsourced_element,
    edit_adding_unsourced_screen,
    edit_dropping_inherited_ref,
    edit_reducing_inherited_refs,
    edit_removing_a_rule,
    edit_renaming_a_screen,
    edit_request_payload,
    flow_other_project_ref,
    flow_unknown_ref,
    parent_with_two_refs,
    segment_id,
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
) -> FlowVersion:
    """An existing flow version, written directly.

    Deliberately not built with `append_version`: the code under test must not
    also be the code that sets up the fixture.
    """
    row = FlowVersion(
        project_id=project_id,
        parent_version_id=parent_version_id,
        version_no=version_no,
        origin=origin,
        artifact=(flow if flow is not None else canonical_flow()).model_dump(mode="json"),
        created_by=created_by,
        is_current=is_current,
    )
    session.add(row)
    session.flush()
    session.refresh(row)
    return row


def request_for(flow: Flow, base_version_no: int = 1, **overrides: object) -> FlowEditRequest:
    return FlowEditRequest.model_validate(edit_request_payload(flow, base_version_no, **overrides))


def submit(
    session: Session,
    project_id: uuid.UUID,
    flow: Flow,
    base_version_no: int = 1,
    **overrides: object,
) -> FlowVersionDetail:
    return FlowReviewService().submit_edit(
        session, project_id=project_id, request=request_for(flow, base_version_no, **overrides)
    )


def versions_of(session: Session, project_id: uuid.UUID) -> list[FlowVersion]:
    return list(
        session.execute(
            sa.select(FlowVersion)
            .where(FlowVersion.project_id == project_id)
            .order_by(FlowVersion.version_no)
        ).scalars()
    )


# --- 1. a successful edit ------------------------------------------------------------


def test_successful_edit_returns_the_version_detail(db_session: Session, seeded: uuid.UUID) -> None:
    seed_version(db_session, seeded)
    result = submit(db_session, seeded, edit_renaming_a_screen())

    assert isinstance(result, FlowVersionDetail)
    assert result.version_no == 2
    assert result.is_current is True
    assert result.origin is Origin.HUMAN_EDITED
    assert result.flow == edit_renaming_a_screen()
    assert result.screen_count == 2


def test_edit_creates_exactly_one_new_version(db_session: Session, seeded: uuid.UUID) -> None:
    seed_version(db_session, seeded)
    submit(db_session, seeded, edit_renaming_a_screen())

    rows = versions_of(db_session, seeded)
    assert [row.version_no for row in rows] == [1, 2]


def test_new_version_records_the_human_edited_origin(
    db_session: Session, seeded: uuid.UUID
) -> None:
    seed_version(db_session, seeded)
    result = submit(db_session, seeded, edit_renaming_a_screen())

    row = db_session.get(FlowVersion, result.id)
    assert row.origin is ArtifactOrigin.HUMAN_EDITED


def test_artifact_is_exactly_the_edited_flow_dump(db_session: Session, seeded: uuid.UUID) -> None:
    seed_version(db_session, seeded)
    edit = edit_adding_ref()
    result = submit(db_session, seeded, edit)

    row = db_session.get(FlowVersion, result.id)
    assert row.artifact == edit.model_dump()
    assert set(row.artifact) == set(Flow.model_fields), "no envelope keys may be stored"
    assert Flow.model_validate(row.artifact) == edit


@pytest.mark.parametrize(
    "builder",
    [
        edit_renaming_a_screen,
        edit_adding_ref,
        edit_adding_unsourced_screen,
        edit_adding_unsourced_element,
        edit_removing_a_rule,
    ],
)
def test_legitimate_human_edits_are_accepted(
    db_session: Session, seeded: uuid.UUID, builder: object
) -> None:
    """Adding refs, adding unsourced items and deleting items are all
    corrections a reviewer is allowed to make."""
    seed_version(db_session, seeded)
    result = submit(db_session, seeded, builder())  # type: ignore[operator]
    assert result.version_no == 2


# --- 2. lineage and version numbering ---------------------------------------------------


def test_parent_version_id_points_at_the_base_version(
    db_session: Session, seeded: uuid.UUID
) -> None:
    parent = seed_version(db_session, seeded)
    result = submit(db_session, seeded, edit_renaming_a_screen())
    assert result.parent_version_id == parent.id


def test_version_number_increments_from_the_highest(db_session: Session, seeded: uuid.UUID) -> None:
    first = seed_version(db_session, seeded, version_no=1, is_current=False)
    seed_version(db_session, seeded, version_no=2, parent_version_id=first.id, is_current=True)

    result = submit(db_session, seeded, edit_renaming_a_screen(), base_version_no=2)
    assert result.version_no == 3


def test_successive_edits_chain_their_lineage(db_session: Session, seeded: uuid.UUID) -> None:
    parent = seed_version(db_session, seeded)

    second = submit(db_session, seeded, edit_renaming_a_screen(), base_version_no=1)
    third = submit(db_session, seeded, edit_adding_ref(), base_version_no=2)

    assert (second.version_no, third.version_no) == (2, 3)
    assert second.parent_version_id == parent.id
    assert third.parent_version_id == second.id


# --- 3. promotion ------------------------------------------------------------------------


def test_new_version_becomes_current_and_the_parent_does_not(
    db_session: Session, seeded: uuid.UUID
) -> None:
    parent = seed_version(db_session, seeded)
    result = submit(db_session, seeded, edit_renaming_a_screen())

    rows = {row.id: row for row in versions_of(db_session, seeded)}
    assert rows[result.id].is_current is True
    assert rows[parent.id].is_current is False


def test_exactly_one_version_is_current_after_several_edits(
    db_session: Session, seeded: uuid.UUID
) -> None:
    seed_version(db_session, seeded)
    submit(db_session, seeded, edit_renaming_a_screen(), base_version_no=1)
    submit(db_session, seeded, edit_adding_ref(), base_version_no=2)

    current = db_session.execute(
        sa.select(sa.func.count())
        .select_from(FlowVersion.__table__)
        .where(FlowVersion.project_id == seeded, FlowVersion.is_current)
    ).scalar_one()
    assert current == 1


# --- 4. the parent is immutable -------------------------------------------------------------


def test_parent_version_is_otherwise_untouched(db_session: Session, seeded: uuid.UUID) -> None:
    """`flow_versions` is append-only: only `is_current` may move, and the
    parent's artifact, number, origin and actor must all survive the edit."""
    parent = seed_version(db_session, seeded, created_by="ai:claude-opus-5")
    before = {
        "artifact": dict(parent.artifact),
        "version_no": parent.version_no,
        "origin": parent.origin,
        "created_by": parent.created_by,
        "parent_version_id": parent.parent_version_id,
    }

    result = submit(db_session, seeded, edit_renaming_a_screen())
    assert result.version_no == 2, "the edit really was written"

    db_session.refresh(parent)
    assert parent.artifact == before["artifact"] == canonical_flow().model_dump()
    assert parent.version_no == before["version_no"]
    assert parent.origin is before["origin"]
    assert parent.created_by == before["created_by"]
    assert parent.parent_version_id == before["parent_version_id"]


def test_the_edit_does_not_mutate_the_parent_artifact_in_place(
    db_session: Session, seeded: uuid.UUID
) -> None:
    parent = seed_version(db_session, seeded)
    submit(db_session, seeded, edit_removing_a_rule())

    db_session.refresh(parent)
    assert Flow.model_validate(parent.artifact).rules != [], "the parent still has its rule"


# --- 5. the actor ---------------------------------------------------------------------------


def test_created_by_is_recorded_from_the_request(db_session: Session, seeded: uuid.UUID) -> None:
    seed_version(db_session, seeded)
    result = submit(db_session, seeded, edit_renaming_a_screen(), created_by="reviewer@example.com")

    assert result.created_by == "reviewer@example.com"
    assert db_session.get(FlowVersion, result.id).created_by == "reviewer@example.com"


def test_an_unattributed_edit_falls_back_to_the_default_actor(
    db_session: Session, seeded: uuid.UUID
) -> None:
    """`created_by` is NOT NULL and authentication does not exist yet, so the
    edit is attributed to an unidentified human — never to the AI."""
    seed_version(db_session, seeded)
    result = submit(db_session, seeded, edit_renaming_a_screen())

    assert result.created_by == DEFAULT_ACTOR
    assert not result.created_by.startswith("ai:")


# --- 6. determinism ----------------------------------------------------------------------------


def test_the_same_edit_twice_produces_the_same_artifact(
    db_session: Session, seeded: uuid.UUID
) -> None:
    seed_version(db_session, seeded)
    first = submit(db_session, seeded, edit_adding_ref(), base_version_no=1)
    second = submit(db_session, seeded, edit_adding_ref(), base_version_no=2)

    rows = {row.version_no: row for row in versions_of(db_session, seeded)}
    assert rows[first.version_no].artifact == rows[second.version_no].artifact
    assert first.flow == second.flow


def test_validation_of_the_same_edit_is_repeatable(db_session: Session, seeded: uuid.UUID) -> None:
    """A rejected edit is rejected the same way every time."""
    seed_version(db_session, seeded)
    details = []
    for _ in range(2):
        with pytest.raises(TraceabilityError) as exc:
            submit(db_session, seeded, edit_dropping_inherited_ref())
        details.append(exc.value.details)
    assert details[0] == details[1]


# --- 7. invalid edits are rejected and persist nothing ---------------------------------------------


def test_an_edit_that_drops_an_inherited_ref_is_rejected(
    db_session: Session, seeded: uuid.UUID
) -> None:
    seed_version(db_session, seeded)
    with pytest.raises(TraceabilityError) as exc:
        submit(db_session, seeded, edit_dropping_inherited_ref())

    assert exc.value.details["problem_kinds"] == {"dropped_refs": 1}
    assert exc.value.details["problems"][0]["path"] == "screens[0].elements[0]"
    assert exc.value.details["origin"] == "human_edited"


def test_an_edit_that_reduces_inherited_refs_is_rejected(
    db_session: Session, seeded: uuid.UUID
) -> None:
    seed_version(db_session, seeded, parent_with_two_refs())
    with pytest.raises(TraceabilityError) as exc:
        submit(db_session, seeded, edit_reducing_inherited_refs())

    assert exc.value.details["problems"][0]["segment_id"] == segment_id(2)


def test_an_edit_citing_an_unknown_segment_is_rejected(
    db_session: Session, seeded: uuid.UUID
) -> None:
    seed_version(db_session, seeded)
    with pytest.raises(TraceabilityError) as exc:
        submit(db_session, seeded, flow_unknown_ref())

    assert "unknown_segment" in exc.value.details["problem_kinds"]


def test_an_edit_citing_another_projects_segment_is_rejected(
    db_session: Session, seeded: uuid.UUID
) -> None:
    """Segments are scoped to the project, so a real ID from another document
    is still not citable here."""
    seed_version(db_session, seeded)
    with pytest.raises(TraceabilityError):
        submit(db_session, seeded, flow_other_project_ref())


@pytest.mark.parametrize(
    "builder", [edit_dropping_inherited_ref, flow_unknown_ref, flow_other_project_ref]
)
def test_a_rejected_edit_persists_no_version(
    db_session: Session, seeded: uuid.UUID, builder: object
) -> None:
    parent = seed_version(db_session, seeded)
    with pytest.raises(TraceabilityError):
        submit(db_session, seeded, builder())  # type: ignore[operator]

    rows = versions_of(db_session, seeded)
    assert [row.id for row in rows] == [parent.id]
    assert rows[0].is_current is True, "the parent must keep its promotion"


# --- 8. unknown project and version ------------------------------------------------------------------


def test_an_unknown_project_is_rejected(db_session: Session) -> None:
    with pytest.raises(NotFoundError, match="does not exist"):
        submit(db_session, uuid.uuid4(), edit_renaming_a_screen())


def test_an_unknown_version_is_rejected(db_session: Session, seeded: uuid.UUID) -> None:
    seed_version(db_session, seeded)
    with pytest.raises(NotFoundError, match="has no flow version 7"):
        submit(db_session, seeded, edit_renaming_a_screen(), base_version_no=7)


def test_a_project_with_no_flow_cannot_be_edited(db_session: Session, seeded: uuid.UUID) -> None:
    with pytest.raises(NotFoundError, match="has no flow version 1"):
        submit(db_session, seeded, edit_renaming_a_screen())


def test_a_version_of_another_project_is_not_editable_here(
    db_session: Session, seeded: uuid.UUID
) -> None:
    """Version numbers restart per project, so resolution must be scoped."""
    other = Project(
        website=Website(name=f"Other {uuid.uuid4().hex[:8]}", base_url="https://other.test"),
        name="Other project",
    )
    db_session.add(other)
    db_session.flush()
    seed_version(db_session, other.id)

    with pytest.raises(NotFoundError, match="has no flow version 1"):
        submit(db_session, seeded, edit_renaming_a_screen())

    assert versions_of(db_session, other.id)[0].is_current is True


# --- 9. concurrency ----------------------------------------------------------------------------------


def test_editing_a_superseded_version_is_a_conflict(db_session: Session, seeded: uuid.UUID) -> None:
    """Optimistic concurrency: another reviewer already wrote version 2, so an
    edit based on version 1 must not silently overwrite it."""
    first = seed_version(db_session, seeded, version_no=1, is_current=False)
    seed_version(db_session, seeded, version_no=2, parent_version_id=first.id, is_current=True)

    with pytest.raises(VersionConflictError) as exc:
        submit(db_session, seeded, edit_renaming_a_screen(), base_version_no=1)

    assert exc.value.code == "version_conflict"
    assert exc.value.details == {"base_version_no": 1, "current_version_no": 2}


def test_a_conflict_persists_nothing(db_session: Session, seeded: uuid.UUID) -> None:
    first = seed_version(db_session, seeded, version_no=1, is_current=False)
    current = seed_version(
        db_session, seeded, version_no=2, parent_version_id=first.id, is_current=True
    )

    with pytest.raises(VersionConflictError):
        submit(db_session, seeded, edit_renaming_a_screen(), base_version_no=1)

    rows = versions_of(db_session, seeded)
    assert [row.version_no for row in rows] == [1, 2]
    db_session.refresh(current)
    assert current.is_current is True


def test_a_stale_edit_is_rejected_before_validation(db_session: Session, seeded: uuid.UUID) -> None:
    """The conflict is reported as a conflict, not as a traceability failure,
    even when the edit is also invalid."""
    first = seed_version(db_session, seeded, version_no=1, is_current=False)
    seed_version(db_session, seeded, version_no=2, parent_version_id=first.id, is_current=True)

    with pytest.raises(VersionConflictError):
        submit(db_session, seeded, edit_dropping_inherited_ref(), base_version_no=1)


# --- 10. transactions and audit -------------------------------------------------------------------------


def test_the_service_does_not_commit(db_session: Session, seeded: uuid.UUID) -> None:
    seed_version(db_session, seeded)

    def boom() -> None:
        raise AssertionError("the service must not commit; the caller owns the transaction")

    db_session.commit = boom  # type: ignore[method-assign]
    submit(db_session, seeded, edit_renaming_a_screen())


def test_service_source_contains_no_commit_call() -> None:
    source = (PROJECT_ROOT / "app" / "flow" / "review_service.py").read_text(encoding="utf-8")
    assert ".commit()" not in source


def test_a_human_edit_records_no_processing_run_or_llm_call(
    db_session: Session, seeded: uuid.UUID
) -> None:
    """No model was asked anything, so there is nothing to audit in
    `processing_runs` or `llm_calls`."""
    seed_version(db_session, seeded)
    submit(db_session, seeded, edit_renaming_a_screen())

    runs = db_session.execute(
        sa.select(sa.func.count())
        .select_from(ProcessingRun.__table__)
        .where(ProcessingRun.project_id == seeded)
    ).scalar_one()
    calls = db_session.execute(
        sa.select(sa.func.count())
        .select_from(LLMCall.__table__)
        .where(LLMCall.project_id == seeded)
    ).scalar_one()
    assert (runs, calls) == (0, 0)


def test_the_review_service_imports_no_vendor_sdk() -> None:
    """Checked in a clean interpreter: review never talks to a provider."""
    import subprocess
    import sys

    code = (
        "import sys; import app.flow.review_service; "
        "print(sorted({m.split('.')[0] for m in sys.modules} & {'anthropic'}))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


# --- validate_candidate: the dry run ---------------------------------------------
#
# The service half of `POST .../flow/validate`. What these pin is that it is the
# *same* judgement as the save and not a second implementation of it, and that
# it touches nothing.


def validation_for(flow: Flow, base_version_no: int = 1) -> FlowValidationRequest:
    return FlowValidationRequest(flow=flow, base_version_no=base_version_no)


def test_validate_candidate_accepts_a_clean_edit(db_session: Session, seeded: uuid.UUID) -> None:
    seed_version(db_session, seeded)

    result = FlowReviewService().validate_candidate(
        db_session, project_id=seeded, request=validation_for(edit_renaming_a_screen())
    )

    assert result.ok is True
    assert result.base_version_no == 1
    assert result.report.ok is True
    assert result.report.problems == []
    assert result.report.origin is Origin.HUMAN_EDITED


def test_validate_candidate_reports_a_dropped_ref_without_raising(
    db_session: Session, seeded: uuid.UUID
) -> None:
    """The difference from `submit_edit`: it reports where the save refuses."""
    seed_version(db_session, seeded, parent_with_two_refs())

    result = FlowReviewService().validate_candidate(
        db_session,
        project_id=seeded,
        request=validation_for(edit_reducing_inherited_refs()),
    )

    assert result.ok is False
    assert [problem.kind.value for problem in result.report.problems] == ["dropped_refs"]


def test_validate_candidate_agrees_with_submit_edit(db_session: Session, seeded: uuid.UUID) -> None:
    """One verdict, two entry points - the property the dry run rests on."""
    seed_version(db_session, seeded, parent_with_two_refs())
    candidate = edit_reducing_inherited_refs()
    service = FlowReviewService()

    dry_run = service.validate_candidate(
        db_session, project_id=seeded, request=validation_for(candidate)
    )
    with pytest.raises(TraceabilityError) as refused:
        service.submit_edit(db_session, project_id=seeded, request=request_for(candidate))

    assert dry_run.ok is False
    assert set(refused.value.details["problem_kinds"]) == {
        problem.kind.value for problem in dry_run.report.problems
    }


def test_validate_candidate_writes_nothing(db_session: Session, seeded: uuid.UUID) -> None:
    """No version, no run, no provider call - and it does not even flush."""
    seed_version(db_session, seeded)

    FlowReviewService().validate_candidate(
        db_session, project_id=seeded, request=validation_for(edit_removing_a_rule())
    )

    assert len(versions_of(db_session, seeded)) == 1
    assert db_session.execute(sa.select(sa.func.count()).select_from(ProcessingRun)).scalar() == 0
    assert db_session.execute(sa.select(sa.func.count()).select_from(LLMCall)).scalar() == 0


def test_validate_candidate_rejects_a_superseded_base(
    db_session: Session, seeded: uuid.UUID
) -> None:
    seed_version(db_session, seeded, version_no=1, is_current=False)
    seed_version(db_session, seeded, version_no=2, is_current=True)

    with pytest.raises(VersionConflictError):
        FlowReviewService().validate_candidate(
            db_session,
            project_id=seeded,
            request=validation_for(edit_renaming_a_screen(), base_version_no=1),
        )


def test_validate_candidate_rejects_an_unknown_project(db_session: Session) -> None:
    with pytest.raises(NotFoundError):
        FlowReviewService().validate_candidate(
            db_session,
            project_id=uuid.uuid4(),
            request=validation_for(edit_renaming_a_screen()),
        )


def test_validate_candidate_scopes_segments_to_the_project(
    db_session: Session, seeded: uuid.UUID
) -> None:
    """Another project's segment is reported, never silently accepted."""
    seed_version(db_session, seeded)

    result = FlowReviewService().validate_candidate(
        db_session, project_id=seeded, request=validation_for(flow_other_project_ref())
    )

    assert result.ok is False
    assert "unknown_segment" in {p.kind.value for p in result.report.problems}


# --- editing a version that has been approved ------------------------------------
#
# The case the existing suite did not cover. It is permitted: an approval is an
# audit row about one `version_no`, so editing produces a *new, unapproved*
# version and leaves the approved one exactly as it was. That is what keeps
# approval immutable while still letting a reviewer carry on working.


def approve(session: Session, project_id: uuid.UUID, version_no: int) -> None:
    from app.flow.approval_service import FlowApprovalService
    from app.flow.schemas import ApprovalRequest, ReviewAction

    FlowApprovalService().submit_approval(
        session,
        project_id=project_id,
        request=ApprovalRequest(
            version_no=version_no, action=ReviewAction.APPROVED, actor="reviewer"
        ),
    )
    session.flush()


def test_an_approved_version_can_be_edited_into_a_new_version(
    db_session: Session, seeded: uuid.UUID
) -> None:
    seed_version(db_session, seeded)
    approve(db_session, seeded, 1)

    detail = submit(db_session, seeded, edit_renaming_a_screen())

    assert detail.version_no == 2
    assert detail.origin is Origin.HUMAN_EDITED
    assert detail.is_current is True


def test_editing_leaves_the_approved_version_byte_identical(
    db_session: Session, seeded: uuid.UUID
) -> None:
    """The immutability guarantee, checked on the row the reviewer approved."""
    approved_row = seed_version(db_session, seeded)
    approve(db_session, seeded, 1)
    before = dict(approved_row.artifact)

    submit(db_session, seeded, edit_removing_a_rule())

    db_session.refresh(approved_row)
    assert approved_row.artifact == before, "the approved artifact never changes"
    assert approved_row.version_no == 1
    assert approved_row.origin is ArtifactOrigin.AI_GENERATED
    # Only `is_current` moved, which is all the database trigger permits.
    assert approved_row.is_current is False


def test_editing_does_not_remove_the_approval_record(
    db_session: Session, seeded: uuid.UUID
) -> None:
    """`approval_records` is an append-only audit log; an edit is not a verdict."""
    from app.models.approval import ApprovalRecord

    seed_version(db_session, seeded)
    approve(db_session, seeded, 1)
    submit(db_session, seeded, edit_renaming_a_screen())

    records = list(
        db_session.execute(
            sa.select(ApprovalRecord).where(ApprovalRecord.project_id == seeded)
        ).scalars()
    )
    assert len(records) == 1, "the approval still stands, on the version it named"


def test_the_edited_version_is_not_itself_approved(db_session: Session, seeded: uuid.UUID) -> None:
    """Saving is not approving - the new version carries no verdict of its own."""
    from app.flow.approval_service import FlowApprovalService

    seed_version(db_session, seeded)
    approve(db_session, seeded, 1)
    detail = submit(db_session, seeded, edit_renaming_a_screen())

    # Version 2 is current but unapproved, so "the approved flow" is still
    # version 1 - the edit did not promote itself past the gate test generation
    # reads.
    approved = FlowApprovalService().approved_flow(db_session, project_id=seeded)
    assert detail.version_no == 2 and detail.is_current is True
    assert approved.version_no == 1, "the gate still names the version a human approved"
    assert approved.approval.action is ReviewAction.APPROVED
