"""Human approval of a test suite (M6).

The checkpoint between review and export. Four things decide whether this is
right, and the module is organised around them.

*An approval decides, it does not change.* No `TestCaseVersion` is written, no
version is promoted or demoted, and the artifact is never touched — the only
row written is the audit row, into the `approval_records` table that has been
polymorphic since M1 and whose `artifact_type = test_cases` member this is the
first writer of.

*Approving asserts the suite is fit to export*, so it is where the
generation-grade bars come back: both kinds of case, the pinned flow's screens,
traceability at the artifact's own origin, and the M5.2 quality gate.
`tests/test_testgen_review.py` pins that an *edit* is deliberately held to less
than this; here is the other half of that bargain.

*Rejecting must always be possible.* A reviewer has to be able to reject a
suite precisely because it is broken — including one that no longer parses at
all — so no gate applies to a verdict that endorses nothing.

*The verdict lands on one exact version.* Acting on a superseded version is a
409, never a verdict recorded against the wrong artifact.

**No provider is called anywhere in this file.** `FakeProvider` only.
"""

import uuid
from typing import Any

import pytest
import sqlalchemy as sa
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.core.errors import (
    NotFoundError,
    TestSuiteQualityError,
    TestSuiteValidationError,
    TraceabilityError,
    VersionConflictError,
)
from app.flow.schemas import ApprovalRequest, ReviewAction
from app.models.approval import ApprovalRecord
from app.models.artifact import TestCaseVersion as SuiteVersionRow
from app.models.enums import ApprovalAction, ArtifactOrigin, ArtifactType
from app.schemas.testing import TestSuite
from app.testgen.approval_service import TestSuiteApprovalService
from app.testgen.review_service import TestSuiteReviewService
from app.testgen.schemas import TestSuiteEditRequest
from tests.testgen_fixtures import (
    FIXTURE_SCREEN_IDS,
    QA_CASES_PER_SCREEN,
    Seeded,
    generate_suite,
    seed_approved,
    valid_suite_payload,
)

pytestmark = pytest.mark.usefixtures("db_session")

EXPECTED_QA_COUNT = len(FIXTURE_SCREEN_IDS) * QA_CASES_PER_SCREEN


@pytest.fixture
def seeded(db_session: Session) -> Seeded:
    return seed_approved(db_session)


@pytest.fixture
def generated(db_session: Session, seeded: Seeded) -> Any:
    return generate_suite(db_session, seeded)


def approvals() -> TestSuiteApprovalService:
    return TestSuiteApprovalService()


def approve(
    db_session: Session,
    seeded: Seeded,
    *,
    version_no: int = 1,
    action: ReviewAction = ReviewAction.APPROVED,
    actor: str = "human:qa-lead",
    comment: str | None = None,
) -> Any:
    return approvals().submit_approval(
        db_session,
        project_id=seeded.project_id,
        request=ApprovalRequest(version_no=version_no, action=action, actor=actor, comment=comment),
    )


def edit(db_session: Session, seeded: Seeded, payload: dict[str, Any], *, base: int) -> Any:
    return TestSuiteReviewService().submit_edit(
        db_session,
        project_id=seeded.project_id,
        request=TestSuiteEditRequest(
            test_suite=TestSuite.model_validate(payload), base_version_no=base
        ),
    )


def suite_records_for(db_session: Session, project_id: uuid.UUID) -> list[ApprovalRecord]:
    """Only this project's *test-suite* verdicts.

    `approval_records` is one polymorphic table and the fixture already holds
    the M4 flow approval that gated generation, so every assertion about "the
    verdict" has to say which artifact type it means.
    """
    return [
        record
        for record in records_for(db_session, project_id)
        if record.artifact_type is ArtifactType.TEST_CASES
    ]


def seed_corrupt_version(db_session: Session, project_id: uuid.UUID) -> SuiteVersionRow:
    """Insert a version whose artifact no longer reads back as a `TestSuite`.

    Inserted, never updated: `test_case_versions` carries an append-only
    trigger that rejects any UPDATE touching `artifact`, so the only way to
    reach this state — which nothing in the application can produce — is the
    way M4's approval tests reach it, with a direct insert.
    """
    current = db_session.execute(
        sa.select(SuiteVersionRow).where(
            SuiteVersionRow.project_id == project_id, SuiteVersionRow.is_current
        )
    ).scalar_one_or_none()
    next_no = 1
    if current is not None:
        next_no = current.version_no + 1
        current.is_current = False
        db_session.flush()

    row = SuiteVersionRow(
        project_id=project_id,
        version_no=next_no,
        parent_version_id=current.id if current is not None else None,
        origin=ArtifactOrigin.AI_GENERATED,
        artifact={"qa": "not a list"},
        created_by="ai:fake-model-1",
        is_current=True,
    )
    db_session.add(row)
    db_session.flush()
    return row


def records_for(db_session: Session, project_id: uuid.UUID) -> list[ApprovalRecord]:
    return list(
        db_session.execute(
            sa.select(ApprovalRecord)
            .where(ApprovalRecord.project_id == project_id)
            .order_by(ApprovalRecord.created_at, ApprovalRecord.id)
        ).scalars()
    )


def versions_for(db_session: Session, project_id: uuid.UUID) -> list[SuiteVersionRow]:
    return list(
        db_session.execute(
            sa.select(SuiteVersionRow)
            .where(SuiteVersionRow.project_id == project_id)
            .order_by(SuiteVersionRow.version_no)
        ).scalars()
    )


# --- the three verdicts -----------------------------------------------------------


def test_a_suite_can_be_approved(db_session: Session, seeded: Seeded, generated: Any) -> None:
    result = approve(db_session, seeded, comment="Reviewed against the signed-off flow")

    assert result.approval.action is ReviewAction.APPROVED
    assert result.approval.actor == "human:qa-lead"
    assert result.approval.comment == "Reviewed against the signed-off flow"
    assert result.approval.version_no == 1
    assert result.test_suite_version.version_no == 1
    assert result.test_suite_version.qa_count == EXPECTED_QA_COUNT
    # A verdict on a suite is relative to the flow its cases were written for.
    assert result.flow_version_no == 1
    assert result.flow_version_id is not None


@pytest.mark.parametrize("action", [ReviewAction.REJECTED, ReviewAction.CHANGES_REQUESTED])
def test_a_suite_can_be_rejected_or_sent_back(
    db_session: Session, seeded: Seeded, generated: Any, action: ReviewAction
) -> None:
    """Both non-endorsing verdicts, recorded on the same terms as M4's."""
    result = approve(db_session, seeded, action=action, comment="Step 3 is unrunnable")

    assert result.approval.action is action
    assert result.approval.comment == "Step 3 is unrunnable"
    rows = suite_records_for(db_session, seeded.project_id)
    assert len(rows) == 1
    assert rows[0].action is ApprovalAction(action.value)


def test_the_record_names_the_test_suite_artifact_type(
    db_session: Session, seeded: Seeded, generated: Any
) -> None:
    """`approval_records` is polymorphic; this is its `test_cases` writer.

    The flow's approval rows and the suite's share one table, so the type
    discriminator is what keeps "the approved flow" and "the approved suite"
    from being confused for one another.
    """
    approve(db_session, seeded)

    rows = records_for(db_session, seeded.project_id)
    suite_rows = suite_records_for(db_session, seeded.project_id)
    flow_rows = [r for r in rows if r.artifact_type is ArtifactType.FLOW]

    assert len(suite_rows) == 1
    assert len(flow_rows) == 1, "the M4 flow approval from the fixture is still there"
    assert suite_rows[0].artifact_version_id == generated.test_suite_version.id


def test_approval_history_is_append_only(
    db_session: Session, seeded: Seeded, generated: Any
) -> None:
    """Three verdicts on one version append three rows; none replaces another."""
    approve(db_session, seeded, action=ReviewAction.CHANGES_REQUESTED, actor="human:a")
    approve(db_session, seeded, action=ReviewAction.REJECTED, actor="human:b")
    approve(db_session, seeded, action=ReviewAction.APPROVED, actor="human:c")

    # Asserted as a set, deliberately: `created_at` defaults to `now()`, which
    # Postgres fixes per transaction, so three rows written in one transaction
    # carry the same timestamp and their insertion order is not recoverable.
    # What append-only means here is that all three survive — none replaced,
    # de-duplicated or overwritten by a later verdict.
    suite_rows = suite_records_for(db_session, seeded.project_id)
    assert len(suite_rows) == 3
    assert {(r.actor, r.action.value) for r in suite_rows} == {
        ("human:a", "changes_requested"),
        ("human:b", "rejected"),
        ("human:c", "approved"),
    }


def test_approval_changes_nothing_about_the_artifact(
    db_session: Session, seeded: Seeded, generated: Any
) -> None:
    """No new version, no promotion, no rewrite — only the audit row."""
    import json

    before = [
        (row.version_no, row.is_current, json.dumps(row.artifact, sort_keys=True))
        for row in versions_for(db_session, seeded.project_id)
    ]

    approve(db_session, seeded)

    after = [
        (row.version_no, row.is_current, json.dumps(row.artifact, sort_keys=True))
        for row in versions_for(db_session, seeded.project_id)
    ]
    assert after == before


def test_approval_records_no_processing_run_or_llm_call(
    db_session: Session, seeded: Seeded, generated: Any
) -> None:
    """A decision is not a run: approving costs nothing and calls nothing."""
    from app.models import LLMCall, ProcessingRun

    runs_before = len(
        list(
            db_session.execute(
                sa.select(ProcessingRun).where(ProcessingRun.project_id == seeded.project_id)
            ).scalars()
        )
    )
    calls_before = len(
        list(
            db_session.execute(
                sa.select(LLMCall).where(LLMCall.project_id == seeded.project_id)
            ).scalars()
        )
    )

    approve(db_session, seeded)

    assert (
        len(
            list(
                db_session.execute(
                    sa.select(ProcessingRun).where(ProcessingRun.project_id == seeded.project_id)
                ).scalars()
            )
        )
        == runs_before
    )
    assert (
        len(
            list(
                db_session.execute(
                    sa.select(LLMCall).where(LLMCall.project_id == seeded.project_id)
                ).scalars()
            )
        )
        == calls_before
    )


# --- the verdict lands on one exact version ---------------------------------------


def test_approving_a_superseded_version_is_a_conflict(
    db_session: Session, seeded: Seeded, generated: Any
) -> None:
    """The reviewer was looking at v1; someone has since saved v2.

    Recording the verdict anyway would attribute a decision about v1's content
    to a project whose current suite is v2 — and the exporter would then ship
    an artifact nobody approved.
    """
    edit(db_session, seeded, valid_suite_payload(seeded), base=1)

    with pytest.raises(VersionConflictError) as exc:
        approve(db_session, seeded, version_no=1)

    assert exc.value.details["version_no"] == 1
    assert exc.value.details["current_version_no"] == 2
    assert suite_records_for(db_session, seeded.project_id) == []


def test_the_approval_applies_to_the_version_requested(
    db_session: Session, seeded: Seeded, generated: Any
) -> None:
    """Edit, then approve: the row names v2, and v1 stays unapproved."""
    second = edit(db_session, seeded, valid_suite_payload(seeded), base=1)

    result = approve(db_session, seeded, version_no=2)

    assert result.approval.version_no == 2
    assert result.approval.artifact_version_id == second.id
    assert result.approval.artifact_version_id != generated.test_suite_version.id


def test_an_unknown_version_is_not_found(
    db_session: Session, seeded: Seeded, generated: Any
) -> None:
    with pytest.raises(NotFoundError):
        approve(db_session, seeded, version_no=42)


def test_a_project_with_no_suite_cannot_be_approved(db_session: Session, seeded: Seeded) -> None:
    with pytest.raises(NotFoundError):
        approve(db_session, seeded)


def test_an_unknown_project_is_not_found(db_session: Session) -> None:
    from app.schemas.flow import Flow
    from tests.factories import valid_flow_data

    missing = Seeded(
        project_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        segment_ids=("seg_aaaaaa_0001",),
        approved_version_id=uuid.uuid4(),
        approved_version_no=1,
        flow=Flow.model_validate(valid_flow_data()),
    )
    with pytest.raises(NotFoundError):
        approve(db_session, missing)


# --- approving asserts the suite is fit to export ---------------------------------


def test_approving_a_suite_missing_developer_cases_is_refused(
    db_session: Session, seeded: Seeded, generated: Any
) -> None:
    """The permissive stored contract allows it; approval does not.

    A QA-only suite is a legitimate mid-edit state — `test_testgen_review.py`
    pins that the save succeeds — but it is not the deliverable, so it cannot
    be signed off.
    """
    payload = valid_suite_payload(seeded)
    payload["developer"] = []
    edit(db_session, seeded, payload, base=1)

    with pytest.raises(TestSuiteValidationError) as exc:
        approve(db_session, seeded, version_no=2)

    assert exc.value.details["missing_case_kinds"] == ["developer"]
    assert approved_suite_rows(db_session, seeded) == []


def test_approving_an_unexecutable_suite_is_refused(
    db_session: Session, seeded: Seeded, generated: Any
) -> None:
    """The M5.2 quality gate, re-applied to whatever a human signs off.

    The counterpart of
    `test_testgen_review.py::test_an_edit_that_fails_the_quality_gate_is_allowed`:
    the same artifact saves fine and cannot be approved, which is the whole
    editing-vs-approval bargain in one pair of tests.
    """
    payload = valid_suite_payload(seeded)
    payload["qa"][0]["expected_result"] = "The system handles this correctly."
    edit(db_session, seeded, payload, base=1)

    with pytest.raises(TestSuiteQualityError) as exc:
        approve(db_session, seeded, version_no=2)

    assert exc.value.details["problem_kinds"] == {"vague_expected_result": 1}
    assert exc.value.details["affected_test_ids"] == ["QA-LOGI-001"]
    assert approved_suite_rows(db_session, seeded) == []


def test_approving_a_suite_with_a_broken_citation_is_refused(
    db_session: Session, seeded: Seeded
) -> None:
    """Traceability binds at approval too, at the artifact's own origin.

    Written as a hand-inserted AI-generated version, because the generator
    itself would never have persisted this — which is the point: approval does
    not trust the artifact's provenance, it re-checks.
    """
    from app.testgen.versioning import append_version

    payload = valid_suite_payload(seeded)
    payload["qa"][0]["source_refs"] = []
    generate_suite(db_session, seeded)
    append_version(
        db_session,
        project_id=seeded.project_id,
        suite=TestSuite.model_validate(payload),
        origin=ArtifactOrigin.AI_GENERATED,
        created_by="ai:fake-model-1",
    )
    db_session.flush()

    with pytest.raises(TraceabilityError):
        approve(db_session, seeded, version_no=2)

    assert approved_suite_rows(db_session, seeded) == []


def test_approving_a_suite_naming_an_undeclared_screen_is_refused(
    db_session: Session, seeded: Seeded, generated: Any
) -> None:
    """Checked against the flow the suite is pinned to, not the newest one."""
    from app.testgen.versioning import append_version

    payload = valid_suite_payload(seeded)
    payload["qa"][0]["screen_id"] = "checkout"
    append_version(
        db_session,
        project_id=seeded.project_id,
        suite=TestSuite.model_validate(payload),
        origin=ArtifactOrigin.HUMAN_EDITED,
        created_by="human",
    )
    db_session.flush()

    with pytest.raises(TestSuiteValidationError) as exc:
        approve(db_session, seeded, version_no=2)

    assert exc.value.details["unknown_screen_ids"] == ["checkout"]


def test_a_human_edited_suite_keeps_the_unsourced_case_exemption(
    db_session: Session, seeded: Seeded, generated: Any
) -> None:
    """Origin-sensitive, exactly as M4 decided for flows.

    A reviewer may add a case the source does not state, and approving their
    work must not require them to invent a citation for it. The AI-generated
    equivalent is still refused — the test above.
    """
    payload = valid_suite_payload(seeded)
    payload["qa"].append(
        {
            "test_id": "QA-HUMAN-001",
            "title": "login survives a browser back navigation",
            "category": "edge",
            "screen_id": "login",
            "preconditions": [],
            "steps": [{"action": "Sign in"}, {"action": "Press the back button"}],
            "expected_result": "The dashboard is still shown",
            "priority": "low",
            "source_refs": [],
        }
    )
    edit(db_session, seeded, payload, base=1)

    result = approve(db_session, seeded, version_no=2)
    assert result.approval.action is ReviewAction.APPROVED


def test_the_per_screen_minimum_is_not_re_imposed_at_approval(
    db_session: Session, seeded: Seeded, generated: Any
) -> None:
    """A documented, deliberate exception to "approval restores every bar".

    The per-screen minimum bounds what one generation must produce. A reviewer
    who deletes a redundant case has made the suite smaller on purpose, and
    blocking the approval would leave them unable to ship their own judgement.
    The counts are in the response either way.
    """
    payload = valid_suite_payload(seeded, per_screen=2)
    edit(db_session, seeded, payload, base=1)

    result = approve(db_session, seeded, version_no=2)

    assert result.approval.action is ReviewAction.APPROVED
    assert result.test_suite_version.qa_count == 4


# --- rejection always works -------------------------------------------------------


def test_an_unexecutable_suite_can_still_be_rejected(
    db_session: Session, seeded: Seeded, generated: Any
) -> None:
    """The gates apply to endorsement only — a reviewer must be able to say no."""
    payload = valid_suite_payload(seeded)
    payload["qa"][0]["expected_result"] = "The operation succeeds."
    edit(db_session, seeded, payload, base=1)

    result = approve(
        db_session, seeded, version_no=2, action=ReviewAction.REJECTED, comment="vague"
    )

    assert result.approval.action is ReviewAction.REJECTED
    assert result.test_suite_version.version_no == 2


def test_an_unreadable_artifact_can_still_be_rejected(
    db_session: Session, seeded: Seeded, generated: Any
) -> None:
    """Corruption is precisely what a reviewer should be able to reject.

    The row is written past the ORM with a raw UPDATE, because nothing in the
    application can produce this state — and a verdict on it must still be
    filable, with the counts reported as zero rather than the row being
    unrepresentable.
    """
    corrupt = seed_corrupt_version(db_session, seeded.project_id)

    result = approve(
        db_session, seeded, version_no=corrupt.version_no, action=ReviewAction.REJECTED
    )

    assert result.approval.action is ReviewAction.REJECTED
    assert result.approval.artifact_version_id == corrupt.id
    # Unrepresentable counts become zero rather than making the row unfilable.
    assert result.test_suite_version.qa_count == 0
    assert result.test_suite_version.developer_count == 0

    # ... and approving the same corruption raises instead of rubber-stamping.
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        approve(
            db_session,
            seeded,
            version_no=corrupt.version_no,
            action=ReviewAction.APPROVED,
        )


def test_a_suite_with_no_flow_link_can_still_be_rejected(
    db_session: Session, seeded: Seeded
) -> None:
    """A broken lineage must not make the rejection impossible either."""
    from app.testgen.versioning import append_version

    append_version(
        db_session,
        project_id=seeded.project_id,
        suite=TestSuite.model_validate(valid_suite_payload(seeded)),
        origin=ArtifactOrigin.AI_GENERATED,
        created_by="ai:orphan",
    )
    db_session.flush()

    result = approve(db_session, seeded, action=ReviewAction.REJECTED)

    assert result.approval.action is ReviewAction.REJECTED
    assert result.flow_version_id is None
    assert result.flow_version_no is None

    # Approving it is refused: there is no flow to validate the screens against.
    with pytest.raises(NotFoundError, match="not linked to a flow version"):
        approve(db_session, seeded, action=ReviewAction.APPROVED)


# --- reading back what was approved -----------------------------------------------


def approved_suite_rows(db_session: Session, seeded: Seeded) -> list[ApprovalRecord]:
    return [
        r
        for r in records_for(db_session, seeded.project_id)
        if r.artifact_type is ArtifactType.TEST_CASES and r.action is ApprovalAction.APPROVED
    ]


def test_the_approved_suite_is_readable_with_its_approval(
    db_session: Session, seeded: Seeded, generated: Any
) -> None:
    approve(db_session, seeded, comment="ship it")

    detail = approvals().approved_suite(db_session, project_id=seeded.project_id)

    assert detail.version_no == 1
    assert detail.approval.actor == "human:qa-lead"
    assert detail.approval.comment == "ship it"
    assert detail.flow_version_no == 1
    assert len(detail.test_suite.qa) == EXPECTED_QA_COUNT
    assert len(detail.test_suite.developer) == 2


def test_the_approved_suite_is_not_the_newest_one(
    db_session: Session, seeded: Seeded, generated: Any
) -> None:
    """The distinction the exporter depends on.

    v1 is approved, then v2 is saved and never approved. "The approved suite"
    must stay v1 — shipping the newest artifact instead would export something
    no human signed off.
    """
    approve(db_session, seeded, version_no=1)
    payload = valid_suite_payload(seeded)
    payload["qa"][0]["title"] = "an unapproved later edit"
    edit(db_session, seeded, payload, base=1)

    detail = approvals().approved_suite(db_session, project_id=seeded.project_id)

    assert detail.version_no == 1
    assert detail.is_current is False, "the approved version is no longer current"
    assert all(case.title != "an unapproved later edit" for case in detail.test_suite.qa)


def test_the_latest_approval_wins(db_session: Session, seeded: Seeded, generated: Any) -> None:
    approve(db_session, seeded, version_no=1)
    edit(db_session, seeded, valid_suite_payload(seeded), base=1)
    approve(db_session, seeded, version_no=2, actor="human:second")

    detail = approvals().approved_suite(db_session, project_id=seeded.project_id)

    assert detail.version_no == 2
    assert detail.approval.actor == "human:second"


def test_a_rejection_does_not_count_as_an_approval(
    db_session: Session, seeded: Seeded, generated: Any
) -> None:
    approve(db_session, seeded, action=ReviewAction.REJECTED)
    approve(db_session, seeded, action=ReviewAction.CHANGES_REQUESTED)

    with pytest.raises(NotFoundError, match="no approved test suite"):
        approvals().approved_suite(db_session, project_id=seeded.project_id)


def test_another_projects_approval_is_not_visible(
    db_session: Session, seeded: Seeded, generated: Any
) -> None:
    """Project-scoped, like every other read in the pipeline."""
    other = seed_approved(db_session)
    generate_suite(db_session, other)
    approve(db_session, other, actor="human:other-project")

    with pytest.raises(NotFoundError, match="no approved test suite"):
        approvals().approved_suite(db_session, project_id=seeded.project_id)

    mine = approvals().approved_suite(db_session, project_id=other.project_id)
    assert mine.approval.actor == "human:other-project"


def test_the_approval_service_imports_no_provider_prompt_or_sdk() -> None:
    """Approval is a human decision recorded verbatim, never a model's."""
    from pathlib import Path

    import app.testgen.approval_service as module

    body = Path(module.__file__).read_text(encoding="utf-8").split('"""', 2)[2]
    for forbidden in (
        "generate_structured",
        "build_test_suite_prompt",
        "google",
        "anthropic",
        "openai",
        "RunBudget",
    ):
        assert forbidden not in body, f"approval must not touch {forbidden}"


# --- suite completeness, as multi-part continuation can now break it ------------
#
# A continuation that stopped between the two collections leaves exactly the
# half-finished shapes these gates refuse. The gates predate continuation; what
# is new is a second way to arrive at them, so they are pinned against it.


def test_approving_a_suite_missing_qa_cases_is_refused(
    db_session: Session, seeded: Seeded, generated: Any
) -> None:
    """The other half of the pair above, and the half a continuation writes first.

    `app.flow.continuation` fills `qa` before `developer`, so a run interrupted
    early leaves QA short rather than developer short - the case the existing
    test could not see.
    """
    payload = valid_suite_payload(seeded)
    payload["qa"] = []
    edit(db_session, seeded, payload, base=1)

    with pytest.raises(TestSuiteValidationError) as exc:
        approve(db_session, seeded, version_no=2)

    assert exc.value.details["missing_case_kinds"] == ["qa"]
    assert approved_suite_rows(db_session, seeded) == []


def test_one_filled_collection_is_never_a_complete_suite(
    db_session: Session, seeded: Seeded, generated: Any
) -> None:
    """Whichever half is missing, and with no dependence on which."""
    for index, empty in enumerate(("qa", "developer")):
        payload = valid_suite_payload(seeded)
        payload[empty] = []
        edit(db_session, seeded, payload, base=1 + index)
        with pytest.raises(TestSuiteValidationError):
            approve(db_session, seeded, version_no=2 + index)
    assert approved_suite_rows(db_session, seeded) == []


def test_one_identity_cannot_be_claimed_by_both_collections(seeded: Seeded) -> None:
    """Refused by the contract, so no path reaches approval with it at all.

    This is what makes a continuation's exclusion list sound: `test_id` is
    unique across the whole suite, so an id arriving under the other key is the
    same case moved rather than a new one, and
    `ContinuationState.holds` checks across both for that reason. Enforced in
    `TestSuite` rather than at one call site, so generation, a human edit and
    approval are all held to it - the strongest form this guarantee takes,
    because there is no valid object to hand to approval.
    """
    payload = valid_suite_payload(seeded)
    payload["developer"][0]["test_id"] = payload["qa"][0]["test_id"]

    with pytest.raises(ValidationError, match="duplicate test_id"):
        TestSuite.model_validate(payload)


def test_a_complete_suite_is_approvable_even_with_unrunnable_cases(
    db_session: Session, seeded: Seeded, generated: Any
) -> None:
    """Suite completeness and per-case execution readiness are different questions.

    Conflating them would mean one manual-only case made a suite unapprovable,
    which would push a reviewer towards deleting the hard cases - the opposite
    of what is wanted. The readiness axis reports those cases; it does not
    withhold the suite.
    """
    record = approve(db_session, seeded, version_no=1)

    assert record is not None
    assert approved_suite_rows(db_session, seeded), "a complete suite is signed off"
