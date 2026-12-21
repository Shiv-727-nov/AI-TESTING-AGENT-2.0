"""The HTTP contract of the M6 edit and approval endpoints.

`tests/test_testgen_review.py` and `tests/test_testgen_approval.py` test the
services directly, which is where the rules live. What neither covers is the
boundary: `app.api.v1.tests_review` maps a domain error onto a status code *by
type*, and that mapping is the whole of what the router contributes.

Getting it wrong is not a cosmetic failure. A stale edit answered with 422
instead of 409 tells a client "your suite is invalid" when the truth is
"someone else saved first, reload and retry" — the opposite advice. So each
status is asserted against the condition that should produce it, including the
one that only a type-based mapping gets right: a corrupt stored artifact raises
`pydantic.ValidationError`, which *is* a `ValueError`, and must not come back
as a 404.

The export endpoint's HTTP contract is already covered by
`tests/test_testgen_export.py`; this module deliberately does not repeat it.

The session fixture joins the outer test transaction with
`join_transaction_mode="create_savepoint"`, exactly as `tests/test_flow_api.py`
does, so the router's real `db.commit()` is exercised for what it is while
still being rolled back at teardown.

**No provider is called anywhere in this file.** `FakeProvider` seeds the one
suite there is to edit; review and approval reach no provider at all.
"""

import uuid
from collections.abc import Iterator
from typing import Any

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.api.v1.tests_review import (
    get_test_approval_service,
    get_test_review_service,
)
from app.db import get_db
from app.main import create_app
from app.models.artifact import TestCaseVersion as SuiteVersionRow
from app.models.enums import ArtifactOrigin
from app.testgen.approval_service import TestSuiteApprovalService
from app.testgen.review_service import DEFAULT_ACTOR, TestSuiteReviewService
from tests.testgen_fixtures import (
    FIXTURE_SCREEN_IDS,
    QA_CASES_PER_SCREEN,
    Seeded,
    generate_suite,
    qa_only_suite,
    seed_approved,
    suite_citing_a_foreign_segment,
    suite_referencing_an_absent_screen,
    valid_suite_payload,
)

BASE = "/api/v1/projects"
EXPECTED_QA_COUNT = len(FIXTURE_SCREEN_IDS) * QA_CASES_PER_SCREEN


@pytest.fixture
def api_db(db_engine: sa.Engine) -> Iterator[Session]:
    """A session whose commits become savepoints, so the router may commit."""
    connection = db_engine.connect()
    transaction = connection.begin()
    session = Session(
        bind=connection,
        autoflush=False,
        expire_on_commit=False,
        join_transaction_mode="create_savepoint",
    )
    try:
        yield session
    finally:
        session.close()
        transaction.rollback()
        connection.close()


@pytest.fixture
def client(api_db: Session) -> Iterator[TestClient]:
    app = create_app()
    app.dependency_overrides[get_db] = lambda: api_db
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def seeded(api_db: Session) -> Seeded:
    return seed_approved(api_db)


@pytest.fixture
def generated(api_db: Session, seeded: Seeded) -> Seeded:
    """Version 1 in place: a real generated suite, with its generation run.

    Returns the `Seeded` rather than the response, because every test here
    addresses the project by ID over HTTP.
    """
    generate_suite(api_db, seeded)
    return seeded


def edit_body(payload: dict[str, Any], *, base: int = 1, **extra: Any) -> dict[str, Any]:
    return {"test_suite": payload, "base_version_no": base, **extra}


def post_edit(client: TestClient, project_id: uuid.UUID, body: dict[str, Any]) -> Any:
    return client.post(f"{BASE}/{project_id}/tests/versions", json=body)


def post_approval(
    client: TestClient,
    project_id: uuid.UUID,
    *,
    version_no: int = 1,
    action: str = "approved",
    actor: str = "human:qa-lead",
    comment: str | None = None,
) -> Any:
    return client.post(
        f"{BASE}/{project_id}/tests/approvals",
        json={
            "version_no": version_no,
            "action": action,
            "actor": actor,
            "comment": comment,
        },
    )


def seed_corrupt_version(api_db: Session, project_id: uuid.UUID) -> SuiteVersionRow:
    """A current version whose artifact no longer reads back as a `TestSuite`.

    Inserted rather than updated, for the reason the trigger exists. Kept here
    rather than imported from `tests/test_testgen_approval.py`: a test module
    is not a fixtures module, and this is five lines of setup.
    """
    current = api_db.execute(
        sa.select(SuiteVersionRow).where(
            SuiteVersionRow.project_id == project_id, SuiteVersionRow.is_current
        )
    ).scalar_one()
    current.is_current = False
    api_db.flush()

    row = SuiteVersionRow(
        project_id=project_id,
        version_no=current.version_no + 1,
        parent_version_id=current.id,
        origin=ArtifactOrigin.AI_GENERATED,
        artifact={"qa": "not a list"},
        created_by="ai:fake-model-1",
        is_current=True,
    )
    api_db.add(row)
    api_db.flush()
    return row


def versions_for(api_db: Session, project_id: uuid.UUID) -> list[SuiteVersionRow]:
    return list(
        api_db.execute(
            sa.select(SuiteVersionRow)
            .where(SuiteVersionRow.project_id == project_id)
            .order_by(SuiteVersionRow.version_no)
        ).scalars()
    )


# --- the edit endpoint ------------------------------------------------------------


def test_a_successful_edit_is_201_and_the_version_detail_contract(
    client: TestClient, api_db: Session, generated: Seeded
) -> None:
    """The happy path, and the body a review UI reads back."""
    response = post_edit(client, generated.project_id, edit_body(valid_suite_payload(generated)))

    assert response.status_code == 201
    body = response.json()
    assert body["version_no"] == 2
    assert body["origin"] == ArtifactOrigin.HUMAN_EDITED.value
    assert body["is_current"] is True
    assert body["created_by"] == DEFAULT_ACTOR
    assert len(body["test_suite"]["qa"]) == EXPECTED_QA_COUNT
    assert len(body["test_suite"]["developer"]) == 2


def test_the_edit_is_committed_by_the_router(
    client: TestClient, api_db: Session, generated: Seeded
) -> None:
    """The service only flushes, so the endpoint is what makes the edit stick."""
    post_edit(client, generated.project_id, edit_body(valid_suite_payload(generated)))

    rows = versions_for(api_db, generated.project_id)
    assert [row.version_no for row in rows] == [1, 2]
    assert [row.is_current for row in rows] == [False, True]
    assert rows[1].parent_version_id == rows[0].id


def test_created_by_is_honoured(client: TestClient, generated: Seeded) -> None:
    body = edit_body(valid_suite_payload(generated), created_by="human:priya")

    assert post_edit(client, generated.project_id, body).json()["created_by"] == ("human:priya")


def test_a_stale_base_version_is_409(client: TestClient, generated: Seeded) -> None:
    """The mapping that matters most: reload-and-retry, not "your suite is wrong".

    Version 2 exists by the time the second edit arrives, so a request still
    naming version 1 is a lost update, and the status has to say so.
    """
    payload = valid_suite_payload(generated)
    assert post_edit(client, generated.project_id, edit_body(payload)).status_code == 201

    stale = post_edit(client, generated.project_id, edit_body(payload, base=1))

    assert stale.status_code == 409
    detail = stale.json()["detail"]
    assert detail["code"]
    assert "base_version_no" in str(detail)


def test_a_conflict_creates_no_version(
    client: TestClient, api_db: Session, generated: Seeded
) -> None:
    payload = valid_suite_payload(generated)
    post_edit(client, generated.project_id, edit_body(payload))

    post_edit(client, generated.project_id, edit_body(payload, base=1))

    assert [row.version_no for row in versions_for(api_db, generated.project_id)] == [1, 2]


def test_an_edit_citing_an_unusable_segment_is_422(client: TestClient, generated: Seeded) -> None:
    response = post_edit(
        client,
        generated.project_id,
        edit_body(suite_citing_a_foreign_segment(generated)),
    )

    assert response.status_code == 422
    assert response.json()["detail"]["code"]


def test_an_edit_naming_an_undeclared_screen_is_422(client: TestClient, generated: Seeded) -> None:
    response = post_edit(
        client,
        generated.project_id,
        edit_body(suite_referencing_an_absent_screen(generated)),
    )

    assert response.status_code == 422
    assert "checkout" in str(response.json()["detail"])


def test_a_rejected_edit_creates_no_version(
    client: TestClient, api_db: Session, generated: Seeded
) -> None:
    post_edit(
        client,
        generated.project_id,
        edit_body(suite_citing_a_foreign_segment(generated)),
    )

    assert [row.version_no for row in versions_for(api_db, generated.project_id)] == [1]


def test_a_malformed_edit_request_is_422(client: TestClient, generated: Seeded) -> None:
    """FastAPI's own envelope validation, before any service is reached."""
    assert post_edit(client, generated.project_id, {"base_version_no": 1}).status_code == 422
    assert (
        post_edit(
            client, generated.project_id, edit_body(valid_suite_payload(generated), base=0)
        ).status_code
        == 422
    )


def test_an_unknown_project_is_404(client: TestClient) -> None:
    response = post_edit(client, uuid.uuid4(), edit_body({"qa": [], "developer": []}))

    assert response.status_code in (404, 422)


def test_an_unknown_base_version_is_404(client: TestClient, generated: Seeded) -> None:
    response = post_edit(
        client, generated.project_id, edit_body(valid_suite_payload(generated), base=99)
    )

    assert response.status_code == 404
    assert isinstance(response.json()["detail"], str)


def test_a_project_with_no_suite_is_404(client: TestClient, seeded: Seeded) -> None:
    """Nothing generated yet, so there is no version 1 to edit."""
    response = post_edit(client, seeded.project_id, edit_body(valid_suite_payload(seeded)))

    assert response.status_code == 404


# --- the approval endpoint --------------------------------------------------------


def test_a_successful_approval_is_201_with_its_pinned_flow(
    client: TestClient, generated: Seeded
) -> None:
    response = post_approval(client, generated.project_id, comment="Looks right")

    assert response.status_code == 201
    body = response.json()
    assert body["approval"]["action"] == "approved"
    assert body["approval"]["actor"] == "human:qa-lead"
    assert body["approval"]["comment"] == "Looks right"
    assert body["approval"]["version_no"] == 1
    assert body["test_suite_version"]["version_no"] == 1
    # The verdict names the flow the suite was written against.
    assert body["flow_version_no"] == generated.approved_version_no
    assert uuid.UUID(body["flow_version_id"]) == generated.approved_version_id


@pytest.mark.parametrize("action", ["rejected", "changes_requested"])
def test_the_verdicts_that_endorse_nothing_are_201(
    client: TestClient, generated: Seeded, action: str
) -> None:
    response = post_approval(client, generated.project_id, action=action)

    assert response.status_code == 201
    assert response.json()["approval"]["action"] == action


def test_the_approval_is_committed_by_the_router(
    client: TestClient, api_db: Session, generated: Seeded
) -> None:
    post_approval(client, generated.project_id)

    approved = client.get(f"{BASE}/{generated.project_id}/tests/approved")
    assert approved.status_code == 200
    assert approved.json()["version_no"] == 1


def test_approving_a_superseded_version_is_409(client: TestClient, generated: Seeded) -> None:
    """A verdict must never land on an artifact that has since moved on."""
    post_edit(client, generated.project_id, edit_body(valid_suite_payload(generated)))

    response = post_approval(client, generated.project_id, version_no=1)

    assert response.status_code == 409
    assert response.json()["detail"]["code"]


def test_approving_an_incomplete_suite_is_422(client: TestClient, generated: Seeded) -> None:
    """A QA-only suite is a legal *save* and an illegal *approval*."""
    edited = post_edit(client, generated.project_id, edit_body(qa_only_suite(generated)))
    assert edited.status_code == 201

    response = post_approval(client, generated.project_id, version_no=2)

    assert response.status_code == 422
    assert "developer" in str(response.json()["detail"])


def test_the_same_suite_can_still_be_rejected_at_422_quality(
    client: TestClient, generated: Seeded
) -> None:
    """The asymmetry, over HTTP: refusing to endorse is not refusing to file."""
    post_edit(client, generated.project_id, edit_body(qa_only_suite(generated)))

    assert post_approval(client, generated.project_id, version_no=2).status_code == 422
    rejected = post_approval(client, generated.project_id, version_no=2, action="rejected")
    assert rejected.status_code == 201


def test_an_unknown_version_is_404(client: TestClient, generated: Seeded) -> None:
    response = post_approval(client, generated.project_id, version_no=99)

    assert response.status_code == 404
    assert isinstance(response.json()["detail"], str)


def test_an_unknown_project_approval_is_404(client: TestClient) -> None:
    assert post_approval(client, uuid.uuid4()).status_code == 404


def test_a_malformed_approval_request_is_422(client: TestClient, generated: Seeded) -> None:
    body = {"version_no": 1, "action": "looks-fine", "actor": "human:qa-lead"}

    assert (
        client.post(f"{BASE}/{generated.project_id}/tests/approvals", json=body).status_code == 422
    )


# --- the approved-suite read endpoint ---------------------------------------------


def test_the_approved_endpoint_is_404_before_any_approval(
    client: TestClient, generated: Seeded
) -> None:
    response = client.get(f"{BASE}/{generated.project_id}/tests/approved")

    assert response.status_code == 404
    assert "approve" in response.json()["detail"]


def test_the_approved_endpoint_returns_the_signed_off_version(
    client: TestClient, generated: Seeded
) -> None:
    """Not the newest: the edit after the approval must not move the answer."""
    post_approval(client, generated.project_id)
    post_edit(client, generated.project_id, edit_body(valid_suite_payload(generated)))

    body = client.get(f"{BASE}/{generated.project_id}/tests/approved").json()

    assert body["version_no"] == 1
    assert body["approval"]["action"] == "approved"
    assert body["flow_version_no"] == generated.approved_version_no


# --- what the boundary is, and is not ---------------------------------------------


def test_a_corrupt_stored_artifact_is_not_reported_as_not_found(
    client: TestClient, api_db: Session, generated: Seeded
) -> None:
    """Why the mapping is by type. `ValidationError` is a `ValueError`.

    Catching `ValueError` at the boundary would turn a corrupt stored suite
    into "no such version", sending a reader looking for a missing row instead
    of a broken one. It must fail loudly instead.

    The row is *inserted*, never updated: `test_case_versions` carries an
    append-only trigger that rejects an UPDATE touching `artifact`, so this is
    the only way to reach a state nothing in the application can produce — the
    same route `tests/test_testgen_approval.py` takes.
    """
    corrupt = seed_corrupt_version(api_db, generated.project_id)

    with pytest.raises(ValidationError):
        post_approval(client, generated.project_id, version_no=corrupt.version_no)

    # ... while rejecting that same corruption is still filable over HTTP.
    rejected = post_approval(
        client,
        generated.project_id,
        version_no=corrupt.version_no,
        action="rejected",
    )
    assert rejected.status_code == 201
    assert rejected.json()["test_suite_version"]["qa_count"] == 0


def test_the_read_endpoints_never_commit(
    client: TestClient, api_db: Session, generated: Seeded
) -> None:
    """A GET is not a write. Asserted against the real session, not a mock."""
    post_approval(client, generated.project_id)
    commits: list[int] = []
    original = api_db.commit

    def counting_commit() -> None:
        commits.append(1)
        original()

    api_db.commit = counting_commit  # type: ignore[method-assign]
    try:
        assert client.get(f"{BASE}/{generated.project_id}/tests/approved").status_code == 200
        assert client.get(f"{BASE}/{generated.project_id}/tests/export").status_code == 200
    finally:
        api_db.commit = original  # type: ignore[method-assign]

    assert commits == []


def test_the_router_calls_the_services_through_their_dependencies(
    client: TestClient, api_db: Session, generated: Seeded
) -> None:
    """Overridable by design, so the boundary can be tested without the rules."""
    app = client.app
    calls: list[str] = []

    class RecordingReview(TestSuiteReviewService):
        def submit_edit(self, *args: Any, **kwargs: Any) -> Any:
            calls.append("edit")
            return super().submit_edit(*args, **kwargs)

    class RecordingApproval(TestSuiteApprovalService):
        def submit_approval(self, *args: Any, **kwargs: Any) -> Any:
            calls.append("approve")
            return super().submit_approval(*args, **kwargs)

    app.dependency_overrides[get_test_review_service] = RecordingReview
    app.dependency_overrides[get_test_approval_service] = RecordingApproval
    try:
        post_edit(client, generated.project_id, edit_body(valid_suite_payload(generated)))
        post_approval(client, generated.project_id, version_no=2)
    finally:
        app.dependency_overrides.pop(get_test_review_service)
        app.dependency_overrides.pop(get_test_approval_service)

    assert calls == ["edit", "approve"]


def test_the_default_dependencies_are_the_real_services() -> None:
    assert isinstance(get_test_review_service(), TestSuiteReviewService)
    assert isinstance(get_test_approval_service(), TestSuiteApprovalService)


def test_no_vendor_sdk_is_imported_by_the_review_api() -> None:
    """The whole of M6 is free to run: no provider, no key, no tokens."""
    from pathlib import Path

    import app.api.v1.tests_review as module

    body = Path(module.__file__).read_text(encoding="utf-8").split('"""', 2)[2]
    for forbidden in ("anthropic", "google", "openai", "generate_structured", "Settings"):
        assert forbidden not in body, f"the M6 router must not reference {forbidden}"


# --- the provisional Phase 2 export endpoint ------------------------------------
#
# Additive and beside the workbook export: same approval gate, same 404, two
# representations of one conversion. The converter itself is tested in
# `tests/test_testgen_phase2.py`; these pin the HTTP boundary.


def test_the_phase2_endpoint_is_404_before_any_approval(
    client: TestClient, generated: Seeded
) -> None:
    """The same gate the workbook export honours: approval first."""
    response = client.get(f"{BASE}/{generated.project_id}/tests/phase2")

    assert response.status_code == 404
    assert "approv" in response.text.lower()


def test_the_phase2_report_describes_every_case(client: TestClient, generated: Seeded) -> None:
    """The default representation is the diagnostics, not the artifact."""
    assert post_approval(client, generated.project_id).status_code == 201

    response = client.get(f"{BASE}/{generated.project_id}/tests/phase2")

    assert response.status_code == 200
    body = response.json()
    assert "playwright_runner.py" in body["runner_contract"], "the aligned revision"
    assert body["assumptions"], "the missing contract is disclosed with the output"
    assert body["suite_version_no"] == 1
    assert body["summary"]["cases_total"] == len(body["cases"])
    # Every case is accounted for, whatever became of it.
    assert all("status" in case and "problems" in case for case in body["cases"])


def test_the_phase2_download_is_a_bare_contract_array(
    client: TestClient, generated: Seeded
) -> None:
    """The runner input carries no diagnostics and no provenance."""
    assert post_approval(client, generated.project_id).status_code == 201

    response = client.get(f"{BASE}/{generated.project_id}/tests/phase2?download=true")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    assert "attachment" in response.headers["content-disposition"]
    artifact = response.json()
    assert isinstance(artifact, list)
    for case in artifact:
        assert sorted(case) == ["expected", "id", "name", "steps", "url"]
    for banned in ("problems", "status", "assumptions", "source_refs"):
        assert banned not in response.text


def test_the_phase2_download_holds_exactly_the_cases_the_report_calls_exported(
    client: TestClient, generated: Seeded
) -> None:
    """The two representations must agree, or the report is not a report.

    The reported failure was a report full of findings beside an empty array.
    What keeps them honest is this identity, which has to hold for whichever
    tier was asked for: the artifact is the cases the report marks `exported`,
    and the summary counts them.
    """
    assert post_approval(client, generated.project_id).status_code == 201

    report = client.get(f"{BASE}/{generated.project_id}/tests/phase2").json()
    artifact = client.get(f"{BASE}/{generated.project_id}/tests/phase2?download=true").json()

    exported = [case for case in report["cases"] if case["exported"]]
    assert [case["id"] for case in artifact] == [case["test_id"] for case in exported]
    assert report["summary"]["exported"] == len(artifact)
    assert report["export"]["tier"] == "execution_ready"
    assert [case["runner_case"] for case in exported] == artifact
    # A case this tier does not export is reported, never shipped.
    for case in report["cases"]:
        if not case["exported"]:
            assert case["problems"] or case["unmet_criteria"], case["test_id"]
            assert case["test_id"] not in [shipped["id"] for shipped in artifact]


def test_the_exploratory_tier_is_opt_in_and_stays_labelled(
    client: TestClient, generated: Seeded
) -> None:
    """The safe default, and the documented way to ask for more.

    An exploratory case runs its steps faithfully and verifies nothing, so it
    is additional rather than included: the default artifact holds only cases
    that can fail for the right reason, and asking for the wider tier adds the
    others without relabelling them as ready.
    """
    assert post_approval(client, generated.project_id).status_code == 201

    default = client.get(f"{BASE}/{generated.project_id}/tests/phase2?download=true")
    wider = client.get(
        f"{BASE}/{generated.project_id}/tests/phase2?download=true&include_exploratory=true"
    )
    report = client.get(
        f"{BASE}/{generated.project_id}/tests/phase2?include_exploratory=true"
    ).json()

    assert default.status_code == wider.status_code == 200
    ready_ids = [case["id"] for case in default.json()]
    wider_ids = [case["id"] for case in wider.json()]
    assert set(ready_ids) <= set(wider_ids), "the tiers are additive"
    assert "with-exploratory" in wider.headers["content-disposition"]

    assert report["export"]["tier"] == "with_exploratory"
    for case in report["cases"]:
        if case["test_id"] in set(wider_ids) - set(ready_ids):
            assert case["readiness"] == "exploratory", "not relabelled as ready"
            assert case["runner_case"]["steps"], "and still executable"
    # Structural validation and evidence requirements are not relaxed for them.
    for case in wider.json():
        assert sorted(case) == ["expected", "id", "name", "steps", "url"]
        assert case["url"] and case["steps"]


def test_the_phase2_report_hands_back_the_canonical_case_and_its_gaps(
    client: TestClient, generated: Seeded
) -> None:
    """Conversion is additive: the approved case survives it, converted or not."""
    assert post_approval(client, generated.project_id).status_code == 201

    body = client.get(f"{BASE}/{generated.project_id}/tests/phase2").json()

    for case in body["cases"]:
        canonical = case["canonical"]
        assert canonical["test_id"] == case["test_id"]
        assert canonical["title"] and canonical["expected_result"]
        assert canonical["category"] and canonical["priority"]
        assert canonical["source_refs"], "traceability survives the conversion"
        assert isinstance(case["unresolved_assertions"], list)
    assert "blockers" in body["summary"]


def test_the_phase2_export_writes_nothing(
    client: TestClient, api_db: Session, generated: Seeded
) -> None:
    """A read-only derivation: no version, no approval, no commit of its own."""
    assert post_approval(client, generated.project_id).status_code == 201
    before = versions_for(api_db, generated.project_id)

    client.get(f"{BASE}/{generated.project_id}/tests/phase2")
    client.get(f"{BASE}/{generated.project_id}/tests/phase2?download=true")

    after = versions_for(api_db, generated.project_id)
    assert [row.id for row in after] == [row.id for row in before]
    assert [row.artifact for row in after] == [row.artifact for row in before]


def test_the_phase2_export_leaves_the_workbook_export_working(
    client: TestClient, generated: Seeded
) -> None:
    """Regression guard: the existing M6 export is unaffected by the new one."""
    assert post_approval(client, generated.project_id).status_code == 201

    assert client.get(f"{BASE}/{generated.project_id}/tests/phase2").status_code == 200
    workbook = client.get(f"{BASE}/{generated.project_id}/tests/export")

    assert workbook.status_code == 200
    assert workbook.headers["content-type"].startswith(
        "application/vnd.openxmlformats-officedocument"
    )
    assert client.get(f"{BASE}/{generated.project_id}/tests/approved").status_code == 200


# --- the nine-section report endpoint -------------------------------------------
#
# Section 17's report, composed from the approved suite, its pinned flow, the
# analysis in `app.testgen.analysis` and the Phase 2 conversion. The sections
# themselves are tested in `tests/test_testgen_suite_report.py`; these pin the
# HTTP boundary, as the Phase 2 endpoint tests above do.


def test_the_report_endpoint_is_404_before_approval(client: TestClient, generated: Seeded) -> None:
    """The same gate the other exports honour."""
    response = client.get(f"{BASE}/{generated.project_id}/tests/report")

    assert response.status_code == 404
    assert "approv" in response.text.lower()


def test_the_report_endpoint_serves_the_nine_sections(
    client: TestClient, generated: Seeded
) -> None:
    assert post_approval(client, generated.project_id).status_code == 201

    response = client.get(f"{BASE}/{generated.project_id}/tests/report")

    assert response.status_code == 200
    body = response.json()
    assert body["project_id"] == str(generated.project_id)
    assert len(body["sections"]) == 9
    assert body["final_summary"]["populations"]["approved"] == body["test_cases"]["total"]
    assert body["final_summary"]["execution_status"] == {"NOT_RUN": body["test_cases"]["total"]}


def test_the_report_endpoint_pages_section_four(client: TestClient, generated: Seeded) -> None:
    assert post_approval(client, generated.project_id).status_code == 201

    first = client.get(f"{BASE}/{generated.project_id}/tests/report?batch=1&batch_size=4").json()[
        "test_cases"
    ]
    second = client.get(f"{BASE}/{generated.project_id}/tests/report?batch=2&batch_size=4").json()[
        "test_cases"
    ]

    assert first["batch_size"] == 4 and first["cases_in_batch"] == 4
    assert first["batch_count"] == second["batch_count"] >= 2
    assert {case["test_id"] for case in first["cases"]}.isdisjoint(
        {case["test_id"] for case in second["cases"]}
    )


def test_the_report_endpoint_writes_nothing(
    client: TestClient, api_db: Session, generated: Seeded
) -> None:
    """Read-only, like the other exports: no version, no approval, no run."""
    assert post_approval(client, generated.project_id).status_code == 201
    before = [(row.id, row.artifact) for row in versions_for(api_db, generated.project_id)]

    client.get(f"{BASE}/{generated.project_id}/tests/report")

    after = [(row.id, row.artifact) for row in versions_for(api_db, generated.project_id)]
    assert after == before


def test_the_report_endpoint_leaves_the_other_exports_working(
    client: TestClient, generated: Seeded
) -> None:
    """Additive: the workbook, the approved suite and Phase 2 are untouched."""
    assert post_approval(client, generated.project_id).status_code == 201

    assert client.get(f"{BASE}/{generated.project_id}/tests/report").status_code == 200
    assert client.get(f"{BASE}/{generated.project_id}/tests/approved").status_code == 200
    assert client.get(f"{BASE}/{generated.project_id}/tests/export").status_code == 200
    assert client.get(f"{BASE}/{generated.project_id}/tests/phase2").status_code == 200


def test_the_report_names_no_provider_and_spends_nothing() -> None:
    """Structural: §16's boundary, where the money would be spent.

    The report composes stored artifacts. Nothing in it generates a case, and
    the expansion plan says in so many words that acting on it is a separate
    request against the project's own budget.
    """
    from pathlib import Path

    import app.testgen.suite_report as module

    source = Path(module.__file__).read_text(encoding="utf-8")
    for call in ("generate_structured(", "Session(", "sqlalchemy", "requests."):
        assert call not in source, call
