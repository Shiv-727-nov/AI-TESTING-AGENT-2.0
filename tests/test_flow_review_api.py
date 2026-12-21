"""Human flow review API tests (M4).

No provider is involved anywhere: review is decided by rules, so unlike the M3
API tests there is no `FakeProvider` and no `get_flow_service` override. A test
below asserts that an edit records no `llm_calls` row at all.

The session fixture joins the outer test transaction with
`join_transaction_mode="create_savepoint"`, exactly as `tests/test_flow_api.py`
does, so the router's real `db.commit()` is exercised for what it is while
still being rolled back at teardown.
"""

import sys
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.api.v1.review import get_review_service
from app.db import get_db
from app.flow.review_service import DEFAULT_ACTOR, FlowReviewService
from app.flow.schemas import FlowEditRequest, FlowVersionDetail
from app.main import create_app
from app.models import (
    ApprovalRecord,
    Document,
    FlowVersion,
    LLMCall,
    ProcessingRun,
    Project,
    SourceSegment,
    Website,
)
from app.models.enums import ArtifactOrigin
from app.schemas.flow import Flow
from tests.flow_fixtures import (
    canonical_flow,
    edit_adding_ref,
    edit_adding_unsourced_screen,
    edit_dropping_inherited_ref,
    edit_reducing_inherited_refs,
    edit_removing_a_rule,
    edit_renaming_a_screen,
    edit_request_payload,
    flow_other_project_ref,
    flow_unknown_ref,
    ingested_segments,
    parent_with_two_refs,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DOC_ID = uuid.UUID("7f3a91cd-0000-4000-8000-000000000001")
BASE = "/api/v1/projects"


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
def project(api_db: Session) -> uuid.UUID:
    website = Website(name=f"Site {uuid.uuid4().hex[:8]}", base_url="https://example.test")
    row = Project(website=website, name="Authentication Screens", description="Login flows")
    api_db.add(row)
    api_db.flush()
    return row.id


@pytest.fixture
def seeded(api_db: Session, project: uuid.UUID) -> uuid.UUID:
    """A project with the documents and segments the canonical flow cites."""
    document = Document(
        id=DOC_ID,
        project_id=project,
        filename="login.txt",
        source_type="text",
        storage_path="inline://test/login.txt",
        metadata_={},
    )
    api_db.add(document)
    api_db.flush()
    for segment in ingested_segments():
        api_db.add(
            SourceSegment(
                document_id=document.id,
                segment_id=segment.segment_id,
                text=segment.text,
                source_type=segment.source_type.value,
                page=segment.page,
                start_time=segment.start_time,
                end_time=segment.end_time,
                ordinal=segment.ordinal,
                metadata_=segment.metadata,
            )
        )
    api_db.flush()
    return project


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
    """An existing flow version, written directly rather than generated."""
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


@pytest.fixture
def reviewable(api_db: Session, seeded: uuid.UUID) -> uuid.UUID:
    """A project whose current flow (version 1) is ready to be edited."""
    seed_version(api_db, seeded)
    return seeded


def build_client(api_db: Session, service: FlowReviewService | None = None) -> TestClient:
    app = create_app()
    app.dependency_overrides[get_db] = lambda: api_db
    if service is not None:
        app.dependency_overrides[get_review_service] = lambda: service
    return TestClient(app)


@pytest.fixture
def client(api_db: Session) -> Iterator[TestClient]:
    with build_client(api_db) as test_client:
        yield test_client


def versions_of(session: Session, project_id: uuid.UUID) -> list[FlowVersion]:
    return list(
        session.execute(
            sa.select(FlowVersion)
            .where(FlowVersion.project_id == project_id)
            .order_by(FlowVersion.version_no)
        ).scalars()
    )


def payload(flow: Flow, base_version_no: int = 1, **overrides: object) -> dict[str, object]:
    return edit_request_payload(flow, base_version_no, **overrides)


# --- 1/2. a successful edit -----------------------------------------------------------


def test_successful_edit_returns_201(client: TestClient, reviewable: uuid.UUID) -> None:
    response = client.post(
        f"{BASE}/{reviewable}/flow/versions", json=payload(edit_renaming_a_screen())
    )
    assert response.status_code == 201

    body = response.json()
    assert body["version_no"] == 2
    assert body["is_current"] is True
    assert body["origin"] == "human_edited"
    assert body["flow"]["screens"][0]["name"] == "Sign in"


def test_response_body_is_the_flow_version_detail_contract(
    client: TestClient, reviewable: uuid.UUID
) -> None:
    body = client.post(
        f"{BASE}/{reviewable}/flow/versions", json=payload(edit_renaming_a_screen())
    ).json()

    assert set(body) == set(FlowVersionDetail.model_fields)
    assert body["screen_count"] == 2
    assert body["cited_segment_count"] == 8
    assert FlowVersionDetail.model_validate(body).flow == edit_renaming_a_screen()


def test_successful_edit_persists_and_promotes_the_version(
    client: TestClient, api_db: Session, reviewable: uuid.UUID
) -> None:
    body = client.post(
        f"{BASE}/{reviewable}/flow/versions", json=payload(edit_renaming_a_screen())
    ).json()

    rows = versions_of(api_db, reviewable)
    assert [row.version_no for row in rows] == [1, 2]
    assert str(rows[1].id) == body["id"]
    assert (rows[0].is_current, rows[1].is_current) == (False, True)
    assert rows[1].origin is ArtifactOrigin.HUMAN_EDITED


def test_response_carries_the_lineage(
    client: TestClient, api_db: Session, reviewable: uuid.UUID
) -> None:
    parent = versions_of(api_db, reviewable)[0]
    body = client.post(
        f"{BASE}/{reviewable}/flow/versions", json=payload(edit_renaming_a_screen())
    ).json()

    assert body["parent_version_id"] == str(parent.id)


def test_created_by_is_honoured(client: TestClient, reviewable: uuid.UUID) -> None:
    body = client.post(
        f"{BASE}/{reviewable}/flow/versions",
        json=payload(edit_renaming_a_screen(), created_by="reviewer@example.com"),
    ).json()
    assert body["created_by"] == "reviewer@example.com"


def test_an_unattributed_edit_is_not_credited_to_the_ai(
    client: TestClient, reviewable: uuid.UUID
) -> None:
    body = client.post(
        f"{BASE}/{reviewable}/flow/versions", json=payload(edit_renaming_a_screen())
    ).json()
    assert body["created_by"] == DEFAULT_ACTOR
    assert not body["created_by"].startswith("ai:")


@pytest.mark.parametrize(
    "builder",
    [edit_renaming_a_screen, edit_adding_ref, edit_adding_unsourced_screen, edit_removing_a_rule],
)
def test_legitimate_edits_are_accepted(
    client: TestClient, reviewable: uuid.UUID, builder: object
) -> None:
    response = client.post(f"{BASE}/{reviewable}/flow/versions", json=payload(builder()))  # type: ignore[operator]
    assert response.status_code == 201


def test_the_edit_is_visible_through_the_m3_read_endpoints(
    client: TestClient, reviewable: uuid.UUID
) -> None:
    """The write really committed: M3's readers see the new current version."""
    client.post(f"{BASE}/{reviewable}/flow/versions", json=payload(edit_renaming_a_screen()))

    current = client.get(f"{BASE}/{reviewable}/flow").json()
    assert current["version_no"] == 2
    assert current["origin"] == "human_edited"
    assert [v["version_no"] for v in client.get(f"{BASE}/{reviewable}/flow/versions").json()] == [
        1,
        2,
    ]


def test_successive_edits_chain(client: TestClient, reviewable: uuid.UUID) -> None:
    first = client.post(
        f"{BASE}/{reviewable}/flow/versions", json=payload(edit_renaming_a_screen(), 1)
    ).json()
    second = client.post(
        f"{BASE}/{reviewable}/flow/versions", json=payload(edit_adding_ref(), 2)
    ).json()

    assert (first["version_no"], second["version_no"]) == (2, 3)
    assert second["parent_version_id"] == first["id"]


# --- 3. invalid traceability -> 422 ------------------------------------------------------


def test_an_edit_dropping_an_inherited_ref_is_422(
    client: TestClient, reviewable: uuid.UUID
) -> None:
    response = client.post(
        f"{BASE}/{reviewable}/flow/versions", json=payload(edit_dropping_inherited_ref())
    )
    assert response.status_code == 422

    detail = response.json()["detail"]
    assert detail["code"] == "traceability_error"
    assert detail["details"]["problem_kinds"] == {"dropped_refs": 1}
    assert detail["details"]["problems"][0]["path"] == "screens[0].elements[0]"


def test_an_edit_reducing_inherited_refs_is_422(
    client: TestClient, api_db: Session, seeded: uuid.UUID
) -> None:
    seed_version(api_db, seeded, parent_with_two_refs())
    response = client.post(
        f"{BASE}/{seeded}/flow/versions", json=payload(edit_reducing_inherited_refs())
    )
    assert response.status_code == 422


@pytest.mark.parametrize("builder", [flow_unknown_ref, flow_other_project_ref])
def test_an_edit_citing_an_unusable_segment_is_422(
    client: TestClient, reviewable: uuid.UUID, builder: object
) -> None:
    response = client.post(f"{BASE}/{reviewable}/flow/versions", json=payload(builder()))  # type: ignore[operator]
    assert response.status_code == 422
    assert "unknown_segment" in response.json()["detail"]["details"]["problem_kinds"]


@pytest.mark.parametrize(
    "body",
    [
        {"flow": canonical_flow().model_dump(mode="json")},  # no base_version_no
        {"base_version_no": 1},  # no flow
        {"flow": canonical_flow().model_dump(mode="json"), "base_version_no": 0},
        {"flow": {"name": "broken"}, "base_version_no": 1},  # not a valid Flow
        {**edit_request_payload(canonical_flow()), "patch": []},  # extra keys forbidden
        {**edit_request_payload(canonical_flow()), "created_by": ""},
    ],
)
def test_a_malformed_request_is_422(
    client: TestClient, reviewable: uuid.UUID, body: dict[str, object]
) -> None:
    assert client.post(f"{BASE}/{reviewable}/flow/versions", json=body).status_code == 422


# --- 4. stale base version -> 409 ----------------------------------------------------------


def test_a_stale_base_version_is_409(
    client: TestClient, api_db: Session, seeded: uuid.UUID
) -> None:
    first = seed_version(api_db, seeded, version_no=1, is_current=False)
    seed_version(api_db, seeded, version_no=2, parent_version_id=first.id, is_current=True)

    response = client.post(
        f"{BASE}/{seeded}/flow/versions", json=payload(edit_renaming_a_screen(), 1)
    )
    assert response.status_code == 409

    detail = response.json()["detail"]
    assert detail["code"] == "version_conflict"
    assert detail["details"] == {"base_version_no": 1, "current_version_no": 2}


def test_a_second_reviewer_editing_the_same_base_is_409(
    client: TestClient, reviewable: uuid.UUID
) -> None:
    """Two reviewers both editing version 1: the first wins, the second is told."""
    assert (
        client.post(
            f"{BASE}/{reviewable}/flow/versions", json=payload(edit_renaming_a_screen(), 1)
        ).status_code
        == 201
    )
    assert (
        client.post(
            f"{BASE}/{reviewable}/flow/versions", json=payload(edit_adding_ref(), 1)
        ).status_code
        == 409
    )


# --- 5/6. unknown project and version -> 404 --------------------------------------------------


def test_an_unknown_project_is_404(client: TestClient) -> None:
    missing = uuid.uuid4()
    response = client.post(
        f"{BASE}/{missing}/flow/versions", json=payload(edit_renaming_a_screen())
    )
    assert response.status_code == 404
    assert str(missing) in response.json()["detail"]


def test_an_unknown_base_version_is_404(client: TestClient, reviewable: uuid.UUID) -> None:
    response = client.post(
        f"{BASE}/{reviewable}/flow/versions", json=payload(edit_renaming_a_screen(), 99)
    )
    assert response.status_code == 404
    assert "no flow version 99" in response.json()["detail"]


def test_a_project_with_no_flow_is_404(client: TestClient, seeded: uuid.UUID) -> None:
    response = client.post(f"{BASE}/{seeded}/flow/versions", json=payload(edit_renaming_a_screen()))
    assert response.status_code == 404


def test_another_projects_version_is_404(
    client: TestClient, api_db: Session, seeded: uuid.UUID
) -> None:
    """Version numbers restart per project, so resolution must be scoped."""
    other = Project(
        website=Website(name=f"Other {uuid.uuid4().hex[:8]}", base_url="https://other.test"),
        name="Other project",
    )
    api_db.add(other)
    api_db.flush()
    seed_version(api_db, other.id)

    response = client.post(f"{BASE}/{seeded}/flow/versions", json=payload(edit_renaming_a_screen()))
    assert response.status_code == 404
    assert versions_of(api_db, other.id)[0].is_current is True


# --- 7. the service is reached through the dependency ---------------------------------------------


class RecordingReviewService(FlowReviewService):
    """The real service, with the call recorded."""

    def __init__(self) -> None:
        self.calls: list[tuple[uuid.UUID, FlowEditRequest]] = []

    def submit_edit(  # type: ignore[override]
        self, session: Session, *, project_id: uuid.UUID, request: FlowEditRequest
    ) -> FlowVersionDetail:
        self.calls.append((project_id, request))
        return super().submit_edit(session, project_id=project_id, request=request)


def test_the_router_calls_the_service_through_the_dependency(
    api_db: Session, reviewable: uuid.UUID
) -> None:
    service = RecordingReviewService()
    with build_client(api_db, service) as client:
        response = client.post(
            f"{BASE}/{reviewable}/flow/versions",
            json=payload(edit_renaming_a_screen(), created_by="reviewer@example.com"),
        )

    assert response.status_code == 201
    assert len(service.calls) == 1

    project_id, request = service.calls[0]
    assert project_id == reviewable
    assert isinstance(request, FlowEditRequest)
    assert request.base_version_no == 1
    assert request.created_by == "reviewer@example.com"
    assert request.flow == edit_renaming_a_screen()


def test_the_default_dependency_is_the_real_review_service() -> None:
    assert isinstance(get_review_service(), FlowReviewService)


# --- 8. no LLM is involved -------------------------------------------------------------------------


def test_an_edit_records_no_llm_call_or_processing_run(
    client: TestClient, api_db: Session, reviewable: uuid.UUID
) -> None:
    client.post(f"{BASE}/{reviewable}/flow/versions", json=payload(edit_renaming_a_screen()))

    calls = api_db.execute(
        sa.select(sa.func.count())
        .select_from(LLMCall.__table__)
        .where(LLMCall.project_id == reviewable)
    ).scalar_one()
    runs = api_db.execute(
        sa.select(sa.func.count())
        .select_from(ProcessingRun.__table__)
        .where(ProcessingRun.project_id == reviewable)
    ).scalar_one()
    assert (calls, runs) == (0, 0)


def test_no_vendor_sdk_is_imported_by_the_review_api(
    client: TestClient, reviewable: uuid.UUID
) -> None:
    """Handling an edit must not pull in a provider SDK."""
    client.post(f"{BASE}/{reviewable}/flow/versions", json=payload(edit_renaming_a_screen()))
    assert "anthropic" not in sys.modules


# --- 9. failed edits persist nothing -----------------------------------------------------------------


@pytest.mark.parametrize(
    "builder", [edit_dropping_inherited_ref, flow_unknown_ref, flow_other_project_ref]
)
def test_a_rejected_edit_creates_no_version(
    client: TestClient, api_db: Session, reviewable: uuid.UUID, builder: object
) -> None:
    response = client.post(f"{BASE}/{reviewable}/flow/versions", json=payload(builder()))  # type: ignore[operator]
    assert response.status_code == 422

    rows = versions_of(api_db, reviewable)
    assert [row.version_no for row in rows] == [1]
    assert rows[0].is_current is True, "the parent keeps its promotion"
    assert Flow.model_validate(rows[0].artifact) == canonical_flow()


def test_a_conflict_creates_no_version(
    client: TestClient, api_db: Session, seeded: uuid.UUID
) -> None:
    first = seed_version(api_db, seeded, version_no=1, is_current=False)
    seed_version(api_db, seeded, version_no=2, parent_version_id=first.id, is_current=True)

    assert (
        client.post(
            f"{BASE}/{seeded}/flow/versions", json=payload(edit_renaming_a_screen(), 1)
        ).status_code
        == 409
    )
    assert [row.version_no for row in versions_of(api_db, seeded)] == [1, 2]


def test_a_404_creates_no_version(
    client: TestClient, api_db: Session, reviewable: uuid.UUID
) -> None:
    client.post(f"{BASE}/{reviewable}/flow/versions", json=payload(edit_renaming_a_screen(), 99))
    assert [row.version_no for row in versions_of(api_db, reviewable)] == [1]


def test_a_corrupt_stored_artifact_is_not_reported_as_not_found(
    api_db: Session, seeded: uuid.UUID
) -> None:
    """The router maps domain errors by type, never by catching `ValueError`.

    `pydantic.ValidationError` *is* a `ValueError`, so a blanket catch would
    turn an unreadable stored artifact into a misleading 404. It must fail
    loudly instead.
    """
    api_db.add(
        FlowVersion(
            project_id=seeded,
            version_no=1,
            origin=ArtifactOrigin.AI_GENERATED,
            artifact={"name": "not a flow"},
            created_by="ai:claude-opus-5",
            is_current=True,
        )
    )
    api_db.flush()

    with build_client(api_db) as client, pytest.raises(ValidationError):
        client.post(f"{BASE}/{seeded}/flow/versions", json=payload(edit_renaming_a_screen()))


def test_errors_leak_no_source_text_or_secrets(client: TestClient, reviewable: uuid.UUID) -> None:
    raw = client.post(
        f"{BASE}/{reviewable}/flow/versions", json=payload(edit_dropping_inherited_ref())
    ).text

    assert "Login Screen" not in raw, "source text must not reach the client"
    assert "Traceback" not in raw
    assert "sk-ant" not in raw


# --- layering ----------------------------------------------------------------------------------------


def test_the_router_duplicates_no_service_logic() -> None:
    """Mirrors M3's `test_router_does_not_duplicate_reconstruction_logic`.

    `get_version` and `Project` are on the list because the router must not
    resolve the project or the base version itself: the service already does,
    and a second lookup is the duplication this module exists to avoid.
    """
    source = (PROJECT_ROOT / "app" / "api" / "v1" / "review.py").read_text(encoding="utf-8")
    for duplicated in (
        "FlowVersion(",
        "check_edit",
        "validate_edit",
        "check_traceability",
        "append_version",
        "dropped_ref_problems",
        "get_version",
        "Project",
    ):
        assert duplicated not in source, f"{duplicated} belongs to the service, not the router"


def test_the_router_commits_once_per_write_endpoint() -> None:
    """The module's two writes — an edit and an approval — commit exactly once
    each; the read endpoint never does."""
    source = (PROJECT_ROOT / "app" / "api" / "v1" / "review.py").read_text(encoding="utf-8")
    assert source.count("db.commit()") == 2


def test_openapi_documents_the_review_endpoint(client: TestClient) -> None:
    paths = client.get("/openapi.json").json()["paths"]
    endpoint = paths[f"{BASE}/{{project_id}}/flow/versions"]

    assert "post" in endpoint, "the edit endpoint must be documented"
    assert "get" in endpoint, "M3's version listing must still be documented"
    assert endpoint["post"]["tags"] == ["review"]
    assert "201" in endpoint["post"]["responses"]


def test_the_m3_endpoints_are_unaffected(client: TestClient) -> None:
    paths = client.get("/openapi.json").json()["paths"]
    assert {
        f"{BASE}/{{project_id}}/process",
        f"{BASE}/{{project_id}}/flow",
        f"{BASE}/{{project_id}}/flow/versions",
        f"{BASE}/{{project_id}}/flow/versions/{{version_no}}",
    } <= set(paths)
    assert client.get("/health").status_code == 200


# --- POST /flow/validate: the dry run -------------------------------------------
#
# Until this endpoint existed, the only way to learn whether an edit was
# acceptable was to attempt the save and read the 422 - so a reviewer could not
# check work in progress without trying to commit it. These pin the three things
# that make the dry run trustworthy: it reaches the same verdict the save would,
# it writes nothing, and a failing candidate is a successful request.


def validate_payload(flow: Flow, base_version_no: int = 1) -> dict[str, Any]:
    """The validation body: the edit body without the actor."""
    return {"flow": flow.model_dump(mode="json"), "base_version_no": base_version_no}


def test_validating_a_clean_edit_is_ok(client: TestClient, reviewable: uuid.UUID) -> None:
    response = client.post(
        f"{BASE}/{reviewable}/flow/validate", json=validate_payload(edit_renaming_a_screen())
    )

    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is True
    assert body["base_version_no"] == 1
    assert body["report"]["ok"] is True
    assert body["report"]["problems"] == []
    assert body["report"]["origin"] == "human_edited"


def test_a_failing_candidate_is_a_200_with_the_problems(
    client: TestClient, api_db: Session, seeded: uuid.UUID
) -> None:
    """Finding problems is this endpoint succeeding, not failing.

    The save path answers the same candidate with 422, because there the
    problems are a refusal. Here they are the result that was asked for, so a
    review UI can validate freely without treating an ordinary editing state as
    an error.
    """
    seed_version(api_db, seeded, parent_with_two_refs())

    response = client.post(
        f"{BASE}/{seeded}/flow/validate",
        json=validate_payload(edit_reducing_inherited_refs()),
    )

    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is False
    assert body["report"]["ok"] is False
    kinds = {problem["kind"] for problem in body["report"]["problems"]}
    assert "dropped_refs" in kinds
    # Actionable for a UI: every problem names where it is.
    assert all(problem["path"] for problem in body["report"]["problems"])
    assert all(problem["detail"] for problem in body["report"]["problems"])


def test_the_dry_run_and_the_save_agree_on_the_same_candidate(
    client: TestClient, api_db: Session, seeded: uuid.UUID
) -> None:
    """The property that makes the endpoint worth having at all.

    A reviewer must not be told "valid" by one route and refused by the other,
    so both run the same `check_edit` against the same parent and the same
    project-owned ids.
    """
    seed_version(api_db, seeded, parent_with_two_refs())
    candidate = validate_payload(edit_reducing_inherited_refs())

    dry_run = client.post(f"{BASE}/{seeded}/flow/validate", json=candidate)
    save = client.post(
        f"{BASE}/{seeded}/flow/versions",
        json={**candidate, "created_by": "reviewer"},
    )

    assert dry_run.json()["ok"] is False
    assert save.status_code == 422, "the save refuses what the dry run rejected"
    refused = save.json()["detail"]["details"]["problem_kinds"]
    rejected = {p["kind"] for p in dry_run.json()["report"]["problems"]}
    assert set(refused) == rejected, "the same problem kinds, by both routes"


def test_validating_writes_nothing(
    client: TestClient, api_db: Session, reviewable: uuid.UUID
) -> None:
    """No version, no approval, no run, no provider call."""
    before = api_db.execute(
        sa.select(sa.func.count())
        .select_from(FlowVersion)
        .where(FlowVersion.project_id == reviewable)
    ).scalar()

    client.post(
        f"{BASE}/{reviewable}/flow/validate", json=validate_payload(edit_renaming_a_screen())
    )

    after = api_db.execute(
        sa.select(sa.func.count())
        .select_from(FlowVersion)
        .where(FlowVersion.project_id == reviewable)
    ).scalar()
    assert after == before == 1, "validating created no version"
    assert (
        api_db.execute(
            sa.select(sa.func.count())
            .select_from(ApprovalRecord)
            .where(ApprovalRecord.project_id == reviewable)
        ).scalar()
        == 0
    ), "and approved nothing"
    assert api_db.execute(sa.select(sa.func.count()).select_from(ProcessingRun)).scalar() == 0
    assert api_db.execute(sa.select(sa.func.count()).select_from(LLMCall)).scalar() == 0


def test_validating_leaves_the_current_version_untouched(
    client: TestClient, api_db: Session, reviewable: uuid.UUID
) -> None:
    row = api_db.execute(
        sa.select(FlowVersion).where(FlowVersion.project_id == reviewable)
    ).scalar_one()
    before = (row.artifact, row.is_current, row.origin, row.version_no)

    client.post(f"{BASE}/{reviewable}/flow/validate", json=validate_payload(edit_removing_a_rule()))

    api_db.refresh(row)
    assert (row.artifact, row.is_current, row.origin, row.version_no) == before


def test_validating_against_a_stale_base_version_is_409(
    client: TestClient, api_db: Session, seeded: uuid.UUID
) -> None:
    """A verdict against a superseded parent would answer the wrong question."""
    seed_version(api_db, seeded, version_no=1, is_current=False)
    seed_version(api_db, seeded, version_no=2, is_current=True)

    response = client.post(
        f"{BASE}/{seeded}/flow/validate",
        json=validate_payload(edit_renaming_a_screen(), base_version_no=1),
    )

    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "version_conflict"


def test_an_unknown_version_is_404(client: TestClient, reviewable: uuid.UUID) -> None:
    response = client.post(
        f"{BASE}/{reviewable}/flow/validate",
        json=validate_payload(edit_renaming_a_screen(), base_version_no=99),
    )
    assert response.status_code == 404


def test_validating_in_an_unknown_project_is_404(client: TestClient) -> None:
    response = client.post(
        f"{BASE}/{uuid.uuid4()}/flow/validate",
        json=validate_payload(edit_renaming_a_screen()),
    )
    assert response.status_code == 404


def test_a_segment_from_another_project_is_reported_not_accepted(
    client: TestClient, reviewable: uuid.UUID
) -> None:
    """Project-scoped evidence resolution holds on the dry run too."""
    response = client.post(
        f"{BASE}/{reviewable}/flow/validate",
        json=validate_payload(flow_other_project_ref()),
    )

    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is False
    assert "unknown_segment" in {p["kind"] for p in body["report"]["problems"]}


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"flow": {}, "base_version_no": 1},
        {"base_version_no": 1},
        {"flow": canonical_flow().model_dump(mode="json")},
        {"flow": canonical_flow().model_dump(mode="json"), "base_version_no": 0},
        # The actor is not part of this contract: validating is not an authored
        # act, so `extra="forbid"` refuses it.
        {
            "flow": canonical_flow().model_dump(mode="json"),
            "base_version_no": 1,
            "created_by": "reviewer",
        },
    ],
)
def test_a_malformed_validation_request_is_422(
    client: TestClient, reviewable: uuid.UUID, payload: dict[str, Any]
) -> None:
    response = client.post(f"{BASE}/{reviewable}/flow/validate", json=payload)
    assert response.status_code == 422
