"""Flow approval API tests (M4).

No provider is involved: approval is a recorded human decision, so there is no
`FakeProvider` and no `get_flow_service` override, and a test below asserts
that an approval writes no `llm_calls` row at all.

The session fixture joins the outer test transaction with
`join_transaction_mode="create_savepoint"`, exactly as `tests/test_flow_api.py`
does, so the router's real `db.commit()` is exercised for what it is while
still being rolled back at teardown.
"""

import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.api.v1.review import get_approval_service
from app.db import get_db
from app.flow.approval_service import FlowApprovalService
from app.flow.schemas import ApprovalRequest, ApprovalResponse, ApprovedFlowDetail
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
from app.models.enums import ApprovalAction, ArtifactOrigin, ArtifactType
from app.schemas.flow import Flow
from tests.flow_fixtures import (
    approval_payload,
    canonical_flow,
    edit_renaming_a_screen,
    edit_request_payload,
    flow_unknown_ref,
    ingested_segments,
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
    artifact: dict[str, object] | None = None,
) -> FlowVersion:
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
def approvable(api_db: Session, seeded: uuid.UUID) -> uuid.UUID:
    """A project whose current flow (version 1) is ready for a verdict."""
    seed_version(api_db, seeded)
    return seeded


def build_client(api_db: Session, service: FlowApprovalService | None = None) -> TestClient:
    app = create_app()
    app.dependency_overrides[get_db] = lambda: api_db
    if service is not None:
        app.dependency_overrides[get_approval_service] = lambda: service
    return TestClient(app)


@pytest.fixture
def client(api_db: Session) -> Iterator[TestClient]:
    with build_client(api_db) as test_client:
        yield test_client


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


# --- 1. a successful approval ------------------------------------------------------------


def test_successful_approval_returns_201(client: TestClient, approvable: uuid.UUID) -> None:
    response = client.post(f"{BASE}/{approvable}/flow/approvals", json=approval_payload())
    assert response.status_code == 201

    body = response.json()
    assert body["approval"]["action"] == "approved"
    assert body["approval"]["actor"] == "reviewer@example.com"
    assert body["approval"]["version_no"] == 1
    assert body["flow_version"]["version_no"] == 1


def test_response_body_is_the_approval_response_contract(
    client: TestClient, approvable: uuid.UUID
) -> None:
    body = client.post(
        f"{BASE}/{approvable}/flow/approvals", json=approval_payload(comment="ship it")
    ).json()

    assert set(body) == set(ApprovalResponse.model_fields)
    assert ApprovalResponse.model_validate(body).approval.comment == "ship it"
    assert body["approval"]["created_at"] is not None


def test_the_approval_row_is_persisted(
    client: TestClient, api_db: Session, approvable: uuid.UUID
) -> None:
    version = versions_of(api_db, approvable)[0]
    body = client.post(
        f"{BASE}/{approvable}/flow/approvals", json=approval_payload(comment="ok")
    ).json()

    rows = approvals_of(api_db, approvable)
    assert len(rows) == 1
    assert str(rows[0].id) == body["approval"]["id"]
    assert rows[0].project_id == approvable
    assert rows[0].artifact_version_id == version.id
    assert rows[0].artifact_type is ArtifactType.FLOW
    assert rows[0].action is ApprovalAction.APPROVED
    assert rows[0].actor == "reviewer@example.com"
    assert rows[0].comment == "ok"
    assert rows[0].created_at is not None


@pytest.mark.parametrize("action", ["approved", "rejected", "changes_requested"])
def test_every_verdict_is_accepted(client: TestClient, approvable: uuid.UUID, action: str) -> None:
    response = client.post(
        f"{BASE}/{approvable}/flow/approvals", json=approval_payload(action=action)
    )
    assert response.status_code == 201
    assert response.json()["approval"]["action"] == action


# --- 2. nothing else changes ----------------------------------------------------------------


def test_approval_changes_no_flow_version(
    client: TestClient, api_db: Session, approvable: uuid.UUID
) -> None:
    client.post(f"{BASE}/{approvable}/flow/approvals", json=approval_payload())

    rows = versions_of(api_db, approvable)
    assert [row.version_no for row in rows] == [1]
    api_db.refresh(rows[0])
    assert rows[0].artifact == canonical_flow().model_dump()
    assert rows[0].is_current is True
    assert rows[0].origin is ArtifactOrigin.AI_GENERATED


def test_approval_records_no_llm_call_or_processing_run(
    client: TestClient, api_db: Session, approvable: uuid.UUID
) -> None:
    client.post(f"{BASE}/{approvable}/flow/approvals", json=approval_payload())

    runs = api_db.execute(
        sa.select(sa.func.count())
        .select_from(ProcessingRun.__table__)
        .where(ProcessingRun.project_id == approvable)
    ).scalar_one()
    calls = api_db.execute(
        sa.select(sa.func.count())
        .select_from(LLMCall.__table__)
        .where(LLMCall.project_id == approvable)
    ).scalar_one()
    assert (runs, calls) == (0, 0)


# --- 3. unknown project and version -> 404 -------------------------------------------------------


def test_an_unknown_project_is_404(client: TestClient) -> None:
    missing = uuid.uuid4()
    response = client.post(f"{BASE}/{missing}/flow/approvals", json=approval_payload())
    assert response.status_code == 404
    assert str(missing) in response.json()["detail"]


def test_an_unknown_version_is_404(client: TestClient, approvable: uuid.UUID) -> None:
    response = client.post(
        f"{BASE}/{approvable}/flow/approvals", json=approval_payload(version_no=9)
    )
    assert response.status_code == 404
    assert "no flow version 9" in response.json()["detail"]


def test_a_project_with_no_flow_is_404(client: TestClient, seeded: uuid.UUID) -> None:
    assert (
        client.post(f"{BASE}/{seeded}/flow/approvals", json=approval_payload()).status_code == 404
    )


# --- 4. a superseded version -> 409 ------------------------------------------------------------------


def test_approving_a_superseded_version_is_409(
    client: TestClient, api_db: Session, seeded: uuid.UUID
) -> None:
    first = seed_version(api_db, seeded, version_no=1, is_current=False)
    seed_version(api_db, seeded, version_no=2, parent_version_id=first.id, is_current=True)

    response = client.post(f"{BASE}/{seeded}/flow/approvals", json=approval_payload(version_no=1))
    assert response.status_code == 409

    detail = response.json()["detail"]
    assert detail["code"] == "version_conflict"
    assert detail["details"] == {"version_no": 1, "current_version_no": 2}
    assert approvals_of(api_db, seeded) == []


def test_an_edit_supersedes_a_reviewers_version(
    client: TestClient, api_db: Session, approvable: uuid.UUID
) -> None:
    """A reviewer approving version 1 after someone edited it is told, rather
    than signing off an artifact that is no longer current."""
    client.post(
        f"{BASE}/{approvable}/flow/versions",
        json=edit_request_payload(edit_renaming_a_screen(), 1),
    )
    response = client.post(
        f"{BASE}/{approvable}/flow/approvals", json=approval_payload(version_no=1)
    )
    assert response.status_code == 409
    assert approvals_of(api_db, approvable) == []


# --- 5. invalid requests and artifacts ----------------------------------------------------------------


@pytest.mark.parametrize(
    "body",
    [
        {"action": "approved", "actor": "reviewer"},  # no version_no
        {"version_no": 1, "actor": "reviewer"},  # no action
        {"version_no": 1, "action": "approved"},  # no actor
        {"version_no": 0, "action": "approved", "actor": "r"},
        {"version_no": 1, "action": "merged", "actor": "r"},  # unknown action
        {"version_no": 1, "action": "approved", "actor": ""},
        {**approval_payload(), "extra": 1},  # extra keys forbidden
    ],
)
def test_a_malformed_request_is_422(
    client: TestClient, approvable: uuid.UUID, body: dict[str, object]
) -> None:
    assert client.post(f"{BASE}/{approvable}/flow/approvals", json=body).status_code == 422


def test_approving_an_untraceable_flow_is_422(
    client: TestClient, api_db: Session, seeded: uuid.UUID
) -> None:
    seed_version(api_db, seeded, flow_unknown_ref())

    response = client.post(f"{BASE}/{seeded}/flow/approvals", json=approval_payload())
    assert response.status_code == 422

    detail = response.json()["detail"]
    assert detail["code"] == "traceability_error"
    assert "unknown_segment" in detail["details"]["problem_kinds"]
    assert approvals_of(api_db, seeded) == []


def test_rejecting_an_untraceable_flow_is_allowed(
    client: TestClient, api_db: Session, seeded: uuid.UUID
) -> None:
    seed_version(api_db, seeded, flow_unknown_ref())

    response = client.post(
        f"{BASE}/{seeded}/flow/approvals", json=approval_payload(action="rejected")
    )
    assert response.status_code == 201
    assert len(approvals_of(api_db, seeded)) == 1


def test_a_corrupt_stored_artifact_is_not_approvable(api_db: Session, seeded: uuid.UUID) -> None:
    """It must fail loudly rather than be rubber-stamped — or be misreported as
    a missing version, which a blanket `ValueError` catch would do."""
    seed_version(api_db, seeded, artifact={"name": "not a flow"})

    with build_client(api_db) as client, pytest.raises(ValidationError):
        client.post(f"{BASE}/{seeded}/flow/approvals", json=approval_payload())

    assert approvals_of(api_db, seeded) == []


@pytest.mark.parametrize("action", ["rejected", "changes_requested"])
def test_a_corrupt_stored_artifact_can_still_be_rejected(
    client: TestClient, api_db: Session, seeded: uuid.UUID, action: str
) -> None:
    """Filing a verdict that endorses nothing may not depend on the artifact
    parsing; the summary reports zero counts for what nothing can read."""
    version = seed_version(api_db, seeded, artifact={"name": "not a flow"})

    response = client.post(f"{BASE}/{seeded}/flow/approvals", json=approval_payload(action=action))
    assert response.status_code == 201

    body = response.json()
    assert body["approval"]["action"] == action
    assert body["flow_version"]["id"] == str(version.id)
    assert body["flow_version"]["screen_count"] == 0

    rows = approvals_of(api_db, seeded)
    assert len(rows) == 1
    assert rows[0].artifact_version_id == version.id
    assert rows[0].action is ApprovalAction(action)


def test_errors_leak_no_source_text(client: TestClient, api_db: Session, seeded: uuid.UUID) -> None:
    seed_version(api_db, seeded, flow_unknown_ref())
    raw = client.post(f"{BASE}/{seeded}/flow/approvals", json=approval_payload()).text

    assert "Login Screen" not in raw, "source text must not reach the client"
    assert "Traceback" not in raw


# --- 6. repeated approval -------------------------------------------------------------------------------


def test_repeated_approval_appends_a_second_row(
    client: TestClient, api_db: Session, approvable: uuid.UUID
) -> None:
    """The audit log has no uniqueness constraint, so the second verdict is
    recorded rather than refused — no duplicate semantics are invented."""
    first = client.post(f"{BASE}/{approvable}/flow/approvals", json=approval_payload())
    second = client.post(f"{BASE}/{approvable}/flow/approvals", json=approval_payload())

    assert (first.status_code, second.status_code) == (201, 201)
    rows = approvals_of(api_db, approvable)
    assert len(rows) == 2
    assert rows[0].artifact_version_id == rows[1].artifact_version_id


# --- 7. the approved flow -------------------------------------------------------------------------------


def test_approved_flow_is_returned(client: TestClient, approvable: uuid.UUID) -> None:
    approval = client.post(
        f"{BASE}/{approvable}/flow/approvals", json=approval_payload(comment="ship it")
    ).json()

    response = client.get(f"{BASE}/{approvable}/flow/approved")
    assert response.status_code == 200

    body = response.json()
    assert set(body) == set(ApprovedFlowDetail.model_fields)
    assert body["version_no"] == 1
    assert body["approval"]["id"] == approval["approval"]["id"]
    assert body["flow"] == canonical_flow().model_dump(mode="json")


def test_approved_flow_survives_a_later_edit(client: TestClient, approvable: uuid.UUID) -> None:
    """What was approved stays approved: the current version moves on, the
    approved one does not."""
    client.post(f"{BASE}/{approvable}/flow/approvals", json=approval_payload())
    client.post(
        f"{BASE}/{approvable}/flow/versions",
        json=edit_request_payload(edit_renaming_a_screen(), 1),
    )

    approved = client.get(f"{BASE}/{approvable}/flow/approved").json()
    current = client.get(f"{BASE}/{approvable}/flow").json()

    assert approved["version_no"] == 1
    assert approved["is_current"] is False
    assert current["version_no"] == 2


def test_approved_flow_without_an_approval_is_404(
    client: TestClient, approvable: uuid.UUID
) -> None:
    response = client.get(f"{BASE}/{approvable}/flow/approved")
    assert response.status_code == 404
    assert "no approved flow" in response.json()["detail"]


def test_approved_flow_for_an_unknown_project_is_404(client: TestClient) -> None:
    assert client.get(f"{BASE}/{uuid.uuid4()}/flow/approved").status_code == 404


def test_reading_the_approved_flow_writes_nothing(
    client: TestClient, api_db: Session, approvable: uuid.UUID
) -> None:
    client.post(f"{BASE}/{approvable}/flow/approvals", json=approval_payload())
    before = len(approvals_of(api_db, approvable))

    client.get(f"{BASE}/{approvable}/flow/approved")

    assert len(approvals_of(api_db, approvable)) == before == 1


# --- 8. the router reaches the service through the dependency ---------------------------------------------


class RecordingApprovalService(FlowApprovalService):
    """The real service, with the call recorded."""

    def __init__(self) -> None:
        self.calls: list[tuple[uuid.UUID, ApprovalRequest]] = []

    def submit_approval(  # type: ignore[override]
        self, session: Session, *, project_id: uuid.UUID, request: ApprovalRequest
    ) -> ApprovalResponse:
        self.calls.append((project_id, request))
        return super().submit_approval(session, project_id=project_id, request=request)


def test_the_router_calls_the_service_through_the_dependency(
    api_db: Session, approvable: uuid.UUID
) -> None:
    service = RecordingApprovalService()
    with build_client(api_db, service) as client:
        response = client.post(
            f"{BASE}/{approvable}/flow/approvals",
            json=approval_payload(comment="via the dependency"),
        )

    assert response.status_code == 201
    assert len(service.calls) == 1

    project_id, request = service.calls[0]
    assert project_id == approvable
    assert isinstance(request, ApprovalRequest)
    assert request.version_no == 1
    assert request.actor == "reviewer@example.com"
    assert request.comment == "via the dependency"


def test_the_default_dependency_is_the_real_approval_service() -> None:
    assert isinstance(get_approval_service(), FlowApprovalService)


def test_the_router_duplicates_no_approval_logic() -> None:
    """Mirrors the edit endpoint's layering test: the audit row, the version
    lookup and the traceability gate all belong to the service."""
    source = (PROJECT_ROOT / "app" / "api" / "v1" / "review.py").read_text(encoding="utf-8")
    for duplicated in (
        "ApprovalRecord",
        "ArtifactType",
        "validate_traceability",
        "require_current_version",
        "allowed_segment_ids",
    ):
        assert duplicated not in source, f"{duplicated} belongs to the service, not the router"


def test_openapi_documents_the_approval_endpoints(client: TestClient) -> None:
    paths = client.get("/openapi.json").json()["paths"]

    assert "post" in paths[f"{BASE}/{{project_id}}/flow/approvals"]
    assert "get" in paths[f"{BASE}/{{project_id}}/flow/approved"]
    assert paths[f"{BASE}/{{project_id}}/flow/approvals"]["post"]["tags"] == ["review"]
