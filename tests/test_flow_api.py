"""Flow reconstruction API tests (M3, step 8).

The provider seam is always a `FakeProvider`, so no API key, no network and no
vendor SDK import — `tests/test_llm_base.py` asserts session-wide that
`anthropic` never reaches `sys.modules`.

The session fixture here joins the outer test transaction with
`join_transaction_mode="create_savepoint"`, so the router's real `db.commit()`
is exercised for what it is while still being rolled back at teardown. The
shared `db_session` fixture in `conftest.py` is left untouched.
"""

import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.api.v1.flow import get_flow_service
from app.config import Settings
from app.core.errors import LLMError
from app.db import get_db
from app.flow.completeness import OBSERVATION_INDEX, OBSERVATION_KIND, SCREEN_KEY
from app.flow.service import FlowReconstructionService
from app.main import create_app
from app.models import Document, FlowVersion, Project, SourceSegment, Website
from app.schemas.flow import Flow
from tests.fakes import FakeProvider
from tests.flow_fixtures import (
    canonical_flow,
    flow_missing_refs,
    ingested_segments,
    segment_id,
    without_stage_provenance,
)
from tests.test_flow_staged import WRONG_SCREEN_EDGE, canonical_draft, canonical_navigation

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


def build_client(api_db: Session, response: object = None) -> TestClient:
    app = create_app()
    app.dependency_overrides[get_db] = lambda: api_db
    if response is not None:
        provider = FakeProvider.always(response)
        # Single-call, explicitly. These tests script one whole `Flow` per call
        # and assert the router's behaviour around it; `flow_staged_generation`
        # now defaults to true, and `staged_client` below is what exercises
        # that path.
        app.dependency_overrides[get_flow_service] = lambda: FlowReconstructionService(
            provider=provider,
            settings=Settings(_env_file=None, flow_staged_generation=False),
        )
    return TestClient(app)


@pytest.fixture
def client(api_db: Session) -> Iterator[TestClient]:
    with build_client(api_db, canonical_flow()) as test_client:
        yield test_client


def versions_of(session: Session, project_id: uuid.UUID) -> list[FlowVersion]:
    return list(
        session.execute(
            sa.select(FlowVersion)
            .where(FlowVersion.project_id == project_id)
            .order_by(FlowVersion.version_no)
        ).scalars()
    )


# --- POST /process -------------------------------------------------------------


def test_successful_reconstruction_returns_201(client: TestClient, seeded: uuid.UUID) -> None:
    response = client.post(f"{BASE}/{seeded}/process", json={})
    assert response.status_code == 201

    body = response.json()
    assert body["status"] == "succeeded"
    assert body["flow_version"]["version_no"] == 1
    assert body["flow_version"]["is_current"] is True
    assert body["traceability"]["ok"] is True
    assert body["llm"]["provider"] == "fake"


def test_successful_reconstruction_persists_the_version(
    client: TestClient, api_db: Session, seeded: uuid.UUID
) -> None:
    body = client.post(f"{BASE}/{seeded}/process", json={}).json()
    rows = versions_of(api_db, seeded)
    assert len(rows) == 1
    assert str(rows[0].id) == body["flow_version"]["id"]


def test_document_ids_can_be_supplied(client: TestClient, seeded: uuid.UUID) -> None:
    response = client.post(f"{BASE}/{seeded}/process", json={"document_ids": [str(DOC_ID)]})
    assert response.status_code == 201


def test_created_by_is_kept_but_the_model_is_the_author(
    client: TestClient, seeded: uuid.UUID
) -> None:
    """Review item R-27: a generated flow is attributed to the model that wrote
    it; the person who asked is kept beside it, never in its place."""
    response = client.post(f"{BASE}/{seeded}/process", json={"created_by": "reviewer@example.com"})
    created_by = response.json()["flow_version"]["created_by"]
    assert created_by.startswith("ai:")
    assert "requested by reviewer@example.com" in created_by


@pytest.mark.parametrize(
    "payload",
    [
        {"document_ids": []},  # empty list is rejected by the contract
        {"created_by": ""},  # blank actor
        {"unknown_field": 1},  # extra keys are forbidden
        {"document_ids": ["not-a-uuid"]},
    ],
)
def test_invalid_request_is_422(
    client: TestClient, seeded: uuid.UUID, payload: dict[str, object]
) -> None:
    assert client.post(f"{BASE}/{seeded}/process", json=payload).status_code == 422


def test_unknown_project_is_404(client: TestClient) -> None:
    response = client.post(f"{BASE}/{uuid.uuid4()}/process", json={})
    assert response.status_code == 404
    assert "not found" in response.json()["detail"]


def test_foreign_document_ids_are_404(client: TestClient, seeded: uuid.UUID) -> None:
    response = client.post(f"{BASE}/{seeded}/process", json={"document_ids": [str(uuid.uuid4())]})
    assert response.status_code == 404
    assert "not found in project" in response.json()["detail"]


def test_provider_failure_is_502(api_db: Session, seeded: uuid.UUID) -> None:
    with build_client(api_db, LLMError("upstream exploded")) as client:
        response = client.post(f"{BASE}/{seeded}/process", json={})

    assert response.status_code == 502
    assert response.json()["detail"]["code"] == "llm_error"
    assert versions_of(api_db, seeded) == []


def test_a_failed_run_answers_with_a_classification_and_a_reference(
    api_db: Session, seeded: uuid.UUID
) -> None:
    """What the processing-failure page needs, and could not previously get.

    The classification existed - `app.diagnostics` - and was written only to
    the debug capture file. A browser got a message and a `details` dict it had
    to interpret by eye. Now the body carries the verdict itself, and the run
    id that names the telemetry and capture artifacts: the failed run's own
    database row is rolled back with the unit of work, so without it a report
    of a failure cannot be matched to the record of what happened.
    """
    with build_client(api_db, LLMError("upstream exploded")) as client:
        response = client.post(f"{BASE}/{seeded}/process", json={})

    details = response.json()["detail"]["details"]
    diagnostic = details["diagnostic"]
    assert set(diagnostic) == {
        "kind",
        "code",
        "failure_reason",
        "summary",
        "retryable",
        "repairable",
        "billed",
        "remediation",
        "evidence",
    }
    assert isinstance(diagnostic["retryable"], bool)
    assert isinstance(diagnostic["repairable"], bool)
    uuid.UUID(details["run_id"]), "a reference to the durable artifacts"


def test_the_failure_body_withholds_the_provider_request_metadata(
    api_db: Session, seeded: uuid.UUID
) -> None:
    """A browser gets the diagnosis; the deployment's own facts stay behind.

    `details["request"]` is the endpoint, the credential *mode* and the cloud
    project. No credential is in it and it is still not the caller's business;
    it remains in the telemetry file and in `processing_runs.error_details`.
    """
    failure = LLMError(
        "upstream exploded",
        details={
            "provider": "gemini",
            "request": {
                "endpoint": "vertex",
                "auth": "adc",
                "project": "some-cloud-project",
                "location": "global",
            },
        },
    )
    with build_client(api_db, failure) as client:
        response = client.post(f"{BASE}/{seeded}/process", json={})

    body = response.text
    assert "some-cloud-project" not in body
    assert "request" not in response.json()["detail"]["details"]
    assert response.json()["detail"]["details"]["provider"] == "gemini", "the rest stays"


def test_traceability_failure_is_422_with_diagnostics(api_db: Session, seeded: uuid.UUID) -> None:
    with build_client(api_db, flow_missing_refs()) as client:
        response = client.post(f"{BASE}/{seeded}/process", json={})

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["code"] == "traceability_error"
    assert detail["details"]["problems"][0]["kind"] == "missing_refs"
    assert versions_of(api_db, seeded) == []


def test_project_without_segments_is_422(client: TestClient, project: uuid.UUID) -> None:
    response = client.post(f"{BASE}/{project}/process", json={})
    assert response.status_code == 422
    assert "no source segments" in response.json()["detail"]["message"]


def test_errors_leak_no_secrets_or_source_text(api_db: Session, seeded: uuid.UUID) -> None:
    with build_client(api_db, flow_missing_refs()) as client:
        raw = client.post(f"{BASE}/{seeded}/process", json={}).text

    assert "Login Screen" not in raw, "source text must not reach the client"
    assert "SOURCE SEGMENTS" not in raw, "the prompt must not reach the client"
    assert "Traceback" not in raw
    assert "sk-ant" not in raw


# --- GET current flow ------------------------------------------------------------


def test_current_flow_is_returned(client: TestClient, seeded: uuid.UUID) -> None:
    client.post(f"{BASE}/{seeded}/process", json={})

    response = client.get(f"{BASE}/{seeded}/flow")
    assert response.status_code == 200

    body = response.json()
    assert body["is_current"] is True
    assert body["version_no"] == 1
    assert [screen["screen_id"] for screen in body["flow"]["screens"]] == ["login", "dashboard"]
    assert body["flow"]["schema_version"] == 1


def test_current_flow_reflects_the_newest_version(client: TestClient, seeded: uuid.UUID) -> None:
    client.post(f"{BASE}/{seeded}/process", json={})
    client.post(f"{BASE}/{seeded}/process", json={})

    assert client.get(f"{BASE}/{seeded}/flow").json()["version_no"] == 2


def test_no_current_flow_is_404(client: TestClient, seeded: uuid.UUID) -> None:
    response = client.get(f"{BASE}/{seeded}/flow")
    assert response.status_code == 404
    assert "no current flow" in response.json()["detail"]


def test_current_flow_for_unknown_project_is_404(client: TestClient) -> None:
    assert client.get(f"{BASE}/{uuid.uuid4()}/flow").status_code == 404


def test_a_refused_run_leaves_the_project_with_no_current_flow(
    api_db: Session, seeded: uuid.UUID
) -> None:
    """The 404 a polling client sees after a failed run is the correct answer.

    Reported as a defect - the UI requesting this path over and over and being
    404'd - and it is not one. A refused reconstruction rolls back whole, so
    there is no version to serve and inventing an empty flow would be worse
    than saying so. Pinned here because the route and the rollback together are
    what make the 404 truthful.
    """
    with build_client(api_db, flow_missing_refs()) as client:
        assert client.post(f"{BASE}/{seeded}/process", json={}).status_code == 422

        response = client.get(f"{BASE}/{seeded}/flow")

    assert response.status_code == 404
    assert str(seeded) in response.json()["detail"], "the body names the project"
    assert versions_of(api_db, seeded) == []


def test_a_failed_run_does_not_hide_the_flow_that_was_already_current(
    api_db: Session, seeded: uuid.UUID
) -> None:
    """The other half of the YTM question, and the one that would be a defect.

    "A failed run leaves no flow" and "a failed run hides the flow that was
    already there" look the same from a `404` and are not the same thing. The
    first is correct and `test_a_refused_run_leaves_the_project_with_no_current_flow`
    pins it. This pins the second: after a run succeeds and a later run fails,
    the project still serves the same version, `is_current` still points at it,
    and the history has gained nothing.

    It matters because the failure path now *writes*: a failed run is given a
    terminal state and its project's status is restored (see
    `app.flow.checkpoints.CheckpointStore.record_run_failed`). Both are
    conditional and neither touches `flow_versions`, which is what this
    asserts rather than assumes.
    """
    with build_client(api_db, canonical_flow()) as good:
        assert good.post(f"{BASE}/{seeded}/process", json={}).status_code == 201

    with build_client(api_db, canonical_flow()) as reader:
        before = reader.get(f"{BASE}/{seeded}/flow").json()
    assert before["version_no"] == 1

    with build_client(api_db, LLMError("the provider refused the request")) as bad:
        assert bad.post(f"{BASE}/{seeded}/process", json={}).status_code == 502

    with build_client(api_db, canonical_flow()) as reader:
        after = reader.get(f"{BASE}/{seeded}/flow")
        history = reader.get(f"{BASE}/{seeded}/flow/versions").json()

    assert after.status_code == 200, "the approved flow is still served"
    assert after.json()["id"] == before["id"], "and it is the same version"
    assert [version["version_no"] for version in history] == [1]
    assert [version["is_current"] for version in history] == [True]

    rows = versions_of(api_db, seeded)
    assert len(rows) == 1 and rows[0].is_current


# --- GET versions -------------------------------------------------------------------


def test_versions_are_listed_oldest_first(client: TestClient, seeded: uuid.UUID) -> None:
    for _ in range(3):
        client.post(f"{BASE}/{seeded}/process", json={})

    body = client.get(f"{BASE}/{seeded}/flow/versions").json()
    assert [version["version_no"] for version in body] == [1, 2, 3]
    assert [version["is_current"] for version in body] == [False, False, True]


def test_version_summaries_carry_lineage_and_counts(client: TestClient, seeded: uuid.UUID) -> None:
    client.post(f"{BASE}/{seeded}/process", json={})
    client.post(f"{BASE}/{seeded}/process", json={})

    first, second = client.get(f"{BASE}/{seeded}/flow/versions").json()
    assert first["parent_version_id"] is None
    assert second["parent_version_id"] == first["id"]
    assert second["screen_count"] == 2
    assert second["cited_segment_count"] == 8


def test_version_list_omits_the_artifact(client: TestClient, seeded: uuid.UUID) -> None:
    client.post(f"{BASE}/{seeded}/process", json={})
    [version] = client.get(f"{BASE}/{seeded}/flow/versions").json()
    assert "flow" not in version


def test_empty_version_history_is_an_empty_list(client: TestClient, seeded: uuid.UUID) -> None:
    assert client.get(f"{BASE}/{seeded}/flow/versions").json() == []


def test_versions_for_unknown_project_is_404(client: TestClient) -> None:
    assert client.get(f"{BASE}/{uuid.uuid4()}/flow/versions").status_code == 404


# --- GET one version -------------------------------------------------------------------


def test_specific_version_is_returned(client: TestClient, seeded: uuid.UUID) -> None:
    client.post(f"{BASE}/{seeded}/process", json={})
    client.post(f"{BASE}/{seeded}/process", json={})

    body = client.get(f"{BASE}/{seeded}/flow/versions/1").json()
    assert body["version_no"] == 1
    assert body["is_current"] is False
    assert body["flow"]["name"] == "User login"


def test_specific_version_artifact_round_trips(client: TestClient, seeded: uuid.UUID) -> None:
    client.post(f"{BASE}/{seeded}/process", json={})
    body = client.get(f"{BASE}/{seeded}/flow/versions/1").json()
    # Equal apart from the stage history a real run records and a fixture
    # cannot; that the history is there is asserted below.
    assert without_stage_provenance(body["flow"]) == without_stage_provenance(
        canonical_flow().model_dump(mode="json")
    )
    assert all(
        ref["asserted_by"] for rule in body["flow"]["rules"] for ref in rule["source_refs"]
    ), "every citation names the stage that asserted it"
    assert segment_id(0) in str(body["flow"])


def test_unknown_version_is_404(client: TestClient, seeded: uuid.UUID) -> None:
    client.post(f"{BASE}/{seeded}/process", json={})
    response = client.get(f"{BASE}/{seeded}/flow/versions/99")
    assert response.status_code == 404
    assert "no flow version 99" in response.json()["detail"]


def test_specific_version_for_unknown_project_is_404(client: TestClient) -> None:
    assert client.get(f"{BASE}/{uuid.uuid4()}/flow/versions/1").status_code == 404


# --- layering ----------------------------------------------------------------------------


def test_router_does_not_duplicate_reconstruction_logic() -> None:
    source = (PROJECT_ROOT / "app" / "api" / "v1" / "flow.py").read_text(encoding="utf-8")
    for duplicated in (
        "generate_structured",
        "validate_traceability",
        "build_flow_prompt",
        "FlowVersion(",
        "ProcessingRun(",
        "LLMCall(",
    ):
        assert duplicated not in source, f"{duplicated} belongs to the service, not the router"


def test_router_commits_exactly_once_and_only_on_write() -> None:
    source = (PROJECT_ROOT / "app" / "api" / "v1" / "flow.py").read_text(encoding="utf-8")
    assert source.count("db.commit()") == 1, "only the write endpoint may commit"


def test_read_endpoints_do_not_write(client: TestClient, seeded: uuid.UUID) -> None:
    client.post(f"{BASE}/{seeded}/process", json={})
    before = len(versions_of(client.app.dependency_overrides[get_db](), seeded))  # type: ignore[operator]

    client.get(f"{BASE}/{seeded}/flow")
    client.get(f"{BASE}/{seeded}/flow/versions")
    client.get(f"{BASE}/{seeded}/flow/versions/1")

    after = len(versions_of(client.app.dependency_overrides[get_db](), seeded))  # type: ignore[operator]
    assert before == after == 1


def test_openapi_documents_the_flow_endpoints(client: TestClient) -> None:
    paths = client.get("/openapi.json").json()["paths"]
    assert {
        f"{BASE}/{{project_id}}/process",
        f"{BASE}/{{project_id}}/flow",
        f"{BASE}/{{project_id}}/flow/versions",
        f"{BASE}/{{project_id}}/flow/versions/{{version_no}}",
    } <= set(paths)


def test_existing_endpoints_still_work(client: TestClient) -> None:
    assert client.get("/health").status_code == 200
    paths = client.get("/openapi.json").json()["paths"]
    assert "/demo/status" in paths, "the M1/M2 demo router must be unaffected"


# --- staged generation through the API (fakes only, no real provider) ----------


def staged_client(api_db: Session, *responses: object) -> TestClient:
    """A client whose service runs two stages against a scripted provider."""
    app = create_app()
    app.dependency_overrides[get_db] = lambda: api_db
    app.dependency_overrides[get_flow_service] = lambda: FlowReconstructionService(
        provider=FakeProvider(*responses),
        settings=Settings(_env_file=None, flow_staged_generation=True, flow_repair_attempts=0),
    )
    return TestClient(app)


@pytest.fixture
def seeded_capture(api_db: Session, seeded: uuid.UUID) -> uuid.UUID:
    """`seeded`, as a capture that observed its two screens.

    Staged generation is the path for a source that observed an application,
    so the two staged API tests need observations to reach it. The
    observations name the screens the canonical fixtures already declare and
    record no controls, interactions or navigations, so `is_empty` stays true,
    every completeness rule demands what it demanded before, and stage 1b
    still does not run: the run is the same two calls over the same artifact.
    """
    for ordinal, screen_key in ((0, "login"), (1, "dashboard")):
        row = api_db.execute(
            sa.select(SourceSegment).where(SourceSegment.segment_id == segment_id(ordinal))
        ).scalar_one()
        row.metadata_ = {
            OBSERVATION_KIND: "screen",
            OBSERVATION_INDEX: ordinal,
            SCREEN_KEY: screen_key,
        }
    api_db.flush()
    return seeded


def test_process_works_with_staged_generation(api_db: Session, seeded_capture: uuid.UUID) -> None:
    with staged_client(api_db, canonical_draft(), canonical_navigation()) as client:
        response = client.post(f"{BASE}/{seeded_capture}/process", json={})

    assert response.status_code == 201, response.text
    body = response.json()
    assert body["traceability"]["ok"] is True
    assert body["flow_version"]["version_no"] == 1
    assert body["llm"]["tokens"]["input_tokens"] == 2400, "both stages, summed"
    assert len(versions_of(api_db, seeded_capture)) == 1


def test_a_staged_api_run_commits_one_version(api_db: Session, seeded_capture: uuid.UUID) -> None:
    with staged_client(api_db, canonical_draft(), canonical_navigation()) as client:
        client.post(f"{BASE}/{seeded_capture}/process", json={})

    stored = versions_of(api_db, seeded_capture)
    assert len(stored) == 1
    assert Flow.model_validate(stored[0].artifact).navigation[0].action_id == "submit-login"


def test_a_staged_stage2_failure_is_a_502_and_persists_nothing(
    api_db: Session, seeded: uuid.UUID
) -> None:
    """An assembly rejection is an LLMError, which the router maps like any other."""
    with staged_client(api_db, canonical_draft(), WRONG_SCREEN_EDGE) as client:
        response = client.post(f"{BASE}/{seeded}/process", json={})

    assert response.status_code == 502, response.text
    assert versions_of(api_db, seeded) == []


def test_a_staged_api_error_leaks_no_prompt_or_source_text(
    api_db: Session, seeded: uuid.UUID
) -> None:
    with staged_client(api_db, canonical_draft(), WRONG_SCREEN_EDGE) as client:
        response = client.post(f"{BASE}/{seeded}/process", json={})

    assert "SOURCE SEGMENTS" not in response.text
    assert "SCREENS AND ACTIONS" not in response.text
