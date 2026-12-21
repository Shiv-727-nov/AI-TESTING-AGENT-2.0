"""Demo API tests.

They use the same throwaway `<database>_test` database as the ingestion tests
(see `tests/conftest.py`) by overriding the `get_db` dependency, and roll back
afterwards — the development database is never touched.
"""

import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.core.ids import parse_segment_id
from app.db import get_db
from app.demo.schemas import SAMPLE_DOCUMENT
from app.main import create_app
from app.models import Document, Project, SourceSegment, Website
from tests.ingestion_fixtures import make_pdf_bytes

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def client(db_session: Session) -> Iterator[TestClient]:
    app = create_app()
    app.dependency_overrides[get_db] = lambda: db_session
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


@pytest.fixture
def scope(client: TestClient) -> dict[str, str]:
    """A website (application) plus a project (testing scope) inside it."""
    website = client.post(
        "/demo/websites",
        json={"name": "Demo E-Commerce Application", "base_url": "https://demo-shop.example.com"},
    ).json()
    project = client.post(
        "/demo/projects",
        json={
            "website_id": website["id"],
            "name": "Authentication Screens",
            "description": "Login and registration flows",
        },
    ).json()
    return {"website_id": website["id"], "project_id": project["id"]}


# --- M1: the app and the database ---------------------------------------------


def test_health_still_returns_200(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def alembic_head() -> str:
    """The current head revision, read from the migration scripts.

    Pinning a revision string here meant every new migration failed this
    otherwise-unrelated test, so the expectation is derived instead.
    """
    from alembic.config import Config
    from alembic.script import ScriptDirectory

    config = Config(str(PROJECT_ROOT / "alembic.ini"))
    return ScriptDirectory.from_config(config).get_current_head() or ""


def test_status_reports_database_and_migration(client: TestClient) -> None:
    response = client.get("/demo/status")
    assert response.status_code == 200

    body = response.json()
    database = body["database"]
    assert database["connected"] is True
    # The *current* head, read from the migration scripts rather than pinned:
    # a hardcoded revision makes every new migration fail an unrelated test.
    assert database["alembic_revision"] == alembic_head()
    assert {
        "websites",
        "projects",
        "documents",
        "source_segments",
        "flow_versions",
        "test_case_versions",
        "processing_runs",
        "processing_run_documents",
        "approval_records",
        "llm_calls",
    } <= set(database["tables"])
    assert set(database["row_counts"]) == {"websites", "projects", "documents", "source_segments"}
    assert body["supported_inputs"] == [
        "pdf",
        "docx",
        "xlsx",
        "walkthrough",
        "json",
        "csv",
        "html",
        "markdown",
        "transcript",
        "txt",
        "paste",
    ]


def test_status_exposes_no_credentials(client: TestClient) -> None:
    raw = client.get("/demo/status").text
    assert "postgres:postgres" not in raw
    assert "password" not in raw.lower()


# --- steps 1 and 2: application context and testing scope ----------------------


def test_website_and_project_are_persisted(client: TestClient, db_session: Session) -> None:
    website_response = client.post(
        "/demo/websites", json={"name": "Demo Shop", "base_url": "https://demo.example.com"}
    )
    assert website_response.status_code == 201
    website_id = uuid.UUID(website_response.json()["id"])
    assert db_session.get(Website, website_id) is not None

    project_response = client.post(
        "/demo/projects",
        json={"website_id": str(website_id), "name": "Checkout and Payment"},
    )
    assert project_response.status_code == 201
    body = project_response.json()
    assert body["website_name"] == "Demo Shop"
    assert body["name"] == "Checkout and Payment"
    assert body["status"] == "draft"
    assert (body["document_count"], body["segment_count"]) == (0, 0)

    project = db_session.get(Project, uuid.UUID(body["id"]))
    assert project is not None and project.website_id == website_id


def test_one_application_can_hold_several_testing_scopes(client: TestClient) -> None:
    website_id = client.post(
        "/demo/websites", json={"name": "One App", "base_url": "https://one.example.com"}
    ).json()["id"]

    for name in ("Authentication Screens", "Checkout and Payment"):
        assert (
            client.post("/demo/projects", json={"website_id": website_id, "name": name}).status_code
            == 201
        )

    listed = next(w for w in client.get("/demo/websites").json() if w["id"] == website_id)
    assert listed["project_count"] == 2


def test_project_under_unknown_website_is_404(client: TestClient) -> None:
    response = client.post("/demo/projects", json={"website_id": str(uuid.uuid4()), "name": "Nope"})
    assert response.status_code == 404


# --- step 3: ingestion through the existing M2 service -------------------------


def test_sample_text_ingestion_produces_segments(
    client: TestClient, db_session: Session, scope: dict[str, str]
) -> None:
    response = client.post(
        "/demo/ingest/text",
        json={"project_id": scope["project_id"], "filename": "login.txt", "text": SAMPLE_DOCUMENT},
    )
    assert response.status_code == 201

    body = response.json()
    assert body["source_type"] == "text"
    assert body["adapter"] == "txt"
    assert body["segment_count"] == len(body["segments"]) > 0
    assert body["segments"][0]["text"] == "Login Screen"
    assert [s["ordinal"] for s in body["segments"]] == list(range(body["segment_count"]))
    assert any("adapter: txt" in stage for stage in body["pipeline"])

    rows = list(
        db_session.execute(
            sa.select(SourceSegment)
            .where(SourceSegment.document_id == uuid.UUID(body["document_id"]))
            .order_by(SourceSegment.ordinal)
        ).scalars()
    )
    assert [r.segment_id for r in rows] == [s["segment_id"] for s in body["segments"]]
    assert [r.text for r in rows] == [s["text"] for s in body["segments"]]


def test_segment_ids_are_canonical_and_linked_to_their_document(
    client: TestClient, db_session: Session, scope: dict[str, str]
) -> None:
    body = client.post(
        "/demo/ingest/text",
        json={"project_id": scope["project_id"], "text": SAMPLE_DOCUMENT},
    ).json()
    document_id = uuid.UUID(body["document_id"])

    expected_prefix = document_id.hex[:6]
    for segment in body["segments"]:
        parsed = parse_segment_id(segment["segment_id"])
        assert parsed.doc_short_id == expected_prefix
        assert parsed.ordinal == segment["ordinal"]

    # Every persisted segment points back at the document it came from.
    owners = (
        db_session.execute(
            sa.select(SourceSegment.document_id.distinct()).where(
                SourceSegment.segment_id.in_([s["segment_id"] for s in body["segments"]])
            )
        )
        .scalars()
        .all()
    )
    assert owners == [document_id]


def test_document_is_persisted_under_the_project(
    client: TestClient, db_session: Session, scope: dict[str, str]
) -> None:
    body = client.post(
        "/demo/ingest/text",
        json={"project_id": scope["project_id"], "text": SAMPLE_DOCUMENT},
    ).json()

    document = db_session.get(Document, uuid.UUID(body["document_id"]))
    assert document is not None
    assert document.project_id == uuid.UUID(scope["project_id"])
    assert document.source_type.value == "text"
    assert document.metadata_["adapter"] == "txt"
    assert document.metadata_["origin"] == "demo_api"


def test_file_upload_ingestion(client: TestClient, scope: dict[str, str]) -> None:
    response = client.post(
        "/demo/ingest/file",
        data={"project_id": scope["project_id"]},
        files={"file": ("login.txt", SAMPLE_DOCUMENT.encode(), "text/plain")},
    )
    assert response.status_code == 201
    body = response.json()
    assert body["adapter"] == "txt" and body["filename"] == "login.txt"
    assert body["segments"][0]["text"] == "Login Screen"


def test_pdf_upload_keeps_page_numbers(client: TestClient, scope: dict[str, str]) -> None:
    pdf = make_pdf_bytes(["The user enters their email and password on the login screen."])
    response = client.post(
        "/demo/ingest/file",
        data={"project_id": scope["project_id"]},
        files={"file": ("login.pdf", pdf, "application/pdf")},
    )
    assert response.status_code == 201
    body = response.json()
    assert body["adapter"] == "pdf" and body["source_type"] == "pdf"
    assert body["segments"][0]["page"] == 1


def test_unsupported_upload_is_a_readable_422(client: TestClient, scope: dict[str, str]) -> None:
    """A format no adapter claims is a readable 422, not a traceback.

    The example was `.xlsx`, which is now supported — an XLSX upload reaches the
    spreadsheet adapter and fails on its *contents* instead, which is a
    different message about a different thing (see the test below). Video is the
    format still deliberately deferred, so it is what "unsupported" is asserted
    with here and in `tests/test_ingestion_registry.py`.

    Matroska and not `.mp4`: `app.ingestion.audio.AUDIO_MEDIA_TYPES` maps `.mp4`
    to `audio/mp4`, so an `.mp4` upload is routed to the *transcription* path
    and answers `transcription_error` rather than being refused — right for an
    audio-only MP4, a surprise for a video one, and a **paid** call either way.
    Nothing claims `.mkv`.
    """
    response = client.post(
        "/demo/ingest/file",
        data={"project_id": scope["project_id"]},
        files={"file": ("walkthrough.mkv", b"\x1a\x45\xdf\xa3matroska", "video/x-matroska")},
    )
    assert response.status_code == 422

    detail = response.json()["detail"]
    assert detail["code"] == "adapter_error"
    assert "no input adapter" in detail["message"]
    assert "Traceback" not in response.text


def test_a_corrupt_spreadsheet_is_refused_on_its_contents(
    client: TestClient, scope: dict[str, str]
) -> None:
    """The case the test above used to cover, now that `.xlsx` is supported.

    A `.xlsx` that is not a readable workbook is still a 422 with no traceback —
    but the reason is the file, not the absence of an adapter, and the
    difference is between "this format is not supported" and "this file is
    broken".
    """
    response = client.post(
        "/demo/ingest/file",
        data={"project_id": scope["project_id"]},
        files={
            "file": (
                "sheet.xlsx",
                b"PK\x03\x04binary",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    )
    assert response.status_code == 422

    detail = response.json()["detail"]
    assert detail["code"] == "adapter_error"
    assert "spreadsheet" in detail["message"]
    assert "Traceback" not in response.text


def test_ingestion_into_unknown_project_is_404(client: TestClient) -> None:
    response = client.post(
        "/demo/ingest/text", json={"project_id": str(uuid.uuid4()), "text": SAMPLE_DOCUMENT}
    )
    assert response.status_code == 404


# --- steps 4 and 5: showing what was persisted ---------------------------------


def test_documents_endpoint_lists_adapter_metadata(
    client: TestClient, scope: dict[str, str]
) -> None:
    client.post(
        "/demo/ingest/text", json={"project_id": scope["project_id"], "text": SAMPLE_DOCUMENT}
    )

    documents = client.get(f"/demo/projects/{scope['project_id']}/documents").json()
    assert len(documents) == 1
    assert documents[0]["adapter"] == "txt"
    assert documents[0]["segment_count"] > 0
    # Pasted text arrives as a str, so no byte decode happens; an uploaded
    # file reports the encoding it was decoded from (e.g. "utf-8").
    assert documents[0]["document_metadata"]["encoding"] == "unicode"


def test_segments_endpoint_matches_persisted_rows(
    client: TestClient, db_session: Session, scope: dict[str, str]
) -> None:
    ingested = client.post(
        "/demo/ingest/text",
        json={"project_id": scope["project_id"], "text": SAMPLE_DOCUMENT},
    ).json()

    body = client.get(f"/demo/projects/{scope['project_id']}/segments").json()
    assert body["document_count"] == 1
    assert body["segment_count"] == ingested["segment_count"]

    group = body["documents"][0]
    assert group["document_id"] == ingested["document_id"]
    assert group["filename"] == "login.txt"
    assert [s["segment_id"] for s in group["segments"]] == [
        s["segment_id"] for s in ingested["segments"]
    ]

    persisted = db_session.execute(
        sa.select(sa.func.count()).select_from(SourceSegment.__table__)
    ).scalar()
    assert persisted == body["segment_count"]


def test_segments_can_be_filtered_by_document(client: TestClient, scope: dict[str, str]) -> None:
    first = client.post(
        "/demo/ingest/text",
        json={"project_id": scope["project_id"], "filename": "login.txt", "text": SAMPLE_DOCUMENT},
    ).json()
    client.post(
        "/demo/ingest/text",
        json={
            "project_id": scope["project_id"],
            "filename": "notes.md",
            "text": "# Notes\n\nThe checkout page asks for a delivery address and a payment card.",
        },
    )

    everything = client.get(f"/demo/projects/{scope['project_id']}/segments").json()
    assert everything["document_count"] == 2

    filtered = client.get(
        f"/demo/projects/{scope['project_id']}/segments",
        params={"document_id": first["document_id"]},
    ).json()
    assert filtered["document_count"] == 1
    assert filtered["documents"][0]["document_id"] == first["document_id"]


def test_unknown_document_filter_is_404(client: TestClient, scope: dict[str, str]) -> None:
    response = client.get(
        f"/demo/projects/{scope['project_id']}/segments",
        params={"document_id": str(uuid.uuid4())},
    )
    assert response.status_code == 404


def test_project_counts_reflect_ingestion(client: TestClient, scope: dict[str, str]) -> None:
    ingested = client.post(
        "/demo/ingest/text",
        json={"project_id": scope["project_id"], "text": SAMPLE_DOCUMENT},
    ).json()

    project = client.get(f"/demo/projects/{scope['project_id']}").json()
    assert project["document_count"] == 1
    assert project["segment_count"] == ingested["segment_count"]
    assert project["website_name"] == "Demo E-Commerce Application"


def test_unknown_project_is_404(client: TestClient) -> None:
    assert client.get(f"/demo/projects/{uuid.uuid4()}").status_code == 404


# --- fixtures and layering ------------------------------------------------------


def test_sample_document_endpoint_matches_the_fixture_file(client: TestClient) -> None:
    response = client.get("/demo/sample-document")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")

    fixture = (PROJECT_ROOT / "docs" / "demo" / "login.txt").read_text(encoding="utf-8")
    assert response.text == SAMPLE_DOCUMENT == fixture


def test_demo_router_reuses_the_ingestion_service(client: TestClient) -> None:
    source = (PROJECT_ROOT / "app" / "demo" / "router.py").read_text(encoding="utf-8")
    assert "IngestionService" in source, "the demo must call the existing service"
    for duplicated in ("make_segment_id", "segment_document(", "split_sentences", "PdfReader"):
        assert duplicated not in source, f"{duplicated} must not be re-implemented in the demo"


def test_openapi_documents_the_demo_flow(client: TestClient) -> None:
    paths = client.get("/openapi.json").json()["paths"]
    assert {
        "/health",
        "/demo/status",
        "/demo/websites",
        "/demo/projects",
        "/demo/ingest/text",
        "/demo/ingest/file",
        "/demo/projects/{project_id}",
        "/demo/projects/{project_id}/documents",
        "/demo/projects/{project_id}/segments",
    } <= set(paths)


def test_status_does_not_say_where_the_database_is(client: TestClient) -> None:
    database = client.get("/demo/status").json()["database"]
    assert database["host"] is None
    assert database["port"] is None
    assert database["user"] is None
