"""R-R1: list endpoints page on the server and do not query once per row."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.db import get_db
from app.main import create_app

SPEC = "The login screen has an email field, a password field and a Sign in button."


@pytest.fixture
def client(db_session: Session) -> Iterator[TestClient]:
    app = create_app()
    app.dependency_overrides[get_db] = lambda: db_session
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def _projects(client: TestClient, n: int, *, documents: int = 0) -> list[str]:
    website = client.post(
        "/demo/websites", json={"name": "Paging app", "base_url": "https://paging.example"}
    ).json()
    ids = []
    for i in range(n):
        project = client.post(
            "/demo/projects", json={"website_id": website["id"], "name": f"scope {i}"}
        ).json()
        for d in range(documents):
            client.post(
                "/demo/ingest/text",
                json={"project_id": project["id"], "text": SPEC, "filename": f"spec{d}.txt"},
            )
        ids.append(project["id"])
    return ids


def _count_queries(db_session: Session):
    statements: list[str] = []

    def before(conn, cursor, statement, *args):
        statements.append(statement)

    engine = db_session.get_bind()
    sa.event.listen(engine, "before_cursor_execute", before)
    return statements, lambda: sa.event.remove(engine, "before_cursor_execute", before)


def test_batched_counts_are_per_project(client: TestClient, db_session: Session) -> None:
    """Grouped counts land on the right project, and a project with nothing is zero."""
    ids = _projects(client, 2, documents=2) + _projects(client, 1)
    rows = {row["id"]: row for row in client.get("/demo/projects", params={"limit": 1000}).json()}
    for project_id in ids[:2]:
        assert rows[project_id]["document_count"] == 2
        assert rows[project_id]["segment_count"] >= 2
    empty = rows[ids[2]]
    assert (empty["document_count"], empty["segment_count"]) == (0, 0)
    assert (empty["screen_count"], empty["test_count"]) == (0, 0)
    # The detail view is the same builder, so it agrees with the list.
    assert client.get(f"/demo/projects/{ids[0]}").json() == rows[ids[0]]


def test_projects_are_paged_with_a_total(client: TestClient) -> None:
    _projects(client, 5)
    everything = client.get("/demo/projects", params={"limit": 1000})
    total = int(everything.headers["X-Total-Count"])
    assert total >= 5 and len(everything.json()) == total

    first = client.get("/demo/projects", params={"limit": 2})
    second = client.get("/demo/projects", params={"limit": 2, "offset": 2})
    assert first.headers["X-Total-Count"] == str(total)
    assert len(first.json()) == 2 and len(second.json()) == 2
    assert {p["id"] for p in first.json()}.isdisjoint({p["id"] for p in second.json()})
    assert [p["id"] for p in first.json() + second.json()] == [
        p["id"] for p in everything.json()[:4]
    ]


def test_a_limit_out_of_range_is_refused(client: TestClient) -> None:
    assert client.get("/demo/projects", params={"limit": 0}).status_code == 422
    assert client.get("/demo/projects", params={"limit": 100_000}).status_code == 422


def test_listing_projects_does_not_query_per_project(
    client: TestClient, db_session: Session
) -> None:
    _projects(client, 2)
    statements, stop = _count_queries(db_session)
    client.get("/demo/projects")
    few = len(statements)
    stop()

    _projects(client, 8)
    statements, stop = _count_queries(db_session)
    client.get("/demo/projects")
    many = len(statements)
    stop()
    assert few > 0, "the listener saw the queries"
    assert many == few, "the query count does not grow with the number of projects"


def test_documents_are_paged_and_counted(client: TestClient) -> None:
    (project_id,) = _projects(client, 1, documents=3)
    page = client.get(f"/demo/projects/{project_id}/documents", params={"limit": 2})
    assert page.headers["X-Total-Count"] == "3"
    assert len(page.json()) == 2
    assert all(document["segment_count"] >= 1 for document in page.json())
