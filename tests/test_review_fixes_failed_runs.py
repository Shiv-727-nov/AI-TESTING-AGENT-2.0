"""A failed test generation never stays `running`; AI output is never "human".

Review items R-12, R-13 and R-27 (2026-12-08):

* **R-12.** With resume on (the default), test generation commits its
  `processing_runs` row as `running` before the first provider call. On
  failure `_fail_run` only *flushed* `failed`, and the router rolled back, so
  the committed row claimed to be running for ever. The router now rolls back
  and calls `record_failed_run`, which finishes the row on the checkpoint
  store's own connection - the pattern the flow router already used.
* **R-13.** The flow router only did that for an `AppError`; any other error
  (a database error after the paid work) left the run stuck. It now does it for
  every exception.
* **R-27.** AI-generated versions were stored under whatever `created_by` the
  caller sent, so the web app's `human:qa-lead` made every generated suite look
  human-written.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from app.api.v1.flow import get_flow_service
from app.api.v1.tests import get_testgen_service
from app.config import Settings
from app.core.authorship import ai_author
from app.db import get_db
from app.flow.checkpoints import CheckpointStore
from app.main import create_app
from app.models.enums import ProcessingRunStatus, ProjectStatus
from app.models.processing import ProcessingRun
from app.testgen.service import TestGenerationService

# --- R-27: authorship ----------------------------------------------------------


@pytest.mark.parametrize(
    ("requested", "model", "expected"),
    [
        (None, "gemini-x", "ai:gemini-x"),
        ("", "gemini-x", "ai:gemini-x"),
        ("human:qa-lead", "gemini-x", "ai:gemini-x (requested by human:qa-lead)"),
        ("ai:custom", "gemini-x", "ai:custom"),
        (None, None, "ai:unknown"),
    ],
)
def test_ai_output_is_always_attributed_to_the_model(
    requested: str | None, model: str | None, expected: str
) -> None:
    assert ai_author(requested, model) == expected


def test_the_author_fits_the_column() -> None:
    assert len(ai_author("human:" + "x" * 400, "m")) == 255


# --- R-12: the service finishes a committed run ---------------------------------


@pytest.fixture
def factory(db_engine: sa.Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=db_engine, expire_on_commit=False)


@pytest.fixture
def committed_run(factory: sessionmaker[Session]) -> Iterator[uuid.UUID]:
    """A committed `running` generation run, as `_resumable_store` leaves it."""
    from app.models import Project, Website

    marker = f"r12 {uuid.uuid4().hex[:8]}"
    with factory() as session:
        project = Project(
            website=Website(name=marker, base_url="https://e.test"),
            name="r12",
            status=ProjectStatus.FLOW_APPROVED,
        )
        session.add(project)
        session.flush()
        run = ProcessingRun(project_id=project.id, status=ProcessingRunStatus.RUNNING)
        session.add(run)
        session.commit()
        run_id, project_id = run.id, project.id
    try:
        yield run_id
    finally:
        with factory() as session:
            session.execute(sa.delete(Project).where(Project.id == project_id))
            session.execute(sa.delete(Website).where(Website.name == marker))
            session.commit()


def _status(factory: sessionmaker[Session], run_id: uuid.UUID) -> ProcessingRun:
    with factory() as session:
        return session.execute(
            sa.select(ProcessingRun).where(ProcessingRun.id == run_id)
        ).scalar_one()


def test_a_parked_generation_failure_is_recorded_as_failed(
    factory: sessionmaker[Session], committed_run: uuid.UUID
) -> None:
    service = TestGenerationService(provider=object(), settings=Settings(_env_file=None))
    service._checkpoint_store = CheckpointStore(factory)
    service._park_failure(
        SimpleNamespace(id=committed_run), "budget exceeded", {"code": "budget_exceeded"}
    )

    assert service.record_failed_run() is True

    row = _status(factory, committed_run)
    assert row.status is ProcessingRunStatus.FAILED
    assert row.error_message == "budget exceeded"
    assert row.error_details["code"] == "budget_exceeded"
    # Safe to call again: nothing pending, nothing changes.
    assert service.record_failed_run() is False


def test_recording_with_nothing_pending_does_nothing() -> None:
    service = TestGenerationService(provider=object(), settings=Settings(_env_file=None))
    assert service.record_failed_run() is False


# --- R-12 / R-13: the routers call it for every kind of failure ------------------


class _ExplodingService:
    """Fails the way a database error after paid work would: not an `AppError`."""

    def __init__(self) -> None:
        self.recorded = 0

    def _boom(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("database went away")

    generate = _boom
    reconstruct = _boom

    def record_failed_run(self) -> bool:
        self.recorded += 1
        return True


class _FakeDb:
    def __init__(self) -> None:
        self.rolled_back = 0

    def rollback(self) -> None:
        self.rolled_back += 1

    def commit(self) -> None:  # pragma: no cover - never reached
        raise AssertionError("a failed run must not be committed")

    def get(self, *args: Any, **kwargs: Any) -> Any:
        return SimpleNamespace(id=uuid.uuid4())

    def execute(self, *args: Any, **kwargs: Any) -> Any:
        return SimpleNamespace(scalars=lambda: SimpleNamespace(all=list))


def _client(override: Any, service: _ExplodingService, db: _FakeDb) -> TestClient:
    app = create_app()
    app.dependency_overrides[get_db] = lambda: db
    app.dependency_overrides[override] = lambda: service
    return TestClient(app, raise_server_exceptions=False)


def test_the_tests_router_finishes_the_run_on_an_unexpected_error() -> None:
    service, db = _ExplodingService(), _FakeDb()
    with _client(get_testgen_service, service, db) as client:
        response = client.post(f"/api/v1/projects/{uuid.uuid4()}/tests", json={})
    assert response.status_code == 500
    assert db.rolled_back >= 1
    assert service.recorded == 1


def test_the_flow_router_finishes_the_run_on_an_unexpected_error() -> None:
    service, db = _ExplodingService(), _FakeDb()
    with _client(get_flow_service, service, db) as client:
        response = client.post(f"/api/v1/projects/{uuid.uuid4()}/process", json={})
    assert response.status_code == 500
    assert db.rolled_back >= 1
    assert service.recorded == 1
