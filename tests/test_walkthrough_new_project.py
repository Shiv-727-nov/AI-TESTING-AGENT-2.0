"""The New Project journey, through the application, with a real browser.

`tests/test_walkthrough_api.py` covers the walkthrough endpoints themselves.
This covers the thing that was broken: **getting there from project intake.**
The button on New Project was `disabled` with no handler, so no journey
existed; the sequence it now performs is the sequence asserted here, over HTTP,
against the application `create_app()` builds:

    POST /demo/websites            the application, recording the entered URL
    POST /demo/projects            the project inside it
    POST .../walkthrough/sessions  a real Chromium, opened at that URL
    ... the operator interacts ...
    POST .../finish                the browser closes, the capture is built
    GET  .../evidence              the capture, for review
    POST .../save                  ingested as this project's source evidence

The browser, the website, the recorder, the adapter, the segmentation and the
persistence are all the production ones. Only the database session is
substituted, and only so the suite leaves no rows behind.

**What this file exists to catch**, beyond "it works": a capture attached to
the wrong project. A walkthrough ingested into a project the operator was not
creating is invisible until somebody wonders why their evidence is split in
two, and the journey has three places it could go wrong - the website, the
project, and the session's own project scoping.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.db import get_db
from app.main import create_app
from app.models import Document, Project, SourceSegment, Website
from app.walkthrough.session import session_manager
from tests.walkthrough_site import SECRET_PASSPHRASE

pytest.importorskip("playwright", reason="walkthrough recording needs playwright")

API = "/api/v1/projects"
DEMO = "/demo"
SETTLE_SECONDS = 10.0


@pytest.fixture
def api_db(db_engine: sa.Engine) -> Iterator[Session]:
    """A session whose commits become savepoints, so the routers may commit."""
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
def client(api_db: Session, tmp_path: Path) -> Iterator[TestClient]:
    """The real application. Every browser is closed in the teardown."""
    app = create_app()
    app.dependency_overrides[get_db] = lambda: api_db
    app.dependency_overrides[get_settings] = lambda: Settings(
        _env_file=None,
        walkthrough_evidence_dir=str(tmp_path / "walkthrough-evidence"),
    )
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        session_manager.shutdown(timeout=20.0)
        for session in list(session_manager._sessions.values()):
            session_manager.forget(session.session_id)


def _intake(client: TestClient, *, name: str, target_url: str) -> tuple[str, str]:
    """The two creations New Project makes, in the order it makes them.

    Exactly what `frontend/src/api/services/walkthroughStart.ts` sends, so a
    change on either side that breaks the journey fails here.
    """
    website = client.post(
        f"{DEMO}/websites",
        json={"name": f"Acme {uuid.uuid4().hex[:8]}", "base_url": target_url},
    )
    assert website.status_code in (200, 201), website.text
    website_id = website.json()["id"]

    project = client.post(
        f"{DEMO}/projects",
        json={"website_id": website_id, "name": name, "description": None},
    )
    assert project.status_code in (200, 201), project.text
    return website_id, project.json()["id"]


def _poll_until(client: TestClient, path: str, predicate, *, timeout: float = SETTLE_SECONDS):
    deadline = time.monotonic() + timeout
    payload: dict = {}
    while time.monotonic() < deadline:
        response = client.get(path)
        assert response.status_code == 200, response.text
        payload = response.json()
        if predicate(payload):
            return payload
        time.sleep(0.2)
    return payload


def _act(session_id: str, action):
    """Drive the page on the thread that owns the browser (`run_in_session`).

    Playwright's sync API refuses a call from a foreign thread, so this is the
    only way a test can interact with the recording - and it is the same seam
    production uses, which is what makes the interaction real rather than
    simulated.
    """
    live = next(s for s in session_manager._sessions.values() if str(s.session_id) == session_id)
    return live.run_in_session(action)


# --- 1. the journey, start to imported evidence --------------------------------


def test_the_new_project_journey_records_and_imports_a_walkthrough(
    client: TestClient, api_db: Session, demo_site: str
) -> None:
    """New Project -> URL -> Start -> interact -> finish -> review -> import.

    The acceptance criterion, as one test: no terminal, no upload, and the
    evidence ends up in the project the operator was creating.
    """
    website_id, project_id = _intake(
        client, name="Walkthrough-first project", target_url=f"{demo_site}/"
    )

    # The application records the entered URL, which is what the walkthrough
    # screen suggests when the operator arrives.
    listing = client.get(f"{API}/{project_id}/walkthrough/sessions")
    assert listing.status_code == 200, listing.text
    assert listing.json()["suggested_url"] == f"{demo_site}/"
    assert listing.json()["sessions"] == []

    # Start: a real browser, at the entered URL. Headless here only because
    # CI has no display; the UI sends `headless: false`, which the frontend
    # test pins.
    started = client.post(
        f"{API}/{project_id}/walkthrough/sessions",
        json={"url": f"{demo_site}/", "headless": True, "screenshots": True},
    )
    assert started.status_code == 201, started.text
    session = started.json()
    session_id = session["session_id"]
    assert session["state"] == "recording"
    assert session["project_id"] == project_id
    # The opening screen was observed before the request returned, so the
    # status a UI receives is the truth rather than an optimistic "starting".
    assert session["counts"]["screens"] >= 1

    status_path = f"{API}/{project_id}/walkthrough/sessions/{session_id}"

    # Interact: a navigation and a form, driven on the owning thread.
    def sign_in(page):
        page.click("text=Sign in")
        page.wait_for_url("**/login")

    _act(session_id, sign_in)
    live = _poll_until(
        client, status_path, lambda p: p["counts"]["navigations"] >= 1 and p["counts"]["actions"] >= 1
    )
    assert live["counts"]["navigations"] >= 1, live["counts"]
    # What a recording screen shows while recording: where it is, and how much
    # it has seen.
    assert live["current_url"].endswith("/login")
    assert live["state"] == "recording"

    def fill_and_submit(page):
        page.fill("#email", "operator@example.test")
        page.fill("#passphrase", SECRET_PASSPHRASE)
        page.click("button[type=submit]")
        page.wait_for_url("**/dashboard**")

    _act(session_id, fill_and_submit)
    _poll_until(client, status_path, lambda p: p["counts"]["navigations"] >= 2)

    # Finish: the browser closes and the capture is built. Nothing persisted.
    finished = client.post(f"{status_path}/finish")
    assert finished.status_code == 200, finished.text
    assert finished.json()["state"] == "finished"
    assert finished.json()["has_capture"] is True
    assert api_db.execute(
        sa.select(sa.func.count()).select_from(Document).where(Document.project_id == project_id)
    ).scalar_one() == 0, "finishing must not persist anything; saving is the deliberate act"

    # Review: every observation, with the exact claim each will become.
    evidence = client.get(f"{status_path}/evidence")
    assert evidence.status_code == 200, evidence.text
    observations = evidence.json()["observations"]
    kinds = {o["kind"] for o in observations}
    assert {"screen", "action", "navigation"} <= kinds, kinds

    # Import: through the ordinary ingestion path.
    saved = client.post(f"{status_path}/save")
    assert saved.status_code in (200, 201), saved.text
    body = saved.json()
    assert body["adapter"] == "walkthrough"
    assert body["segment_count"] == len(observations)
    assert body["already_saved"] is False

    # The segments exist, belong to this project, and read as the review said.
    rows = (
        api_db.execute(
            sa.select(SourceSegment)
            .join(Document)
            .where(Document.project_id == uuid.UUID(project_id))
            .order_by(SourceSegment.ordinal)
        )
        .scalars()
        .all()
    )
    assert len(rows) == len(observations)
    assert [r.text for r in rows] == [o["claim"] for o in observations]
    # Traceability: each segment is citable and carries the observation it is.
    assert all(r.segment_id for r in rows)
    assert {r.metadata_.get("observation_kind") for r in rows} == kinds

    # And the website the journey created is the project's own.
    project = api_db.get(Project, uuid.UUID(project_id))
    assert project is not None
    assert str(project.website_id) == website_id


# --- 2. the capture belongs to the project the operator created -----------------


def test_the_capture_is_imported_into_the_newly_created_project_only(
    client: TestClient, api_db: Session, demo_site: str
) -> None:
    """Two projects exist; the recording reaches exactly one of them.

    The failure this guards is silent: a capture ingested into a project the
    operator was not creating leaves both projects looking plausible.
    """
    _, other_id = _intake(client, name="A project that must stay empty", target_url=f"{demo_site}/")
    _, project_id = _intake(client, name="The project being created", target_url=f"{demo_site}/")

    started = client.post(
        f"{API}/{project_id}/walkthrough/sessions",
        json={"url": f"{demo_site}/", "headless": True},
    )
    assert started.status_code == 201, started.text
    session_id = started.json()["session_id"]
    status_path = f"{API}/{project_id}/walkthrough/sessions/{session_id}"

    assert client.post(f"{status_path}/finish").status_code == 200
    assert client.post(f"{status_path}/save").status_code in (200, 201)

    def documents(pid: str) -> int:
        return api_db.execute(
            sa.select(sa.func.count())
            .select_from(Document)
            .where(Document.project_id == uuid.UUID(pid))
        ).scalar_one()

    assert documents(project_id) == 1
    assert documents(other_id) == 0, "the capture reached a project nobody was creating"

    # And the other project cannot reach this session at all.
    assert (
        client.get(f"{API}/{other_id}/walkthrough/sessions/{session_id}").status_code == 404
    )


# --- 3. refusals cost no browser ------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "not-a-url",
        "file:///etc/passwd",
        "ftp://acme.example/",
        "http://169.254.169.254/latest/meta-data/",
    ],
)
def test_an_unusable_target_is_refused_before_a_browser_launches(
    client: TestClient, demo_site: str, url: str
) -> None:
    """Entered on New Project, refused by the backend, no Chromium started."""
    _, project_id = _intake(client, name="Refusal project", target_url=f"{demo_site}/")
    before = len(session_manager._sessions)

    response = client.post(
        f"{API}/{project_id}/walkthrough/sessions",
        json={"url": url, "headless": True},
    )

    assert response.status_code == 422, response.text
    assert len(session_manager._sessions) == before, "a refused target must cost no session"


def test_a_target_that_is_not_serving_fails_without_leaving_a_browser(
    client: TestClient, demo_site: str
) -> None:
    """An allowed host with nothing listening: the launch fails honestly.

    Port 1 on loopback is allowed by policy and refuses every connection, so
    this exercises the failure path a mistyped port takes - and the only
    acceptable number of leaked Chromium windows is zero.
    """
    _, project_id = _intake(client, name="Dead target project", target_url=f"{demo_site}/")

    response = client.post(
        f"{API}/{project_id}/walkthrough/sessions",
        json={"url": "http://127.0.0.1:1/", "headless": True},
    )

    # Either refused outright or started and failed - both are honest, and
    # neither may leave a session recording or a browser connected.
    assert response.status_code in (201, 422, 503), response.text
    for session in list(session_manager._sessions.values()):
        if session.project_id == uuid.UUID(project_id):
            assert session.state.value in {"failed", "aborted", "finished"}, session.state
            recorder = getattr(session, "_recorder", None)
            browser = getattr(recorder, "_browser", None) if recorder else None
            assert browser is None or not browser.is_connected()


# --- 4. cancelling, and what it leaves behind -------------------------------------


def test_cancelling_closes_the_browser_and_imports_nothing(
    client: TestClient, api_db: Session, demo_site: str
) -> None:
    """The operator walked through the wrong application and said so."""
    _, project_id = _intake(client, name="Cancelled project", target_url=f"{demo_site}/")
    started = client.post(
        f"{API}/{project_id}/walkthrough/sessions",
        json={"url": f"{demo_site}/", "headless": True},
    )
    assert started.status_code == 201, started.text
    session_id = started.json()["session_id"]
    status_path = f"{API}/{project_id}/walkthrough/sessions/{session_id}"

    live = next(
        s for s in session_manager._sessions.values() if str(s.session_id) == session_id
    )
    browser = live._recorder._browser  # read only; never called from this thread
    assert browser.is_connected()

    aborted = client.delete(status_path)
    assert aborted.status_code == 200, aborted.text
    assert aborted.json()["state"] == "aborted"
    assert aborted.json()["has_capture"] is False

    deadline = time.monotonic() + SETTLE_SECONDS
    while browser.is_connected() and time.monotonic() < deadline:
        time.sleep(0.2)
    assert not browser.is_connected(), "cancelling must close the browser"

    # There is nothing to review and nothing to save.
    assert client.get(f"{status_path}/evidence").status_code == 409
    assert client.post(f"{status_path}/save").status_code == 409
    assert api_db.execute(
        sa.select(sa.func.count()).select_from(Document).where(Document.project_id == project_id)
    ).scalar_one() == 0


# --- 5. the secret the journey types -----------------------------------------------


def test_nothing_the_operator_typed_reaches_the_imported_evidence(
    client: TestClient, api_db: Session, demo_site: str
) -> None:
    """The login form is served with `method="get"` on purpose.

    Submitting it puts both field values in the query string and the browser
    really navigates there, so this is the hole `safe_url` exists for - checked
    end to end, through the journey a New Project operator takes.
    """
    _, project_id = _intake(client, name="Secret-typing project", target_url=f"{demo_site}/login")
    started = client.post(
        f"{API}/{project_id}/walkthrough/sessions",
        json={"url": f"{demo_site}/login", "headless": True},
    )
    assert started.status_code == 201, started.text
    session_id = started.json()["session_id"]
    status_path = f"{API}/{project_id}/walkthrough/sessions/{session_id}"

    def submit(page):
        page.fill("#email", "operator@example.test")
        page.fill("#passphrase", SECRET_PASSPHRASE)
        page.click("button[type=submit]")
        page.wait_for_url("**/dashboard**")
        return page.url

    landed = _act(session_id, submit)
    assert SECRET_PASSPHRASE in landed, "the browser must really have carried it"
    _poll_until(client, status_path, lambda p: p["counts"]["navigations"] >= 1)

    assert client.post(f"{status_path}/finish").status_code == 200
    status = client.get(status_path).text
    evidence = client.get(f"{status_path}/evidence").text
    assert client.post(f"{status_path}/save").status_code in (200, 201)

    rows = (
        api_db.execute(
            sa.select(SourceSegment)
            .join(Document)
            .where(Document.project_id == uuid.UUID(project_id))
        )
        .scalars()
        .all()
    )
    stored = " ".join(
        [row.text for row in rows] + [str(row.metadata_) for row in rows]
    )
    documents = api_db.execute(
        sa.select(Document).where(Document.project_id == uuid.UUID(project_id))
    ).scalars().all()
    paperwork = " ".join(str(d.metadata_) + " " + d.filename for d in documents)

    for place, text in (
        ("the status response", status),
        ("the evidence response", evidence),
        ("the stored segments", stored),
        ("the document record", paperwork),
    ):
        assert SECRET_PASSPHRASE not in text, f"the passphrase reached {place}"
        assert "operator@example.test" not in text, f"the address reached {place}"


# --- 6. the standalone screen is unchanged -------------------------------------------


def test_a_project_created_any_other_way_still_records(
    client: TestClient, api_db: Session, demo_site: str
) -> None:
    """The regression guard for the separate Website Walkthrough page.

    A project made without going through intake - the shape every existing
    project has - records and imports exactly the same way, because both
    entry points reach the same session manager through the same endpoints.
    """
    website = Website(name=f"Legacy {uuid.uuid4().hex[:8]}", base_url=f"{demo_site}/")
    project = Project(website=website, name="A project that predates intake")
    api_db.add(project)
    api_db.flush()
    project_id = str(project.id)

    started = client.post(
        f"{API}/{project_id}/walkthrough/sessions",
        json={"url": f"{demo_site}/", "headless": True},
    )
    assert started.status_code == 201, started.text
    session_id = started.json()["session_id"]
    status_path = f"{API}/{project_id}/walkthrough/sessions/{session_id}"

    assert client.post(f"{status_path}/finish").status_code == 200
    saved = client.post(f"{status_path}/save")
    assert saved.status_code in (200, 201), saved.text
    assert saved.json()["segment_count"] >= 1
