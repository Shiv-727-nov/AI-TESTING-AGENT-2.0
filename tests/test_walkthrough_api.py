"""The walkthrough endpoints, end to end, through the real application.

The brief is explicit that recorder files, adapters and isolated tests do not
make a feature integrated - it has to work through the application. So these
tests go through `create_app()` and the mounted `/api/v1` router, with a **real
browser** recording a **real website**, and finish by asserting the walkthrough
is a document with source segments in the project's own database.

Only the database session is substituted, and only so the suite leaves no rows
behind: it commits into a savepoint that is rolled back, which is the same
fixture `tests/test_execution_api.py` uses. The browser, the website, the
recorder, the capture, the adapter, the segmentation and the persistence are
all the production ones.

What is pinned here:

* the full lifecycle over HTTP - start, poll, pause, resume, finish, review,
  save - with the status codes a UI has to be able to tell apart;
* **SSRF refusal before any browser is launched**, including the cloud
  metadata address, with the same guard an execution dispatch uses;
* that saving a walkthrough produces an ordinary `Document` and ordinary
  `SourceSegment`s, through the existing ingestion path, so a project can hold
  a walkthrough and a PDF side by side with separate source identities;
* that saving twice does not double a project's evidence;
* that the reviewed claims are byte-identical to the persisted segment text -
  what a reviewer approves is what is stored;
* that screenshots are served for review and that nothing but a screenshot
  this session captured can be fetched through that route;
* that no typed value reaches any response, any segment or any document.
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

BASE = "/api/v1/projects"

#: How long a poll waits for the recorder's thread to report something.
SETTLE_SECONDS = 8.0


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
def walkthrough_project(api_db: Session) -> uuid.UUID:
    """A project with a website, so `suggested_url` has something to suggest."""
    website = Website(name=f"Acme {uuid.uuid4().hex[:8]}", base_url="https://acme.example")
    project = Project(website=website, name="Walkthrough integration project")
    api_db.add(project)
    api_db.flush()
    return project.id


@pytest.fixture
def client(api_db: Session, tmp_path: Path) -> Iterator[TestClient]:
    """The real application, with screenshots written somewhere disposable.

    The teardown closes every browser the tests started, whatever happened, so a
    failing assertion can never leave a Chromium behind.
    """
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


def _start(client: TestClient, project_id: uuid.UUID, url: str, **body: object) -> dict:
    response = client.post(
        f"{BASE}/{project_id}/walkthrough/sessions",
        json={"url": url, "headless": True, **body},
    )
    assert response.status_code == 201, response.text
    return response.json()


def _poll_until(client: TestClient, path: str, predicate, *, timeout: float = SETTLE_SECONDS):
    """Poll a status endpoint until `predicate(payload)` holds."""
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
    """Drive the page on the thread that owns it. See `run_in_session`."""
    live = next(s for s in session_manager._sessions.values() if str(s.session_id) == session_id)
    return live.run_in_session(action)


# --- refusals, before any browser starts ---------------------------------------------


def test_an_unknown_project_is_a_404(client: TestClient) -> None:
    response = client.post(
        f"{BASE}/{uuid.uuid4()}/walkthrough/sessions",
        json={"url": "http://127.0.0.1:1/", "headless": True},
    )
    assert response.status_code == 404
    assert response.json()["detail"]["code"] == "not_found"


@pytest.mark.parametrize(
    "url",
    [
        "http://169.254.169.254/latest/meta-data/",  # cloud metadata
        "file:///etc/passwd",
        "ftp://example.com/",
        "not-a-url",
        "http://10.0.0.5/admin",
    ],
)
def test_an_unsafe_target_is_refused_before_a_browser_is_launched(
    client: TestClient, walkthrough_project: uuid.UUID, url: str
) -> None:
    """A browser launched at a URL is a request made from inside the network.

    Refused by the same guard, and with the same reasons, as an execution
    dispatch - and refused *before* anything is launched, so a rejected target
    costs no browser and leaves no session.
    """
    response = client.post(
        f"{BASE}/{walkthrough_project}/walkthrough/sessions",
        json={"url": url, "headless": True},
    )
    assert response.status_code == 422, response.text
    body = response.json()["detail"]
    assert body["code"] == "unsafe_walkthrough_target"
    assert body["details"]["reason"]
    listing = client.get(f"{BASE}/{walkthrough_project}/walkthrough/sessions").json()
    assert listing["sessions"] == []


def test_listing_suggests_the_projects_own_application_url(
    client: TestClient, walkthrough_project: uuid.UUID
) -> None:
    response = client.get(f"{BASE}/{walkthrough_project}/walkthrough/sessions")
    assert response.status_code == 200
    body = response.json()
    assert body["suggested_url"] == "https://acme.example"
    assert body["active_session_id"] is None
    assert body["sessions"] == []


# --- the lifecycle ---------------------------------------------------------------------


def test_the_full_lifecycle_through_the_api(
    client: TestClient,
    walkthrough_project: uuid.UUID,
    demo_site: str,
    api_db: Session,
) -> None:
    """Start, interact, pause, resume, finish, review, save - over HTTP.

    One test for the whole path on purpose: the acceptance criteria are about a
    walkthrough being *usable*, and a sequence that passes only when each step
    is taken in isolation would not show that.
    """
    started = _start(client, walkthrough_project, f"{demo_site}/")
    session_id = started["session_id"]
    root = f"{BASE}/{walkthrough_project}/walkthrough/sessions/{session_id}"

    assert started["state"] == "recording"
    assert started["active"] is True
    assert started["counts"]["screens"] >= 1

    # It is the project's one active session.
    listing = client.get(f"{BASE}/{walkthrough_project}/walkthrough/sessions").json()
    assert listing["active_session_id"] == session_id

    # --- interact: a click, and the navigation it caused -------------------------
    def sign_in(page):
        page.click("text=Sign in")
        page.wait_for_url("**/login")

    _act(session_id, sign_in)
    live = _poll_until(client, root, lambda p: p["counts"]["navigations"] >= 1)
    assert live["counts"]["actions"] >= 1, live["counts"]
    assert "/login" in (live["current_url"] or "")

    # --- pause: what happens while paused is not recorded -------------------------
    paused = client.post(f"{root}/pause")
    assert paused.status_code == 200, paused.text
    assert paused.json()["state"] == "paused"
    before = paused.json()["counts"]["observations"]

    def wander(page):
        page.click("text=Back")
        page.wait_for_load_state()

    _act(session_id, wander)
    # Many loop iterations, so this is "it was not recorded" rather than "it has
    # not been recorded yet".
    time.sleep(2.0)
    assert client.get(root).json()["counts"]["observations"] == before

    resumed = client.post(f"{root}/resume")
    assert resumed.status_code == 200
    assert resumed.json()["state"] == "recording"

    # --- finish: the browser closes and the capture is built ----------------------
    finished = client.post(f"{root}/finish")
    assert finished.status_code == 200, finished.text
    body = finished.json()
    assert body["state"] == "finished"
    assert body["active"] is False
    assert body["has_capture"] is True
    assert body["saved"] is False

    # --- review: exactly what will be stored --------------------------------------
    evidence = client.get(f"{root}/evidence")
    assert evidence.status_code == 200, evidence.text
    seen = evidence.json()
    assert seen["capture_version"] == 1
    assert seen["counts"]["screen"] >= 1
    assert seen["document_id"] is None
    assert "home" in seen["screens"] and "login" in seen["screens"]

    kinds = [o["kind"] for o in seen["observations"]]
    assert "action" in kinds and "navigation" in kinds
    # Order and causation, which is the evidence's whole value.
    action = next(o for o in seen["observations"] if o["kind"] == "action")
    navigation = next(o for o in seen["observations"] if o["kind"] == "navigation")
    assert navigation["index"] > action["index"]
    assert navigation["trigger_index"] == action["index"]
    assert navigation["from_screen_key"] == "home"
    assert navigation["to_screen_key"] == "login"
    # Every claim is a rendered sentence, not a model's paraphrase.
    assert all(o["claim"] for o in seen["observations"])
    assert seen["observations"][0]["claim"].startswith("Screen ")

    # --- save: an ordinary document with ordinary segments -------------------------
    saved = client.post(f"{root}/save")
    assert saved.status_code == 201, saved.text
    result = saved.json()
    assert result["adapter"] == "walkthrough"
    assert result["filename"].endswith(".walkthrough.json")
    assert result["segment_count"] >= 1
    assert result["already_saved"] is False

    document = api_db.get(Document, uuid.UUID(result["document_id"]))
    assert document is not None
    assert document.project_id == walkthrough_project
    segments = (
        api_db.execute(
            sa.select(SourceSegment)
            .where(SourceSegment.document_id == document.id)
            .order_by(SourceSegment.ordinal)
        )
        .scalars()
        .all()
    )
    assert len(segments) == result["segment_count"]
    assert [s.segment_id for s in segments] == result["segment_ids"]
    # Stable, canonical ids - the same shape every other source gets.
    assert all(s.segment_id.startswith("seg_") for s in segments)

    # What the reviewer approved is what was stored, not a paraphrase of it.
    stored = [s.text.strip() for s in segments]
    reviewed = [o["claim"].strip() for o in seen["observations"]]
    assert stored == reviewed

    # Traceable back to the recording, and marked as machine-observed.
    for segment in segments:
        assert segment.metadata_["input_format"] == "walkthrough"
        assert segment.metadata_["capture_version"] == 1
        assert "observation_index" in segment.metadata_

    # --- saving twice does not double the project's evidence ------------------------
    again = client.post(f"{root}/save")
    assert again.status_code == 201, again.text
    assert again.json()["already_saved"] is True
    assert again.json()["document_id"] == result["document_id"]
    assert (
        api_db.execute(
            sa.select(sa.func.count())
            .select_from(Document)
            .where(Document.project_id == walkthrough_project)
        ).scalar_one()
        == 1
    )

    # The session now reports where it was persisted.
    assert client.get(root).json()["document_id"] == result["document_id"]
    assert client.get(f"{root}/evidence").json()["document_id"] == result["document_id"]


def test_a_walkthrough_and_a_document_coexist_with_separate_identities(
    client: TestClient,
    walkthrough_project: uuid.UUID,
    demo_site: str,
    api_db: Session,
) -> None:
    """A project may hold both, and each keeps its own source identity.

    The architectural claim the brief makes - same ingestion path, separate
    identities - is only true if it survives both being in one project.
    """
    from app.ingestion import IngestionService, RawInput

    IngestionService().ingest(
        api_db,
        project_id=walkthrough_project,
        raw=RawInput(
            name="requirements.txt.txt",
            content=(
                "The sign-in screen collects an email address and a passphrase. "
                "A customer who signs in successfully is taken to their dashboard, "
                "where recent orders are listed."
            ),
        ),
    )
    api_db.flush()

    started = _start(client, walkthrough_project, f"{demo_site}/login")
    root = f"{BASE}/{walkthrough_project}/walkthrough/sessions/{started['session_id']}"
    assert client.post(f"{root}/finish").status_code == 200
    saved = client.post(f"{root}/save").json()

    documents = (
        api_db.execute(sa.select(Document).where(Document.project_id == walkthrough_project))
        .scalars()
        .all()
    )
    assert len(documents) == 2
    by_name = {d.filename: d for d in documents}
    assert "requirements.txt.txt" in by_name
    walkthrough_doc = by_name[saved["filename"]]

    # Separate documents, separate short ids, so no segment id is ambiguous.
    prefixes = {s.segment_id.rsplit("_", 1)[0] for d in documents for s in d.segments}
    assert len(prefixes) == 2, prefixes
    assert walkthrough_doc.metadata_.get("input_format") == "walkthrough"


# --- failure paths a UI has to tell apart -----------------------------------------------


def test_saving_before_finishing_is_refused(
    client: TestClient, walkthrough_project: uuid.UUID, demo_site: str
) -> None:
    started = _start(client, walkthrough_project, f"{demo_site}/")
    root = f"{BASE}/{walkthrough_project}/walkthrough/sessions/{started['session_id']}"
    response = client.post(f"{root}/save")
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "walkthrough_not_finished"


def test_an_aborted_walkthrough_has_no_evidence_and_cannot_be_saved(
    client: TestClient, walkthrough_project: uuid.UUID, demo_site: str, api_db: Session
) -> None:
    """Abort discards. A UI must not be able to save what was thrown away."""
    started = _start(client, walkthrough_project, f"{demo_site}/")
    root = f"{BASE}/{walkthrough_project}/walkthrough/sessions/{started['session_id']}"

    aborted = client.delete(root)
    assert aborted.status_code == 200, aborted.text
    assert aborted.json()["state"] == "aborted"
    assert aborted.json()["has_capture"] is False

    assert client.get(f"{root}/evidence").status_code == 409
    assert client.get(f"{root}/evidence").json()["detail"]["code"] == "walkthrough_no_capture"
    assert client.post(f"{root}/save").status_code == 409
    assert (
        api_db.execute(
            sa.select(sa.func.count())
            .select_from(Document)
            .where(Document.project_id == walkthrough_project)
        ).scalar_one()
        == 0
    )


def test_a_second_walkthrough_for_one_project_is_refused(
    client: TestClient, walkthrough_project: uuid.UUID, demo_site: str
) -> None:
    started = _start(client, walkthrough_project, f"{demo_site}/")
    response = client.post(
        f"{BASE}/{walkthrough_project}/walkthrough/sessions",
        json={"url": f"{demo_site}/login", "headless": True},
    )
    assert response.status_code == 409
    body = response.json()["detail"]
    assert body["code"] == "walkthrough_session_limit"
    assert body["details"]["session_id"] == started["session_id"]


def test_commands_for_another_projects_session_are_a_404(
    client: TestClient, walkthrough_project: uuid.UUID, demo_site: str, api_db: Session
) -> None:
    """A session id is not an authorisation: it has to belong to the project."""
    other = Project(
        website=Website(name=f"Other {uuid.uuid4().hex[:6]}", base_url="https://other.example"),
        name="Another project",
    )
    api_db.add(other)
    api_db.flush()

    started = _start(client, walkthrough_project, f"{demo_site}/")
    stranger = f"{BASE}/{other.id}/walkthrough/sessions/{started['session_id']}"
    assert client.get(stranger).status_code == 404
    assert client.post(f"{stranger}/pause").status_code == 404
    assert client.post(f"{stranger}/finish").status_code == 404
    assert client.delete(stranger).status_code == 404


# --- screenshots -----------------------------------------------------------------------


def test_screenshots_are_served_for_review_and_nothing_else_is(
    client: TestClient, walkthrough_project: uuid.UUID, demo_site: str
) -> None:
    started = _start(client, walkthrough_project, f"{demo_site}/")
    root = f"{BASE}/{walkthrough_project}/walkthrough/sessions/{started['session_id']}"
    client.post(f"{root}/finish")

    names = client.get(root).json()["screenshots"]
    assert names, "no screenshot was captured"

    served = client.get(f"{root}/screenshots/{names[0]}")
    assert served.status_code == 200, served.text
    assert served.headers["content-type"] == "image/png"
    assert served.headers["x-content-type-options"] == "nosniff"
    assert served.content.startswith(b"\x89PNG\r\n\x1a\n")

    # Only a name this session minted. Everything else is a 404 before a path
    # is built, so there is no traversal to contain.
    for name in ("screen_999.png", "../../../.env", "..%2f.env", "evil.png"):
        assert client.get(f"{root}/screenshots/{name}").status_code == 404, name


# --- the privacy claim, through the whole stack ------------------------------------------


def test_no_typed_value_reaches_any_response_segment_or_document(
    client: TestClient, walkthrough_project: uuid.UUID, demo_site: str, api_db: Session
) -> None:
    """The passphrase is typed into a real form, submitted by GET, and vanishes.

    A `method="get"` form puts what it collected into the query string and the
    browser navigates there, which is how a live recording once captured a
    passphrase in clear text. This asserts it is gone from every place this
    feature retains anything: the HTTP responses, the capture, the segments and
    the document metadata.
    """
    started = _start(client, walkthrough_project, f"{demo_site}/login")
    session_id = started["session_id"]
    root = f"{BASE}/{walkthrough_project}/walkthrough/sessions/{session_id}"

    def submit_credentials(page):
        page.fill("#email", "operator@example.test")
        page.fill("#passphrase", SECRET_PASSPHRASE)
        page.click("button[type=submit]")
        page.wait_for_url("**/dashboard**")
        return page.url

    landed_on = _act(session_id, submit_credentials)
    # If the browser did not actually carry it, this test proves nothing.
    assert SECRET_PASSPHRASE in landed_on

    _poll_until(client, root, lambda p: p["counts"]["navigations"] >= 1)
    assert client.post(f"{root}/finish").status_code == 200

    evidence = client.get(f"{root}/evidence")
    assert SECRET_PASSPHRASE not in evidence.text
    assert "operator@example.test" not in evidence.text
    # The act was still observed; only the value was not.
    fills = [
        o
        for o in evidence.json()["observations"]
        if o["kind"] == "action" and "fills in" in o["claim"]
    ]
    assert fills, "filling the form was not recorded at all"

    saved = client.post(f"{root}/save")
    assert saved.status_code == 201, saved.text
    assert SECRET_PASSPHRASE not in saved.text

    document = api_db.get(Document, uuid.UUID(saved.json()["document_id"]))
    assert document is not None
    assert SECRET_PASSPHRASE not in str(document.metadata_)
    for segment in document.segments:
        assert SECRET_PASSPHRASE not in segment.text
        assert SECRET_PASSPHRASE not in str(segment.metadata_)


# --- the handoff to flow reconstruction ---------------------------------------------------


def test_saved_walkthrough_evidence_reaches_flow_reconstruction(
    client: TestClient,
    walkthrough_project: uuid.UUID,
    demo_site: str,
    api_db: Session,
) -> None:
    """A saved walkthrough is what the next step actually reads.

    The acceptance criterion is that walkthrough evidence can be submitted for
    AI flow reconstruction. The honest proof of the *handoff* is that the
    segments the walkthrough produced are the ones put in front of the model -
    so this records a real walkthrough, saves it through the API, calls the
    ordinary `POST /process` endpoint, and asserts the prompt the provider was
    handed cites those segment ids.

    **No paid call.** The provider is `FakeProvider.failing()`, which records
    the prompt and then raises exactly as a real one would. The endpoint
    answering 502 is the point: the request reached the provider, which it
    could not have done if the walkthrough's segments were invisible to
    reconstruction (that failure is a 422, "this project has no segments").

    What reconstruction *does* with walkthrough evidence - screen identity,
    control checklists, omitted controls, completeness - is pinned by
    `test_flow_walkthrough_*` and `test_flow_long_walkthrough` against curated
    captures. This test covers only the seam those cannot: the live recording's
    own path into the project.
    """
    from app.api.v1.flow import get_flow_service
    from app.flow.scope import allowed_segment_ids
    from app.flow.service import FlowReconstructionService
    from tests.fakes import FakeProvider

    started = _start(client, walkthrough_project, f"{demo_site}/")
    session_id = started["session_id"]
    root = f"{BASE}/{walkthrough_project}/walkthrough/sessions/{session_id}"

    def sign_in(page):
        page.click("text=Sign in")
        page.wait_for_url("**/login")

    _act(session_id, sign_in)
    _poll_until(client, root, lambda p: p["counts"]["navigations"] >= 1)
    assert client.post(f"{root}/finish").status_code == 200
    saved = client.post(f"{root}/save").json()
    segment_ids = saved["segment_ids"]
    assert segment_ids

    # The segments are addressable as this project's evidence, which is what
    # every later generated claim is validated against.
    assert set(segment_ids) <= allowed_segment_ids(api_db, walkthrough_project)

    provider = FakeProvider.failing("the fake provider never answers")
    client.app.dependency_overrides[get_flow_service] = lambda: FlowReconstructionService(
        provider=provider,
        settings=Settings(_env_file=None, flow_repair_attempts=0),
    )
    response = client.post(f"{BASE}/{walkthrough_project}/process", json={})

    # The provider was reached: the walkthrough was accepted as reconstructable
    # source, rather than refused for having nothing to reconstruct from.
    assert response.status_code == 502, response.text
    assert provider.calls, "flow reconstruction never called the provider"

    prompts = "\n".join(call.prompt for call in provider.calls)
    cited = [sid for sid in segment_ids if sid in prompts]
    assert cited == segment_ids, (
        "these walkthrough segments were not put in front of the model: "
        f"{sorted(set(segment_ids) - set(cited))}"
    )
    # And the observations themselves, not just their identifiers.
    assert "the user clicks" in prompts
    assert "navigates to screen" in prompts
