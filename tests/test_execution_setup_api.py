"""Execution Setup's two endpoints, and the 500s they used to return.

**The bug these were written for.** The Execution Setup screen showed
"Could not load the execution configuration - 500 Internal Server Error" and
"Could not load readiness - 500 Internal Server Error". Both endpoints call
`resolve_settings`, which selects from `execution_configs`. That table arrives
in migration `e8a3c0d41b77`, and a database stamped at the previous revision
does not have it - so psycopg raised `UndefinedTable`, SQLAlchemy wrapped it as
`ProgrammingError`, nothing in the router caught it because it is not an
`AppError`, and FastAPI answered 500 with no log entry explaining why.

Two things are pinned here, and they are different:

* **the diagnosis.** An unmigrated database is now `ExecutionSchemaMissing` -
  503, naming the relation, the SQLSTATE and `alembic upgrade head`. It is not
  silently defaulted: a screen showing a configuration that is stored nowhere
  would be worse than an error, and the next save would fail just as hard.
* **the floor under everything else.** Any unexpected exception in these
  endpoints is logged with its traceback and answered 500 with a stable code
  and nothing quoted from the exception. The original failure was invisible in
  the log; that cannot happen again.

Reproducing the real error without risking the test database: a transaction-
local `SET LOCAL search_path TO pg_temp` makes `execution_configs` unresolvable
for the rest of that transaction and reverts on rollback. No DDL, nothing
dropped, and the error raised is the genuine psycopg `UndefinedTable` rather
than a hand-built stand-in.

Offline throughout: no provider, no browser, no network. `convert_suite` is a
pure function, and neither endpoint dispatches anything.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Iterator
from typing import Any

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.db import get_db
from app.execution.configuration import ExecutionSchemaMissing, load_settings
from app.main import create_app
from app.models.project import Project
from app.models.website import Website
from tests.execution_local_fixtures import seed_local_fixture_project

BASE = "/api/v1/projects"

#: `EXECUTION_BASE_URL` is set so `dispatch_configured` is true and readiness
#: carries no `execution_not_configured` finding. The endpoints never contact
#: it: both are read-only and neither dispatches.
OFFLINE_SETTINGS = {"_env_file": None, "execution_base_url": "http://execution.test"}


# --- fixtures -----------------------------------------------------------------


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
    app.dependency_overrides[get_settings] = lambda: Settings(**OFFLINE_SETTINGS)
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


@pytest.fixture
def approved(api_db: Session) -> Any:
    """A project with an approved suite pinned to a flow version."""
    return seed_local_fixture_project(api_db)


@pytest.fixture
def unapproved(api_db: Session) -> Project:
    """A real project that has approved nothing."""
    website = Website(
        id=uuid.uuid4(), name=f"w{uuid.uuid4().hex[:6]}", base_url="http://unapproved.test"
    )
    project = Project(id=uuid.uuid4(), website_id=website.id, name="nothing approved")
    api_db.add_all([website, project])
    api_db.flush()
    return project


def hide_execution_configs(session: Session) -> None:
    """Make `execution_configs` - and only it - unresolvable in this transaction.

    Renamed rather than dropped, and inside the test's own transaction, which
    the `api_db` fixture always rolls back: Postgres DDL is transactional, so
    the table is back the moment the test ends and nothing can leave the test
    database broken.

    Renaming one relation rather than clearing `search_path` matters. Hiding
    every table makes `require_project` fail first, on `projects`, which is a
    different error from the one being reproduced - and the test would pass for
    the wrong reason. This way the request gets as far as `resolve_settings`,
    exactly as it did in production, and the error raised there is the genuine
    psycopg `UndefinedTable`.
    """
    session.execute(sa.text("ALTER TABLE execution_configs RENAME TO execution_configs__hidden"))


# --- 1. configuration loads --------------------------------------------------


def test_configuration_loads_for_an_existing_project(client: TestClient, approved: Any) -> None:
    """The first of the two endpoints that was answering 500."""
    response = client.get(f"{BASE}/{approved.project_id}/execution/config")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["project_id"] == str(approved.project_id)
    assert body["resolved"]["timeout_seconds"] > 0
    assert body["capabilities"]["contract_version"] == 2
    assert body["dispatch_configured"] is True
    assert body["runner_mode"] == "http"
    # The browser is reported for the engine that will actually run, not for the
    # vendored copy regardless of mode. This asserted `"Chromium"` while
    # `runner_mode` was `http` - telling an operator the service drives one
    # browser when it drives three. See `app.execution.parity`.
    assert body["capabilities"]["engine"]["mode"] == "http"
    assert body["capabilities"]["engine"]["browsers"] == ["chromium", "firefox", "webkit"]
    assert "Firefox" in body["capabilities"]["browser"]
    assert body["capabilities"]["engine_gaps"] == [], "http withholds nothing"


def test_configuration_of_an_unapproved_project_still_loads(
    client: TestClient, unapproved: Project
) -> None:
    """Configuration does not depend on an approval.

    A project can be configured before anything is approved - that is the
    normal order - so this must not inherit readiness's 404.
    """
    response = client.get(f"{BASE}/{unapproved.id}/execution/config")

    assert response.status_code == 200, response.text
    assert response.json()["settings"] is None


# --- 2. nothing saved yet ----------------------------------------------------


def test_nothing_saved_reads_as_null_rather_than_the_defaults(
    client: TestClient, approved: Any
) -> None:
    """ "Never configured" is its own state, and the payload says so.

    `settings: null` beside `resolved` carrying the API defaults. Collapsing
    the two would make the screen present defaults as choices somebody made,
    and there would be no way to tell a saved value from an inherited one.
    """
    body = client.get(f"{BASE}/{approved.project_id}/execution/config").json()

    assert body["settings"] is None
    assert body["resolved"]["configured"] is False
    assert body["resolved"]["base_url_override"] is None
    assert body["resolved"]["include_exploratory"] is False
    # And the defaults really are the documented ones.
    defaults = Settings(**OFFLINE_SETTINGS)
    assert body["resolved"]["timeout_seconds"] == defaults.execution_timeout_seconds
    assert body["resolved"]["max_concurrency"] == defaults.execution_max_concurrency


def test_a_saved_configuration_is_reported_as_saved(client: TestClient, approved: Any) -> None:
    """The round trip the screen depends on, and the contract it must keep."""
    saved = client.put(
        f"{BASE}/{approved.project_id}/execution/config",
        json={"base_url_override": "https://staging.test", "max_concurrency": 3},
    )
    assert saved.status_code == 200, saved.text

    body = client.get(f"{BASE}/{approved.project_id}/execution/config").json()
    assert body["settings"]["base_url_override"] == "https://staging.test"
    assert body["resolved"]["configured"] is True
    assert body["resolved"]["max_concurrency"] == 3


# --- 3. readiness ------------------------------------------------------------


def test_readiness_loads_for_a_project_with_an_approved_suite(
    client: TestClient, approved: Any
) -> None:
    """The second endpoint that was answering 500."""
    response = client.get(f"{BASE}/{approved.project_id}/execution/readiness")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["suite_version_no"] == approved.suite_version_no
    assert body["flow_version_no"] == approved.flow_version_no
    assert body["counts"]["qa_total"] == 7
    # Six of seven, since QA-006 and QA-007 both convert - one grounded on the
    # capture, one on the approved flow's declaration. QA-004 is the only one
    # ineligible: it names neither an element nor a text.
    assert body["counts"]["eligible"] == 6
    assert {case["test_id"] for case in body["cases"] if not case["eligible"]} == {"QA-004"}
    assert body["ready"] is True
    # Unsupported-case detection still works - the point of the screen.
    assert body["counts"]["developer_unsupported"] == 2
    assert {case["test_id"] for case in body["developer_cases"]} == {"UT-001", "UT-002"}
    assert all(case["supported"] is False for case in body["developer_cases"])


def test_readiness_without_an_approved_suite_is_a_404(
    client: TestClient, unapproved: Project
) -> None:
    """Not a 500, and not an empty readiness that looks ready.

    The project exists; what is missing is an approval, which is a step the
    operator takes. 404 is what the export and execute endpoints already give
    for the same reason.
    """
    response = client.get(f"{BASE}/{unapproved.id}/execution/readiness")

    assert response.status_code == 404
    assert "approved" in response.text.lower()


def test_readiness_reports_a_blocking_finding_rather_than_claiming_ready(
    client: TestClient, approved: Any
) -> None:
    """A real blocker must not come back as success.

    With no runner configured at all, `ready` is false and the finding is
    marked blocking - the screen refuses to offer a run it knows cannot happen.
    """
    app = create_app()
    app.dependency_overrides[get_db] = client.app.dependency_overrides[get_db]
    app.dependency_overrides[get_settings] = lambda: Settings(_env_file=None)
    with TestClient(app) as unconfigured:
        body = unconfigured.get(f"{BASE}/{approved.project_id}/execution/readiness").json()

    assert body["ready"] is False
    blocking = [finding for finding in body["findings"] if finding["blocking"]]
    assert [finding["code"] for finding in blocking] == ["execution_not_configured"]
    assert blocking[0]["details"]["setting"] == "EXECUTION_BASE_URL"


# --- 4. project identity -----------------------------------------------------


@pytest.mark.parametrize(
    "path",
    ["execution/config", "execution/readiness", "execution/developer-report"],
)
def test_an_unknown_project_is_a_404_not_a_500(client: TestClient, path: str) -> None:
    response = client.get(f"{BASE}/{uuid.uuid4()}/{path}")

    assert response.status_code == 404, response.text


@pytest.mark.parametrize(
    "path",
    ["execution/config", "execution/readiness"],
)
def test_a_malformed_project_id_is_a_422(client: TestClient, path: str) -> None:
    """FastAPI's own path validation, which must not become a 500 either."""
    response = client.get(f"{BASE}/not-a-uuid/{path}")

    assert response.status_code == 422


def test_saving_against_an_unknown_project_is_a_404(client: TestClient) -> None:
    response = client.put(
        f"{BASE}/{uuid.uuid4()}/execution/config", json={"include_exploratory": True}
    )

    assert response.status_code == 404


# --- 5. the actual cause of the reported 500s --------------------------------


def test_an_unmigrated_database_is_diagnosed_rather_than_a_500(
    client: TestClient, api_db: Session, approved: Any
) -> None:
    """**The regression test for the reported bug.**

    With `execution_configs` unresolvable, the configuration endpoint used to
    answer a bare 500. It now answers 503 and names the migration.
    """
    hide_execution_configs(api_db)

    response = client.get(f"{BASE}/{approved.project_id}/execution/config")

    assert response.status_code == 503, response.text
    detail = response.json()["detail"]
    assert detail["code"] == "execution_schema_missing"
    assert detail["details"]["relation"] == "execution_configs"
    assert detail["details"]["sqlstate"] == "42P01"
    assert detail["details"]["remedy"] == "alembic upgrade head"
    assert detail["details"]["expected_revision"] == "e8a3c0d41b77"
    assert "alembic upgrade head" in detail["message"]


def test_an_unmigrated_database_is_diagnosed_on_the_readiness_endpoint_too(
    client: TestClient, api_db: Session, approved: Any
) -> None:
    """The other reported 500, from the same cause and the same call."""
    hide_execution_configs(api_db)

    response = client.get(f"{BASE}/{approved.project_id}/execution/readiness")

    assert response.status_code == 503, response.text
    assert response.json()["detail"]["code"] == "execution_schema_missing"


def test_an_unmigrated_database_is_diagnosed_on_the_save_path(
    client: TestClient, api_db: Session, approved: Any
) -> None:
    """A save that cannot be stored must not look like one that was."""
    hide_execution_configs(api_db)

    response = client.put(
        f"{BASE}/{approved.project_id}/execution/config",
        json={"environment_label": "staging"},
    )

    assert response.status_code == 503, response.text
    assert response.json()["detail"]["code"] == "execution_schema_missing"


def test_the_diagnosis_exposes_nothing_about_the_connection(
    client: TestClient, api_db: Session, approved: Any
) -> None:
    """A diagnostic may name the relation. It may not name the database.

    The response carries no URL, host, user, password or SQL - only what an
    operator needs in order to fix it.
    """
    hide_execution_configs(api_db)

    body = client.get(f"{BASE}/{approved.project_id}/execution/config").text.lower()

    for leaked in (
        "postgresql",
        "psycopg",
        "password",
        "@localhost",
        "127.0.0.1",
        "select ",
        "database_url",
    ):
        assert leaked not in body, f"the response leaked {leaked!r}"


def test_the_schema_error_is_raised_by_the_service_not_only_the_router(
    api_db: Session, approved: Any
) -> None:
    """The diagnosis lives with the query, so every caller gets it.

    Pinned at the service layer as well, because `resolve_settings` is called
    by the dispatch endpoint too - a run must refuse for a stated reason rather
    than crash.
    """
    hide_execution_configs(api_db)

    with pytest.raises(ExecutionSchemaMissing):
        load_settings(api_db, project_id=approved.project_id)


def test_a_database_error_that_is_not_a_schema_problem_is_not_relabelled(
    api_db: Session, approved: Any
) -> None:
    """Only `undefined_table` / `undefined_column` become the schema error.

    A different database failure must keep its own identity, or the diagnosis
    would start telling operators to run a migration for unrelated faults.
    """
    from sqlalchemy.exc import OperationalError

    class Broken:
        def get(self, *_: object, **__: object) -> None:
            raise OperationalError("SELECT 1", {}, Exception("connection lost"))

    with pytest.raises(OperationalError):
        load_settings(Broken(), project_id=approved.project_id)  # type: ignore[arg-type]


# --- 6. the floor under every other failure ----------------------------------


def test_an_unexpected_failure_is_logged_and_answered_safely(
    client: TestClient,
    approved: Any,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The lesson of the original bug: a 500 must leave evidence.

    The first 500 was invisible - no log line, no code, nothing to act on. Any
    unexpected exception now produces a logged traceback and a response with a
    stable code and nothing quoted from the exception.
    """
    import app.api.v1.execution as endpoints

    def boom(*_: object, **__: object) -> None:
        raise RuntimeError("an unexpected defect with /etc/secret in its message")

    monkeypatch.setattr(endpoints, "read_readiness", boom)

    with caplog.at_level(logging.ERROR, logger="app.api.v1.execution"):
        response = client.get(f"{BASE}/{approved.project_id}/execution/readiness")

    assert response.status_code == 500
    detail = response.json()["detail"]
    assert detail["code"] == "execution_internal_error"
    assert detail["details"]["operation"] == "readiness"
    assert detail["details"]["project_id"] == str(approved.project_id)
    # The exception's own text never reaches the client.
    assert "/etc/secret" not in response.text
    assert "RuntimeError" not in response.text

    # But it is in the log, with a traceback.
    assert any(record.levelno == logging.ERROR and record.exc_info for record in caplog.records), (
        "the failure was not logged with a traceback"
    )
    assert "RuntimeError" in caplog.text
    assert str(approved.project_id) in caplog.text


def test_a_described_failure_keeps_its_own_status_code(client: TestClient, approved: Any) -> None:
    """The guard must not flatten domain errors into 500s.

    An invalid base URL is a 422 from the contract, and still is.
    """
    response = client.put(
        f"{BASE}/{approved.project_id}/execution/config",
        json={"base_url_override": "staging.example.com"},
    )

    assert response.status_code == 422
    assert load_settings(client_db(client), project_id=approved.project_id) is None


def client_db(client: TestClient) -> Session:
    """The session the test client is bound to."""
    return client.app.dependency_overrides[get_db]()


# --- 7. the surrounding contracts are untouched ------------------------------


def test_the_configuration_contract_still_refuses_unsupported_settings(
    client: TestClient, approved: Any
) -> None:
    """Validation was not loosened to make the 500 go away."""
    for payload in ({"browser": "firefox"}, {"record_video": True}, {"timeout_seconds": 0}):
        response = client.put(f"{BASE}/{approved.project_id}/execution/config", json=payload)
        assert response.status_code == 422, payload


def test_project_isolation_holds_on_the_configuration_endpoints(
    client: TestClient, api_db: Session, approved: Any
) -> None:
    """One project's settings are not another's."""
    other = seed_local_fixture_project(api_db, name="other")

    client.put(
        f"{BASE}/{approved.project_id}/execution/config",
        json={"environment_label": "mine"},
    )

    assert client.get(f"{BASE}/{other.project_id}/execution/config").json()["settings"] is None
    saved = load_settings(api_db, project_id=approved.project_id)
    assert saved is not None and saved.environment_label == "mine"


def test_saving_does_not_touch_the_approved_suite(
    client: TestClient, api_db: Session, approved: Any
) -> None:
    """Configuration is beside the artifact, never inside it."""
    from app.models.artifact import TestCaseVersion
    from app.schemas.testing import TestSuite

    before = TestSuite.model_validate(
        api_db.get(TestCaseVersion, approved.suite_version_id).artifact
    )

    client.put(
        f"{BASE}/{approved.project_id}/execution/config",
        json={"base_url_override": "https://staging.test"},
    )
    api_db.expire_all()

    after = TestSuite.model_validate(
        api_db.get(TestCaseVersion, approved.suite_version_id).artifact
    )
    assert after.model_dump(mode="json") == before.model_dump(mode="json")


def test_the_execution_configs_table_matches_its_model(db_engine: sa.Engine) -> None:
    """The prerequisite itself, asserted where the suite can see it.

    If this fails, the test database is behind the migrations - which is
    exactly the condition that produced the reported 500s, and the message says
    what to do about it.
    """
    inspector = sa.inspect(db_engine)
    assert "execution_configs" in inspector.get_table_names(), (
        "the test database has no `execution_configs` table; run `alembic upgrade head`"
    )

    from app.models.execution import ExecutionConfig

    migrated = {column["name"] for column in inspector.get_columns("execution_configs")}
    declared = {column.name for column in ExecutionConfig.__table__.columns}
    assert declared == migrated


def test_an_unsaved_configuration_does_not_block_a_readiness_read(
    client: TestClient, approved: Any
) -> None:
    """The two endpoints are independent, which is what the screen relies on.

    Setup loads both and reports their failures separately, so a project with
    no saved configuration must still get a readiness answer.
    """
    config = client.get(f"{BASE}/{approved.project_id}/execution/config").json()
    readiness = client.get(f"{BASE}/{approved.project_id}/execution/readiness").json()

    assert config["settings"] is None
    assert readiness["settings"] is None
    assert readiness["ready"] is True
    codes = {finding["code"] for finding in readiness["findings"]}
    assert "not_configured" in codes
    # ...and it is advisory, not blocking: the defaults are a usable state.
    not_configured = next(
        finding for finding in readiness["findings"] if finding["code"] == "not_configured"
    )
    assert not_configured["blocking"] is False
