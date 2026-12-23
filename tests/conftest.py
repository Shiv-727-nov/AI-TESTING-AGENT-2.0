"""Shared fixtures, including a real PostgreSQL database for ingestion tests.

The DB fixtures use a **separate** database (the configured name plus
`_test`), created on demand and migrated with Alembic, so the development
database is never touched. Each test runs inside a transaction that is rolled
back afterwards, so tests leave no rows behind.

If PostgreSQL is unreachable, the DB-backed tests skip; the rest of the suite
still runs.
"""

import os
import subprocess
import sys
import tempfile
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.config import Settings, get_settings

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session", autouse=True)
def env_file_free_settings() -> Iterator[None]:
    """Stop the developer's `.env` from deciding what the suite asserts.

    A test that builds a service without passing `settings` gets
    `get_settings()`, which reads `PROJECT_ROOT / .env`. So a local
    `FLOW_STAGED_GENERATION=true` silently moved every such test onto the staged
    path and failed 44 of them — the settings were pinned for a real run, and the
    suite changed shape. Tests must assert the code's own defaults; the modules
    that already care say `Settings(_env_file=None)` explicitly, and this makes
    that the rule rather than the exception.

    **Real environment variables still win**, exactly as they do in production:
    only the *file* source is dropped, so CI keeps configuring the suite by
    exporting variables. `DATABASE_URL` is the one value a developer's `.env`
    legitimately supplies to the tests, so it is carried across before the file
    is dropped — database discovery is unchanged.
    """
    resolved = Settings().database_url
    os.environ.setdefault("DATABASE_URL", resolved)

    previous = Settings.model_config["env_file"]
    Settings.model_config["env_file"] = None
    get_settings.cache_clear()
    with tempfile.TemporaryDirectory(prefix="flow-telemetry-tests-") as telemetry:
        # Call telemetry is on by default, and its default directory is inside
        # the repository. A suite that writes there leaves artifacts behind and
        # mixes test calls into a real run's cost record, so it is redirected for
        # the session. A test that asserts *on* telemetry passes its own
        # directory explicitly, which still wins over this.
        os.environ["FLOW_TELEMETRY_DIR"] = telemetry
        # The project-wide ledger writes on its OWN engine, built from
        # `DATABASE_URL` at `app.db` import time — which is the *development*
        # database, not the `_test` one these fixtures create. Leaving it on
        # would make the suite spend the real project budget and would couple
        # every test to one shared mutable row. It is therefore off by default
        # here; the tests that exercise it build a `ProjectBudgetLedger` with the
        # test engine and their own scope, which is also how they prove a caller
        # cannot bypass it.
        os.environ["LLM_PROJECT_BUDGET_ENABLED"] = "false"
        # Transcript call pacing exists to keep a long conversation's calls
        # inside a real provider's rate limit. A fake provider has no rate
        # limit, so pacing here would only make the suite sleep — six seconds
        # per transcript call, which is minutes across the suite for no signal.
        # The tests that prove pacing works set their own interval and drive an
        # injected clock, so they never sleep either.
        os.environ["TRANSCRIPT_MIN_CALL_INTERVAL_SECONDS"] = "0"
        # Token pacing is the same story and needs the same treatment: a fake
        # provider answers instantly, so a suite that sends 5k-15k-token
        # prompts back to back fills the rolling window in milliseconds and
        # then waits a real minute for it to drain. The tests that prove it
        # works drive an injected clock and never sleep either.
        os.environ["TRANSCRIPT_MAX_INPUT_TOKENS_PER_MINUTE"] = "0"
        # The execution tests drive real browsers against fixture servers on
        # this machine. Production refuses loopback targets unless an operator
        # lists them (app.execution.url_safety); the suite lists them the same
        # way rather than switching the check off.
        os.environ.setdefault("EXECUTION_ALLOWED_PRIVATE_HOSTS", '["127.0.0.1", "localhost"]')
        get_settings.cache_clear()
        try:
            yield
        finally:
            os.environ.pop("FLOW_TELEMETRY_DIR", None)
            os.environ.pop("LLM_PROJECT_BUDGET_ENABLED", None)
            os.environ.pop("TRANSCRIPT_MIN_CALL_INTERVAL_SECONDS", None)
            os.environ.pop("TRANSCRIPT_MAX_INPUT_TOKENS_PER_MINUTE", None)
            os.environ.pop("EXECUTION_ALLOWED_PRIVATE_HOSTS", None)
            Settings.model_config["env_file"] = previous
            get_settings.cache_clear()


@pytest.fixture(scope="session")
def test_database_url() -> str:
    """URL of the test database, creating it if it does not exist."""
    url = sa.engine.make_url(get_settings().database_url)
    if url.database is None:
        pytest.skip("DATABASE_URL names no database")
    test_url = url.set(database=f"{url.database}_test")

    admin_engine = sa.create_engine(url.set(database="postgres"), isolation_level="AUTOCOMMIT")
    try:
        with admin_engine.connect() as connection:
            exists = connection.execute(
                sa.text("SELECT 1 FROM pg_database WHERE datname = :name"),
                {"name": test_url.database},
            ).scalar()
            if not exists:
                connection.execute(sa.text(f'CREATE DATABASE "{test_url.database}"'))
    except sa.exc.OperationalError as exc:
        pytest.skip(f"PostgreSQL is not reachable: {exc.__class__.__name__}")
    finally:
        admin_engine.dispose()

    return test_url.render_as_string(hide_password=False)


@pytest.fixture(scope="session")
def migrated_database(test_database_url: str) -> str:
    """Apply Alembic migrations to the test database once per session."""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from alembic.config import main; main(['upgrade', 'head'])",
        ],
        cwd=PROJECT_ROOT,
        env={**os.environ, "DATABASE_URL": test_database_url},
        capture_output=True,
        text=True,
        check=False,  # the failure is reported below with alembic's stderr
    )
    if result.returncode != 0:
        pytest.fail(f"alembic upgrade failed on the test database:\n{result.stderr}")
    return test_database_url


@pytest.fixture(scope="session")
def db_engine(migrated_database: str) -> Iterator[sa.Engine]:
    engine = sa.create_engine(migrated_database)
    try:
        yield engine
    finally:
        engine.dispose()


@pytest.fixture
def db_session(db_engine: sa.Engine) -> Iterator[Session]:
    """A session wrapped in a transaction that is always rolled back."""
    connection = db_engine.connect()
    transaction = connection.begin()
    session = Session(bind=connection, autoflush=False, expire_on_commit=False)
    try:
        yield session
    finally:
        session.close()
        transaction.rollback()
        connection.close()


@pytest.fixture
def project_id(db_session: Session) -> uuid.UUID:
    """A project to hang ingested documents on."""
    from app.models import Project, Website

    website = Website(name=f"Test site {uuid.uuid4().hex[:8]}", base_url="https://example.test")
    project = Project(website=website, name="Ingestion test project")
    db_session.add(project)
    db_session.flush()
    return project.id


@pytest.fixture
def ledger_scopes_cleaned(db_engine: sa.Engine) -> Iterator[None]:
    """Remove the `llm_budget_ledger` rows a test commits, and only those.

    `ProjectBudgetLedger` writes on its **own** connection and commits
    immediately. That is deliberate, not an oversight: a reservation has to
    survive the rollback of the failed run that incurred it, which is precisely
    the spend most worth recording (see `app.llm.ledger`). The consequence for
    the suite is that `db_session`'s rollback cannot reach those rows, so every
    test metering a fresh scope left one committed row behind for good — 52 per
    full run, growing without bound.

    They are removed here instead, and **by identity rather than by name**: the
    scopes present before the test are recorded, and only scopes that appeared
    during it are deleted. Matching a `test-` prefix would be shorter, but it
    would also be a standing rule about what a real scope may be called; this
    cannot touch a row the test did not create, even one an application path
    wrote concurrently.

    Application budget semantics are untouched. The ledger still commits on its
    own connection, still reserves before every call, and no assertion is
    relaxed — the rows are cleaned up *after* the test has finished asserting on
    them.
    """
    from app.models.budget import LLMBudgetLedger, LLMBudgetReservation

    table = LLMBudgetLedger.__table__
    held = LLMBudgetReservation.__table__
    with db_engine.begin() as connection:
        before = set(connection.execute(sa.select(table.c.scope)).scalars())
        held_before = set(connection.execute(sa.select(held.c.id)).scalars())
    try:
        yield
    finally:
        with db_engine.begin() as connection:
            created = set(connection.execute(sa.select(table.c.scope)).scalars()) - before
            if created:
                connection.execute(sa.delete(table).where(table.c.scope.in_(created)))
            # The per-reservation rows (R-08) the test's ledgers left, same rule.
            new_held = set(connection.execute(sa.select(held.c.id)).scalars()) - held_before
            if new_held:
                connection.execute(sa.delete(held).where(held.c.id.in_(new_held)))


@pytest.fixture(scope="module")
def demo_site() -> Iterator[str]:
    """A real, local website for the walkthrough tests to walk through.

    Serves `tests.walkthrough_site`'s four pages on loopback and yields the base
    URL, e.g. `http://127.0.0.1:54321`. Module-scoped: starting a server is
    cheap but not free, and every test in a walkthrough module wants the same
    one. Nothing starts unless a test asks for it.

    It lives here rather than beside the pages because importing a fixture into
    a test module makes every test that names it a redefinition of the imported
    symbol; asking for it by parameter name does not.
    """
    import threading
    from http.server import ThreadingHTTPServer

    from tests.walkthrough_site import SiteHandler

    server = ThreadingHTTPServer(("127.0.0.1", 0), SiteHandler)
    thread = threading.Thread(target=server.serve_forever, name="demo-site", daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    try:
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.fixture(scope="module")
def demo_app() -> Iterator[str]:
    """A local application with a sign-in, for end-to-end execution tests.

    Serves `tests.demo_app` on loopback and yields the base URL. Module-scoped
    for the same reason `demo_site` is: starting a server is cheap but not
    free, and every test in a module wants the same one.

    Separate from `demo_site` on purpose. That one exists to be *walked
    through*; this one exists to be *executed against*, which needs a page
    that is unreachable without a session and controls addressable by each of
    the locator strategies in turn.
    """
    import threading
    from http.server import ThreadingHTTPServer

    from tests.demo_app import DemoAppHandler

    server = ThreadingHTTPServer(("127.0.0.1", 0), DemoAppHandler)
    thread = threading.Thread(target=server.serve_forever, name="demo-app", daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    try:
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
