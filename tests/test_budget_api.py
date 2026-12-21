"""The budget endpoints: the cost checkpoint between two paid steps.

The workflow is reconstruct a flow, look at it, then generate tests from it. The
decision in the middle is partly a money decision, and the only way to make it
was to read a ledger row out of the database by hand - which is how a run came to
be started with ₹3.80 remaining against a ₹5.22 reservation.

These endpoints answer it, read-only, before anything is spent. They also carry
the one caveat that matters: every figure is this application's estimate from
recorded tokens, not the provider's invoice.

Offline: no provider, no key. The ledger is the test database's.
"""

import uuid
from typing import Any

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.llm.ledger import ProjectBudgetLedger, project_scope_for
from app.main import create_app
from app.models.budget import LLMBudgetLedger

pytestmark = pytest.mark.usefixtures("ledger_scopes_cleaned")

BASE = "/api/v1"


@pytest.fixture
def scope() -> str:
    return f"test-{uuid.uuid4().hex[:12]}"


@pytest.fixture
def budget_client(
    db_session: Any, db_engine: sa.Engine, scope: str, monkeypatch: pytest.MonkeyPatch
) -> TestClient:
    """A client whose budget endpoints read a ledger row no other test shares.

    The suite turns the project budget off globally so nothing can spend the
    real one; these tests turn it on and point the ledger at the test engine,
    which is the same pairing every other budget test here uses.
    """
    from app.db import get_db

    settings = Settings(
        _env_file=None,
        llm_project_budget_enabled=True,
        # Enforcement on: the safety reserve exists to withhold availability
        # from a ceiling that can refuse, and is deliberately inert when nothing
        # refuses. `test_the_safety_reserve_is_inert_when_nothing_is_enforced`
        # pins the other half.
        llm_budget_enforced=True,
        llm_project_max_cost_inr=400.0,
        llm_budget_scope=scope,
        llm_budget_safety_reserve_inr=10.0,
        llm_max_cost_inr_per_run=60.0,
    )
    monkeypatch.setattr(
        "app.llm.ledger.get_project_ledger",
        # The engine, not the session's connection: the ledger writes and reads
        # in its own short transactions by design, which is why a rolled-back run
        # cannot erase a reservation.
        lambda s=None: ProjectBudgetLedger(settings=settings, engine=db_engine, scope=scope),
    )

    app = create_app()
    app.dependency_overrides[get_db] = lambda: db_session
    app.dependency_overrides[get_settings] = lambda: settings
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


def charge(engine: sa.Engine, scope: str, *, cost: float, calls: int = 1) -> None:
    table = LLMBudgetLedger.__table__
    with engine.begin() as connection:
        connection.execute(
            sa.dialects.postgresql.insert(table)
            .values(scope=scope)
            .on_conflict_do_nothing(index_elements=[table.c.scope])
        )
        connection.execute(
            table.update().where(table.c.scope == scope).values(calls_made=calls, cost_inr=cost)
        )


# --- the deployment-wide view ------------------------------------------------------


def test_the_budget_endpoint_reports_the_three_levels(
    budget_client: TestClient, db_engine: sa.Engine, scope: str
) -> None:
    """Each level under its own name, because they are different promises.

    The audit found the deployment row being read as a per-project allowance; a
    payload that labels it is how that stops happening.
    """
    charge(db_engine, scope, cost=100.0, calls=42)

    body = budget_client.get(f"{BASE}/budget").json()

    assert body["enabled"] is True
    assert body["deployment"]["level"] == "deployment"
    assert body["deployment"]["cost"] == 100.0
    assert body["deployment"]["cost_allowed"] == 400.0
    assert body["deployment"]["cost_remaining"] == 300.0
    assert body["run_ceiling"] == 60.0
    assert body["project"] is None, "no project was named"


def test_the_safe_remaining_is_less_than_the_remaining(
    budget_client: TestClient, db_engine: sa.Engine, scope: str
) -> None:
    """And deliberately so.

    The ledger is this application's arithmetic over recorded tokens, and a
    forensic audit found 67 real calls that predate it entirely - so what is
    safe to commit is less than what is enforced. Conflating the two would
    quietly change the ceiling an operator configured.
    """
    charge(db_engine, scope, cost=100.0)

    body = budget_client.get(f"{BASE}/budget").json()

    assert body["deployment"]["cost_remaining"] == 300.0
    assert body["safety_reserve"] == 10.0
    assert body["safe_remaining"] == 290.0


def test_every_payload_says_the_figures_are_estimates(
    budget_client: TestClient,
) -> None:
    """The caveat travels with the number, not in a docstring somewhere."""
    body = budget_client.get(f"{BASE}/budget").json()

    assert body["cost_basis"] == "application_estimated_not_provider_billed"
    assert body["deployment"]["cost_basis"] == "application_estimated_not_provider_billed"


def test_a_disabled_budget_is_reported_as_disabled(
    db_session: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unbounded spend must never *look* guarded."""
    from app.db import get_db

    settings = Settings(_env_file=None, llm_project_budget_enabled=False)
    app = create_app()
    app.dependency_overrides[get_db] = lambda: db_session
    app.dependency_overrides[get_settings] = lambda: settings
    with TestClient(app) as client:
        body = client.get(f"{BASE}/budget").json()
    app.dependency_overrides.clear()

    assert body["enabled"] is False


# --- one project's own spend -------------------------------------------------------


def test_a_project_s_endpoint_reports_its_own_row_beside_the_deployment_s(
    budget_client: TestClient, db_session: Any, db_engine: sa.Engine, scope: str
) -> None:
    """The cost checkpoint for the two-step workflow."""
    from tests.testgen_fixtures import seed_project

    project_id, _document_id, _segments = seed_project(db_session)
    charge(db_engine, scope, cost=100.0, calls=10)
    charge(db_engine, project_scope_for(scope, project_id), cost=7.5, calls=3)

    body = budget_client.get(f"{BASE}/projects/{project_id}/budget").json()

    assert body["project"]["level"] == "project"
    assert body["project"]["cost"] == 7.5
    assert body["project"]["calls_made"] == 3
    assert body["deployment"]["cost"] == 100.0
    # No per-project ceiling is configured, so the project level cannot refuse -
    # reported as unbounded rather than as a ceiling it does not have.
    assert body["project"]["bounded"] is False
    assert body["project"]["cost_allowed"] is None
    assert body["project"]["cost_remaining"] is None


def test_a_project_that_has_never_called_reads_as_zero(
    budget_client: TestClient, db_session: Any
) -> None:
    """No row is not an error: a project with no calls has spent nothing."""
    from tests.testgen_fixtures import seed_project

    project_id, _document_id, _segments = seed_project(db_session)

    body = budget_client.get(f"{BASE}/projects/{project_id}/budget").json()

    assert body["project"]["cost"] == 0.0
    assert body["project"]["calls_made"] == 0


def test_an_unknown_project_is_a_404(budget_client: TestClient) -> None:
    body = budget_client.get(f"{BASE}/projects/{uuid.uuid4()}/budget")
    assert body.status_code == 404


def test_reading_the_budget_writes_nothing(
    budget_client: TestClient, db_session: Any, db_engine: sa.Engine, scope: str
) -> None:
    """Safe to poll between steps, and safe when the budget is already spent.

    A status endpoint that created a ledger row would make "how much is left?"
    a mutation, and a project row would then exist for a project that never
    called - which is exactly the signal the row is supposed to carry.
    """
    from tests.testgen_fixtures import seed_project

    project_id, _document_id, _segments = seed_project(db_session)
    table = LLMBudgetLedger.__table__

    budget_client.get(f"{BASE}/budget")
    budget_client.get(f"{BASE}/projects/{project_id}/budget")

    with db_engine.begin() as connection:
        rows = (
            connection.execute(
                sa.select(table.c.scope).where(
                    table.c.scope.in_([scope, project_scope_for(scope, project_id)])
                )
            )
            .scalars()
            .all()
        )
    assert rows == [], "no row was created by reading"


# --- what this process will actually call -----------------------------------------


def test_the_configuration_endpoint_reports_the_ceilings_and_no_secret(
    budget_client: TestClient,
) -> None:
    """A pre-flight check: which model, which endpoint, which ceilings.

    Finding this out by making a call and reading it off the result is too late -
    the call is the thing that costs money. Everything here is a configured fact;
    `auth` names the credential *model*, never the credential.
    """
    body = budget_client.get(f"{BASE}/llm/configuration").json()

    assert body["provider"]
    assert body["model"]
    ceilings = body["output_token_ceilings"]
    assert ceilings["flow_document_screens"] == 16_000
    assert ceilings["flow_document_navigation"] == 16_000
    assert ceilings["test_generation"] == 16_000
    assert body["repair_attempts"]["flow"] == 0, "the flow path allows no re-ask today"
    assert body["pricing"]["output_per_million"] > 0

    serialized = str(body)
    for secret in ("api_key", "AIza", "BEGIN PRIVATE KEY", "password"):
        assert secret not in serialized


def test_the_configuration_endpoint_reports_an_unresolvable_endpoint_rather_than_failing(
    db_session: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A misconfiguration has to be *reportable*. That is the whole point."""
    from app.config import get_settings as real_get_settings
    from app.db import get_db

    settings = Settings(
        _env_file=None,
        llm_provider="gemini",
        gemini_use_vertex=True,
        gemini_vertex_project=None,
    )
    app = create_app()
    app.dependency_overrides[get_db] = lambda: db_session
    app.dependency_overrides[real_get_settings] = lambda: settings
    with TestClient(app) as client:
        response = client.get(f"{BASE}/llm/configuration")
    app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.json()["endpoint"] == "unresolved"


def test_the_configuration_endpoint_surfaces_the_effective_screen_maximum(
    budget_client: TestClient,
) -> None:
    """The two limits can disagree, so the tighter one is reported outright.

    A 100-case backstop implies 20,000 output tokens at 200 per case, which a
    16,000-token response cannot carry - so the effective maximum is 15 screens,
    not the 19 the case count alone allows. Leaving an operator to derive that
    is how a request gets refused for a reason nobody expected.
    """
    body = budget_client.get(f"{BASE}/llm/configuration").json()["test_generation_limits"]

    assert body["max_screens_by_case_count"] == 19
    assert body["max_screens_by_response_size"] == 15
    assert body["max_screens_per_request"] == 15, "the tighter of the two"
    assert (
        body["max_total_cases"] * body["estimated_output_tokens_per_case"]
        > body["max_output_tokens"]
    ), "and the disagreement itself is visible in the numbers"


def test_the_payload_says_outright_that_nothing_is_enforced(
    db_session: Any, db_engine: sa.Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The most important fact about the current configuration, stated.

    A payload that reported `enabled: true` and a stack of ceilings, with no
    field saying none of them can refuse, would be true in every individual
    number and misleading as a whole - which is the failure mode this endpoint
    exists to prevent.
    """
    from app.db import get_db

    scope = f"test-{uuid.uuid4().hex[:12]}"
    settings = Settings(
        _env_file=None,
        llm_project_budget_enabled=True,
        llm_budget_enforced=False,
        llm_project_max_cost_inr=400.0,
        llm_budget_scope=scope,
        llm_budget_safety_reserve_inr=10.0,
    )
    monkeypatch.setattr(
        "app.llm.ledger.get_project_ledger",
        lambda s=None: ProjectBudgetLedger(settings=settings, engine=db_engine, scope=scope),
    )
    app = create_app()
    app.dependency_overrides[get_db] = lambda: db_session
    app.dependency_overrides[get_settings] = lambda: settings
    with TestClient(app) as client:
        body = client.get(f"{BASE}/budget").json()
    app.dependency_overrides.clear()

    assert body["enabled"] is True, "spend is still measured"
    assert body["enforced"] is False, "and nothing can refuse"
    # The reserve is reported as what is in force, not what is configured: with
    # nothing refusing there is nothing to withhold from.
    assert body["safety_reserve"] == 0.0
    assert body["configured_safety_reserve"] == 10.0
