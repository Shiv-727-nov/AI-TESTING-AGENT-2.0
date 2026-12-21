"""The development-only offline provider, and the two guards on it.

It exists so the generation workflow can be walked by hand in Swagger without
spending the project's budget: `tests.fakes.FakeProvider` is injected into a
service constructor and so is reachable only from pytest, never from the running
API, which left the generation endpoint unreachable except through a real paid
call.

**The risk it introduces is that it reaches somewhere it should not**, so most
of this module is about that rather than about the suite it produces. Two
independent, deliberate conditions are required - `LLM_PROVIDER` set to the
explicit `offline-fake`, and `APP_ENV` set to `development` - and the second is
applied in `app.llm.factory`, so the ordinary path cannot hand out an offline
provider without it.

No real provider is constructed or called anywhere here.
"""

import uuid
from collections.abc import Iterator

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.config import Settings
from app.core.errors import LLMError
from app.db import get_db
from app.flow.prompt import FlowPromptContext
from app.llm.factory import PROVIDER_BUILDERS, get_provider
from app.llm.offline import MODEL_NAME, PROVIDER_NAME, OfflineProvider
from app.main import create_app
from app.schemas.enums import ExecutionStatus
from app.schemas.flow import Flow
from app.schemas.source import SourceSegment
from app.schemas.testing import TestSuite
from app.testgen.prompt import build_test_suite_prompt
from app.testgen.schemas import GeneratedTestSuite
from tests.testgen_fixtures import (
    FIXTURE_SCREEN_IDS,
    approved_flow_data,
    seed_approved,
)

BASE = "/api/v1/projects"


def settings_for(**overrides: object) -> Settings:
    base: dict[str, object] = {
        "llm_provider": PROVIDER_NAME,
        "app_env": "development",
    }
    return Settings(_env_file=None, **(base | overrides))  # type: ignore[arg-type]


# --- the guards ------------------------------------------------------------------


def test_it_is_registered_under_an_unmistakable_name() -> None:
    """Not "fake": a name nobody sets without meaning to."""
    assert PROVIDER_NAME == "offline-fake"
    assert PROVIDER_NAME in PROVIDER_BUILDERS


def test_development_plus_the_explicit_name_is_what_enables_it() -> None:
    provider = get_provider(settings_for(), metered=False)

    assert isinstance(provider, OfflineProvider)


@pytest.mark.parametrize("app_env", ["staging", "production"])
def test_it_is_refused_outside_development(app_env: str) -> None:
    """The guard that matters, and the reason it lives in the factory.

    A process carrying the setting into staging or production fails loudly at
    construction - before any suite exists - rather than serving fabricated
    cases as though a model had written them.
    """
    with pytest.raises(LLMError) as refused:
        get_provider(settings_for(app_env=app_env))

    assert refused.value.details["app_env"] == app_env
    assert refused.value.details["required_app_env"] == "development"


def test_the_default_configuration_does_not_select_it() -> None:
    """Nothing is enabled by merely running in development."""
    assert Settings(_env_file=None).llm_provider == "anthropic"
    assert Settings(_env_file=None).app_env == "development"


def test_it_refuses_a_schema_that_is_not_a_test_suite() -> None:
    """Flow reconstruction and transcription are not stubbed.

    Returning an empty artifact for them would be a quieter and worse failure
    than refusing, because a reconstruction nobody asked a model for would
    still look like one.
    """

    class NotASuite(BaseModel):
        value: str

    with pytest.raises(LLMError) as refused:
        OfflineProvider(settings=settings_for()).generate_structured(
            schema=NotASuite, prompt="anything", purpose="flow_reconstruction"
        )

    assert refused.value.details["schema"] == "NotASuite"


def test_it_refuses_a_prompt_it_cannot_read_identifiers_from() -> None:
    """It fabricates no IDs, so a prompt without any is a failure, not a guess."""
    with pytest.raises(LLMError) as refused:
        OfflineProvider(settings=settings_for()).generate_structured(
            schema=GeneratedTestSuite, prompt="no sections here", purpose="test_generation"
        )

    assert refused.value.details["screens_found"] == 0


# --- what it produces ------------------------------------------------------------


def segment(ordinal: int, text: str) -> SourceSegment:
    return SourceSegment.model_validate(
        {
            "segment_id": f"seg_abc123_{ordinal:04d}",
            "text": text,
            "source_type": "pdf",
            "ordinal": ordinal,
        }
    )


def built_prompt() -> str:
    """A real generation prompt, built the way the service builds one.

    Pure: the provider reads identifiers out of prompt text, so nothing here
    needs a database. The flow is the shared fixture flow, so the screen and
    segment IDs are the same ones the API tests use.
    """
    flow = Flow.model_validate(approved_flow_data(lambda n: f"seg_abc123_{n:04d}"))
    segments = [segment(n, f"Fixture evidence sentence number {n}.") for n in range(1, 8)]
    return build_test_suite_prompt(
        FlowPromptContext(project_name="Offline check"), flow, segments
    ).user


def test_every_identifier_it_cites_came_from_the_prompt() -> None:
    """The property that makes it honest: it invents nothing.

    Every `screen_id` and every cited `segment_id` is one the prompt already
    contained, so the suite cannot fail the traceability or screen-reference
    gates for an ID that exists only here.
    """
    prompt = built_prompt()

    result = OfflineProvider(settings=settings_for()).generate_structured(
        schema=GeneratedTestSuite, prompt=prompt, purpose="test_generation"
    )
    suite: TestSuite = result.parsed

    for case in suite.qa:
        assert case.screen_id in prompt
        assert case.screen_id in FIXTURE_SCREEN_IDS
    for case in (*suite.qa, *suite.developer):
        for ref in case.source_refs:
            assert ref.segment_id in prompt
    assert result.model == MODEL_NAME
    assert result.response_metadata["model_called"] is False


def test_it_is_deterministic() -> None:
    """Same prompt, byte-identical suite - which is what makes it a fixture."""
    prompt = built_prompt()
    provider = OfflineProvider(settings=settings_for())

    first = provider.generate_structured(
        schema=GeneratedTestSuite, prompt=prompt, purpose="test_generation"
    )
    second = provider.generate_structured(
        schema=GeneratedTestSuite, prompt=prompt, purpose="test_generation"
    )

    assert first.parsed.model_dump_json() == second.parsed.model_dump_json()


def test_every_case_it_produces_is_unrun() -> None:
    """C-08: it has executed nothing and says so."""
    result = OfflineProvider(settings=settings_for()).generate_structured(
        schema=GeneratedTestSuite,
        prompt=built_prompt(),
        purpose="test_generation",
    )

    for case in result.parsed.qa:
        assert case.status is ExecutionStatus.NOT_RUN
        assert case.actual_result is None
        assert case.failure_classification is None


def test_every_case_says_it_is_a_fixture() -> None:
    """So a stored suite cannot be mistaken for reviewable work later."""
    result = OfflineProvider(settings=settings_for()).generate_structured(
        schema=GeneratedTestSuite,
        prompt=built_prompt(),
        purpose="test_generation",
    )

    for case in result.parsed.qa:
        assert any("OFFLINE FAKE provider" in note for note in case.notes)


# --- through the real API, which is what the runbook asks a human to do ----------


@pytest.fixture
def api_db(db_engine: sa.Engine) -> Iterator[Session]:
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
def offline_client(api_db: Session, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """The app as an operator would run it with LLM_PROVIDER=offline-fake.

    Configured through the environment rather than a dependency override, so
    this exercises the same wiring the runbook tells a human to use - including
    the factory guard.
    """
    from app.config import get_settings

    monkeypatch.setenv("LLM_PROVIDER", PROVIDER_NAME)
    monkeypatch.setenv("APP_ENV", "development")
    get_settings.cache_clear()
    app = create_app()
    app.dependency_overrides[get_db] = lambda: api_db
    try:
        with TestClient(app) as client:
            yield client
    finally:
        get_settings.cache_clear()


def test_the_generation_endpoint_works_offline(offline_client: TestClient, api_db: Session) -> None:
    """The runbook's central step, verified rather than asserted in prose.

    This is what makes the Swagger procedure safe to hand over: the endpoint
    answers, the suite passes every gate the service applies, and no provider
    was configured that could have been called.
    """
    seeded = seed_approved(api_db)

    response = offline_client.post(f"{BASE}/{seeded.project_id}/tests", json={})

    assert response.status_code == 201, response.text
    body = response.json()
    assert body["status"] == "succeeded"
    assert body["traceability"]["ok"] is True
    assert body["test_suite_version"]["version_no"] == 1
    assert body["test_suite_version"]["qa_count"] == len(FIXTURE_SCREEN_IDS) * 5
    assert body["test_suite_version"]["developer_count"] == 1
    assert body["flow_version_no"] == 1
    assert body["llm"]["model"] == MODEL_NAME


def test_the_offline_suite_probes_the_declared_constraints(
    offline_client: TestClient, api_db: Session
) -> None:
    """So the runbook's happy path is actually clean.

    The fixture's categories include validation, negative, edge and
    business_rule cases citing the flow's own segments, so
    `behaviour_coverage` has nothing to report. A runbook whose first step
    produced findings would teach a reader to ignore them.
    """
    seeded = seed_approved(api_db)

    body = offline_client.post(f"{BASE}/{seeded.project_id}/tests", json={}).json()

    assert [w["kind"] for w in body["quality_warnings"]] == []


def test_generation_still_requires_an_approved_flow_offline(
    offline_client: TestClient, api_db: Session
) -> None:
    """C-01 is not relaxed by the provider being a fixture."""
    from tests.testgen_fixtures import seed_unapproved

    unapproved = seed_unapproved(api_db)

    response = offline_client.post(f"{BASE}/{unapproved.project_id}/tests", json={})

    assert response.status_code == 404
    assert versions_in(api_db, unapproved.project_id) == 0


def versions_in(session: Session, project_id: uuid.UUID) -> int:
    from app.models.artifact import TestCaseVersion

    return int(
        session.execute(
            sa.select(sa.func.count())
            .select_from(TestCaseVersion)
            .where(TestCaseVersion.project_id == project_id)
        ).scalar_one()
    )


def test_health_says_which_provider_is_configured(offline_client: TestClient) -> None:
    """The runbook's pre-flight check, so offline mode is confirmable up front.

    Without it, the only way to learn whether a process would call a real model
    was to generate and read the model name off the result - after the money
    had been spent.
    """
    body = offline_client.get("/health").json()

    assert body["llm_provider"] == PROVIDER_NAME
    assert body["env"] == "development"
    # The name only: nothing that could carry a credential.
    assert not {k for k in body if "key" in k or "secret" in k or "token" in k}


def test_refusing_a_stage_is_a_configuration_error_not_a_retryable_one() -> None:
    """Asked for a flow, the offline provider can never answer: say so."""
    from app.diagnostics import FailureKind, diagnose

    class NotASuite(BaseModel):
        screens: list[str]

    with pytest.raises(LLMError) as caught:
        OfflineProvider(settings=Settings(_env_file=None)).generate_structured(
            schema=NotASuite, prompt="p", purpose="flow"
        )
    verdict = diagnose(caught.value)
    assert verdict.kind is FailureKind.UNSUPPORTED_MODEL_CONFIG
    assert verdict.retryable is False
    assert "LLM_PROVIDER" in verdict.remediation[0]
