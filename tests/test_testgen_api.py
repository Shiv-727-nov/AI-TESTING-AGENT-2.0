"""Test generation API tests (M5, step 6).

The provider seam is always a `FakeProvider`, injected by overriding
`app.api.v1.tests.get_testgen_service`, so there is no API key, no network and
no vendor SDK import.

The session fixture joins the outer test transaction with
`join_transaction_mode="create_savepoint"`, so the router's real `db.commit()`
is exercised for what it is while still being rolled back at teardown — the
same arrangement `tests/test_flow_api.py` uses. The shared `db_session`
fixture in `conftest.py` is left untouched.

Needs PostgreSQL; skips without it.
"""

import uuid
from collections.abc import Iterator

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.api.v1.tests import get_testgen_service
from app.config import Settings
from app.core.errors import LLMError
from app.db import get_db
from app.main import create_app
from app.models.artifact import TestCaseVersion as SuiteVersionRow
from app.schemas.flow import Flow
from app.testgen.service import TestGenerationService
from tests.fakes import FakeProvider
from tests.testgen_fixtures import (
    FIXTURE_SCREEN_IDS,
    QA_CASES_PER_SCREEN,
    Seeded,
    approve_flow,
    qa_only_suite,
    seed_approved,
    seed_unapproved,
    suite_citing_a_foreign_segment,
    suite_referencing_an_absent_screen,
    suite_with_an_unsourced_case,
    superseding_flow_data,
    valid_suite_payload,
)

BASE = "/api/v1/projects"

#: What `valid_suite_payload` produces, derived rather than restated: QA
#: coverage is per screen, so the happy-path suite's size follows the fixture
#: flow's screen count and would otherwise go stale here every time either
#: changes.
EXPECTED_QA_COUNT = len(FIXTURE_SCREEN_IDS) * QA_CASES_PER_SCREEN
EXPECTED_DEVELOPER_COUNT = 2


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


def build_client(api_db: Session, *responses: object, **overrides: object) -> TestClient:
    """A client whose generation service answers with `responses`, in order."""
    app = create_app()
    app.dependency_overrides[get_db] = lambda: api_db
    if responses:
        provider = FakeProvider(*responses)
        app.dependency_overrides[get_testgen_service] = lambda: TestGenerationService(
            provider=provider,
            settings=Settings(
                _env_file=None,
                testgen_max_gap_fill_passes=0,
                # The provider is a FakeProvider; the settings say so.
                **{"llm_provider": "offline-fake", **overrides},
            ),
        )
    return TestClient(app)


@pytest.fixture
def seeded(api_db: Session) -> Seeded:
    return seed_approved(api_db)


def client_for(api_db: Session, *responses: object) -> Iterator[TestClient]:
    with build_client(api_db, *responses) as test_client:
        yield test_client


@pytest.fixture
def client(api_db: Session, seeded: Seeded) -> Iterator[TestClient]:
    """The happy-path client: one scripted, valid suite."""
    yield from client_for(api_db, valid_suite_payload(seeded))


def versions_of(session: Session, project_id: uuid.UUID) -> list[SuiteVersionRow]:
    return list(
        session.execute(
            sa.select(SuiteVersionRow)
            .where(SuiteVersionRow.project_id == project_id)
            .order_by(SuiteVersionRow.version_no)
        ).scalars()
    )


def generate(client: TestClient, project_id: uuid.UUID, **body: object) -> object:
    return client.post(f"{BASE}/{project_id}/tests", json=body)


# --- POST /tests: happy path -------------------------------------------------------


def test_successful_generation_returns_201(client: TestClient, seeded: Seeded) -> None:
    response = generate(client, seeded.project_id)
    assert response.status_code == 201, response.text


def test_an_empty_body_is_the_normal_request(client: TestClient, seeded: Seeded) -> None:
    """Nothing is required: the flow and the segments are both resolved."""
    assert client.post(f"{BASE}/{seeded.project_id}/tests", json={}).status_code == 201


def test_the_generated_version_is_persisted(
    client: TestClient, api_db: Session, seeded: Seeded
) -> None:
    generate(client, seeded.project_id)
    rows = versions_of(api_db, seeded.project_id)

    assert len(rows) == 1
    assert rows[0].version_no == 1
    assert rows[0].is_current is True
    assert rows[0].created_by == "ai:fake-model-1"


def test_created_by_is_honoured(client: TestClient, api_db: Session, seeded: Seeded) -> None:
    generate(client, seeded.project_id, created_by="pipeline:nightly")
    # R-27: kept beside the model, never in its place.
    created_by = versions_of(api_db, seeded.project_id)[0].created_by
    assert created_by.startswith("ai:")
    assert created_by.endswith("(requested by pipeline:nightly)")


def test_the_post_invokes_the_generation_service(api_db: Session, seeded: Seeded) -> None:
    """Requirement 15: the router delegates, it does not generate.

    Observed from both ends: the injected service's provider was called, and
    the router itself contains no generation machinery.
    """
    from pathlib import Path

    import app.api.v1.tests as module

    provider = FakeProvider(valid_suite_payload(seeded))
    app = create_app()
    app.dependency_overrides[get_db] = lambda: api_db
    app.dependency_overrides[get_testgen_service] = lambda: TestGenerationService(
        provider=provider, settings=Settings(_env_file=None, testgen_max_gap_fill_passes=0)
    )
    with TestClient(app) as test_client:
        assert generate(test_client, seeded.project_id).status_code == 201

    assert provider.call_count == 1
    assert provider.purposes == ["test_generation"]

    source = Path(module.__file__).read_text(encoding="utf-8")
    for forbidden in (
        "build_test_suite_prompt",
        "generate_structured",
        "append_version",
        "check_traceability",
        "unknown_screen_ids",
        "RunBudget",
    ):
        assert forbidden not in source, f"the router must not do {forbidden} itself"


def test_the_response_matches_the_generate_contract(client: TestClient, seeded: Seeded) -> None:
    """Requirement 6/14: the response is `GenerateTestsResponse`, exactly."""
    from app.testgen.schemas import GenerateTestsResponse

    body = generate(client, seeded.project_id).json()

    assert set(body) == set(GenerateTestsResponse.model_fields)
    assert GenerateTestsResponse.model_validate(body)
    assert body["status"] == "succeeded"
    assert body["test_suite_version"]["version_no"] == 1
    assert body["test_suite_version"]["qa_count"] == EXPECTED_QA_COUNT
    assert body["test_suite_version"]["developer_count"] == EXPECTED_DEVELOPER_COUNT
    assert body["traceability"]["ok"] is True
    assert body["llm"]["provider"] == "fake"
    assert body["flow_version_no"] == seeded.approved_version_no
    assert body["flow_version_id"] == str(seeded.approved_version_id)


def test_the_generation_response_omits_the_artifact(client: TestClient, seeded: Seeded) -> None:
    """A summary, not the suite: the artifact is read back from a GET."""
    body = generate(client, seeded.project_id).json()
    assert "test_suite" not in body["test_suite_version"]


def test_the_approved_flow_is_used_not_the_current_one(api_db: Session, seeded: Seeded) -> None:
    from app.flow.versioning import append_version as append_flow_version
    from app.models.enums import ArtifactOrigin

    append_flow_version(
        api_db,
        project_id=seeded.project_id,
        flow=Flow.model_validate(superseding_flow_data(seeded.seg)),
        origin=ArtifactOrigin.HUMAN_EDITED,
        created_by="human:reviewer",
    )
    with build_client(api_db, valid_suite_payload(seeded)) as test_client:
        body = generate(test_client, seeded.project_id).json()

    assert body["flow_version_no"] == 1


def test_an_unknown_field_in_the_body_is_rejected(client: TestClient, seeded: Seeded) -> None:
    """`ContractModel` forbids extras, so a typo is a 422 rather than ignored."""
    response = generate(client, seeded.project_id, document_ids=[str(uuid.uuid4())])
    assert response.status_code == 422


def test_an_overlong_actor_is_rejected_at_the_edge(client: TestClient, seeded: Seeded) -> None:
    response = generate(client, seeded.project_id, created_by="x" * 256)
    assert response.status_code == 422


# --- POST /tests: service errors propagate correctly -------------------------------


def test_no_approved_flow_is_404(api_db: Session) -> None:
    unapproved = seed_unapproved(api_db)
    with build_client(api_db, valid_suite_payload(unapproved)) as test_client:
        response = generate(test_client, unapproved.project_id)

    assert response.status_code == 404
    assert "no approved flow" in response.json()["detail"]
    assert versions_of(api_db, unapproved.project_id) == []


def test_unknown_project_is_404(api_db: Session) -> None:
    with build_client(api_db) as test_client:
        response = generate(test_client, uuid.uuid4())

    assert response.status_code == 404
    assert "not found" in response.json()["detail"]


def test_a_traceability_failure_is_422_with_the_structured_payload(
    api_db: Session, seeded: Seeded
) -> None:
    bad = suite_with_an_unsourced_case(seeded)
    with build_client(api_db, bad, bad) as test_client:
        response = generate(test_client, seeded.project_id)

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["code"] == "traceability_error"
    assert detail["details"]["problem_kinds"] == {"missing_refs": 1}
    assert versions_of(api_db, seeded.project_id) == []


def test_a_foreign_segment_citation_is_422(api_db: Session, seeded: Seeded) -> None:
    """The `traceability_error` code a client switches on, over HTTP.

    `testgen_source_ref_enum_max=0` keeps the post-generation validator as the
    gate, which is what produces that code. With the provider-side catalogue
    enum active - the default for a small catalogue since
    `app.testgen.references` - the same citation is refused earlier and arrives
    as `llm_error`, which the test below pins so both codes stay covered.
    """
    bad = suite_citing_a_foreign_segment(seeded)
    with build_client(api_db, bad, bad, testgen_source_ref_enum_max=0) as test_client:
        response = generate(test_client, seeded.project_id)

    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "traceability_error"


def test_a_foreign_citation_refused_by_the_catalogue_contract_names_the_field(
    api_db: Session, seeded: Seeded
) -> None:
    """The default path: refused when parsed, so it is a 502, and still no suite.

    The *code* differs from the test above because the *layer* differs, and that
    is information rather than inconsistency. Refused by the post-generation
    validator it is a rejected artifact — `traceability_error`, 422. Refused
    while the response is parsed it is the provider not honouring the schema it
    was given, which is the same class of failure as
    `test_a_suite_missing_developer_cases_is_502` and maps the same way, through
    the router's `LLMError` branch. `app.api.v1.flow` answers a schema mismatch
    identically, so one convention covers both pipelines.

    What a client acts on is the structured detail, and it is actionable either
    way: the exact field path, the offending value, and the permitted IDs.
    Nothing is persisted on either route.
    """
    bad = suite_citing_a_foreign_segment(seeded)
    with build_client(api_db, bad, bad) as test_client:
        response = generate(test_client, seeded.project_id)

    assert response.status_code == 502
    detail = response.json()["detail"]
    assert detail["code"] == "llm_error"
    assert detail["details"]["schema"] == "CitedTestSuite"
    problems = detail["details"]["output_problems"]
    assert any("source_refs" in problem["path"] for problem in problems)
    # The value and the policy, not just "invalid": the one thing the reader of
    # a refusal needs is which ID was cited and which were allowed.
    assert any("SOURCE SEGMENTS catalogue" in problem["message"] for problem in problems)
    assert versions_of(api_db, seeded.project_id) == []


def test_an_unknown_screen_reference_is_422_with_its_own_code(
    api_db: Session, seeded: Seeded
) -> None:
    """Distinct from a traceability failure, so a client can tell them apart."""
    bad = suite_referencing_an_absent_screen(seeded)
    with build_client(api_db, bad, bad) as test_client:
        response = generate(test_client, seeded.project_id)

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["code"] == "test_suite_validation_error"
    assert detail["details"]["unknown_screen_ids"] == ["checkout"]


def test_an_unexecutable_suite_is_422_with_its_own_code(api_db: Session, seeded: Seeded) -> None:
    """M5.2: a quality failure reaches the client through the existing branch.

    `TestSuiteQualityError` subclasses `TestSuiteValidationError`, so the
    router needed no new `except` and the response contract is unchanged — only
    `code` and `details` differ, which is how a client tells this apart from an
    unknown screen reference. Nothing is persisted.
    """
    bad = valid_suite_payload(seeded)
    bad["qa"][0]["expected_result"] = "The system handles this correctly."
    with build_client(api_db, bad, bad) as test_client:
        response = generate(test_client, seeded.project_id)

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["code"] == "test_suite_quality_error"
    assert detail["details"]["problem_kinds"] == {"vague_expected_result": 1}
    assert detail["details"]["affected_test_ids"] == ["QA-LOGI-001"]
    assert detail["details"]["quality_problems"][0]["path"] == "qa[0].expected_result"
    assert versions_of(api_db, seeded.project_id) == []


def test_a_suite_missing_developer_cases_is_502(api_db: Session, seeded: Seeded) -> None:
    """A one-sided suite is now refused by the generation schema.

    That makes it an upstream output failure rather than a rejected request, so
    the router maps it to 502 through its existing `LLMError` branch. The
    change is deliberate: the provider did not honour the schema it was given.
    Either way nothing is persisted and no repair call is made.
    """
    bad = qa_only_suite(seeded)
    with build_client(api_db, bad, bad) as test_client:
        response = generate(test_client, seeded.project_id)

    assert response.status_code == 502
    assert response.json()["detail"]["code"] == "llm_error"
    assert versions_of(api_db, seeded.project_id) == []


def test_a_provider_failure_is_502(api_db: Session, seeded: Seeded) -> None:
    """An upstream failure, not a bad request."""
    with build_client(api_db, LLMError("upstream exploded", details={"provider": "fake"})) as c:
        response = generate(c, seeded.project_id)

    assert response.status_code == 502
    assert response.json()["detail"]["code"] == "llm_error"


def test_a_budget_refusal_is_422_not_502(api_db: Session, seeded: Seeded) -> None:
    """Nothing upstream failed: the run stopped itself before calling."""
    provider = FakeProvider(valid_suite_payload(seeded))
    app = create_app()
    app.dependency_overrides[get_db] = lambda: api_db
    app.dependency_overrides[get_testgen_service] = lambda: TestGenerationService(
        provider=provider,
        settings=Settings(
            _env_file=None,
            testgen_max_output_tokens_per_run=100,
            testgen_max_output_tokens=16_000,
            # The refusal under test only happens where ceilings refuse.
            llm_budget_enforced=True,
        ),
    )
    with TestClient(app) as test_client:
        response = generate(test_client, seeded.project_id)

    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "budget_exceeded"
    assert provider.call_count == 0


def test_a_project_without_segments_is_422(api_db: Session) -> None:
    from app.models import Project, Website
    from app.models.enums import ArtifactOrigin

    website = Website(name=f"Empty {uuid.uuid4().hex[:8]}", base_url="https://e.test")
    project = Project(website=website, name="Nothing ingested")
    api_db.add(project)
    api_db.flush()
    approve_flow(
        api_db,
        project.id,
        Flow.model_validate(
            {
                "name": "Imagined",
                "screens": [{"screen_id": "only", "name": "Only", "source_refs": []}],
                "source_refs": [],
            }
        ),
        origin=ArtifactOrigin.HUMAN_EDITED,
    )

    with build_client(api_db) as test_client:
        response = generate(test_client, project.id)

    assert response.status_code == 422
    assert "no source segments" in response.json()["detail"]["message"]


def test_a_failed_generation_persists_no_version(api_db: Session, seeded: Seeded) -> None:
    bad = suite_with_an_unsourced_case(seeded)
    with build_client(api_db, bad, bad) as test_client:
        generate(test_client, seeded.project_id)

    assert versions_of(api_db, seeded.project_id) == []


def test_an_error_payload_carries_no_source_text(api_db: Session, seeded: Seeded) -> None:
    bad = suite_with_an_unsourced_case(seeded)
    with build_client(api_db, bad, bad) as test_client:
        body = generate(test_client, seeded.project_id).text

    for secret in ("CorrectHorse1", "The dashboard is displayed", "Sign in button"):
        assert secret not in body


# --- GET /tests: the current suite -------------------------------------------------


def test_the_current_test_suite_is_returned(client: TestClient, seeded: Seeded) -> None:
    generate(client, seeded.project_id)
    response = client.get(f"{BASE}/{seeded.project_id}/tests")

    assert response.status_code == 200
    body = response.json()
    assert body["version_no"] == 1
    assert body["is_current"] is True
    assert body["test_suite"]["qa"][0]["test_id"] == valid_suite_payload(seeded)["qa"][0]["test_id"]


def test_the_current_suite_matches_the_detail_contract(client: TestClient, seeded: Seeded) -> None:
    from app.testgen.schemas import TestSuiteVersionDetail

    generate(client, seeded.project_id)
    body = client.get(f"{BASE}/{seeded.project_id}/tests").json()

    assert set(body) == set(TestSuiteVersionDetail.model_fields)
    assert TestSuiteVersionDetail.model_validate(body)
    assert body["origin"] == "ai_generated"
    assert body["created_by"] == "ai:fake-model-1"
    assert body["qa_count"] == EXPECTED_QA_COUNT
    assert body["developer_count"] == EXPECTED_DEVELOPER_COUNT
    assert body["cited_segment_count"] == len(
        {
            ref["segment_id"]
            for kind in ("qa", "developer")
            for case in valid_suite_payload(seeded)[kind]
            for ref in case["source_refs"]
        }
    )
    assert body["parent_version_id"] is None


def test_the_current_suite_carries_the_whole_artifact(client: TestClient, seeded: Seeded) -> None:
    from app.schemas.testing import TestSuite

    generate(client, seeded.project_id)
    body = client.get(f"{BASE}/{seeded.project_id}/tests").json()

    assert TestSuite.model_validate(body["test_suite"]) == TestSuite.model_validate(
        valid_suite_payload(seeded)
    )


def test_a_project_with_no_generated_suite_is_404(client: TestClient, seeded: Seeded) -> None:
    response = client.get(f"{BASE}/{seeded.project_id}/tests")

    assert response.status_code == 404
    assert "no current test suite" in response.json()["detail"]


def test_the_current_suite_for_an_unknown_project_is_404(client: TestClient) -> None:
    response = client.get(f"{BASE}/{uuid.uuid4()}/tests")
    assert response.status_code == 404
    assert "not found" in response.json()["detail"]


def test_the_newest_version_is_the_current_one(api_db: Session, seeded: Seeded) -> None:
    second = qa_only_suite(seeded) | {"developer": valid_suite_payload(seeded)["developer"][:1]}
    with build_client(api_db, valid_suite_payload(seeded), second) as test_client:
        generate(test_client, seeded.project_id)
        generate(test_client, seeded.project_id)
        body = test_client.get(f"{BASE}/{seeded.project_id}/tests").json()

    assert body["version_no"] == 2
    assert body["developer_count"] == 1


# --- GET /tests/versions: the history ----------------------------------------------


def test_versions_are_listed_oldest_first(api_db: Session, seeded: Seeded) -> None:
    second = qa_only_suite(seeded) | {"developer": valid_suite_payload(seeded)["developer"][:1]}
    with build_client(api_db, valid_suite_payload(seeded), second) as test_client:
        generate(test_client, seeded.project_id)
        generate(test_client, seeded.project_id)
        body = test_client.get(f"{BASE}/{seeded.project_id}/tests/versions").json()

    assert [row["version_no"] for row in body] == [1, 2]
    assert [row["is_current"] for row in body] == [False, True]
    assert body[1]["parent_version_id"] == body[0]["id"]


def test_the_version_list_omits_the_artifacts(client: TestClient, seeded: Seeded) -> None:
    from app.testgen.schemas import TestSuiteVersionSummary

    generate(client, seeded.project_id)
    body = client.get(f"{BASE}/{seeded.project_id}/tests/versions").json()

    assert len(body) == 1
    assert set(body[0]) == set(TestSuiteVersionSummary.model_fields)
    assert "test_suite" not in body[0]


def test_a_project_with_no_versions_lists_nothing(client: TestClient, seeded: Seeded) -> None:
    """An empty history is a complete answer, not a 404."""
    response = client.get(f"{BASE}/{seeded.project_id}/tests/versions")
    assert response.status_code == 200
    assert response.json() == []


def test_the_version_list_for_an_unknown_project_is_404(client: TestClient) -> None:
    response = client.get(f"{BASE}/{uuid.uuid4()}/tests/versions")
    assert response.status_code == 404


def test_the_history_shows_only_this_projects_versions(api_db: Session, seeded: Seeded) -> None:
    other = seed_approved(api_db)
    with build_client(
        api_db, valid_suite_payload(seeded), valid_suite_payload(other)
    ) as test_client:
        generate(test_client, seeded.project_id)
        generate(test_client, other.project_id)

        mine = test_client.get(f"{BASE}/{seeded.project_id}/tests/versions").json()
        theirs = test_client.get(f"{BASE}/{other.project_id}/tests/versions").json()

    assert len(mine) == len(theirs) == 1
    assert mine[0]["id"] != theirs[0]["id"]


# --- GET /tests/versions/{version_no}: one version ---------------------------------


def test_a_specific_version_is_returned(client: TestClient, seeded: Seeded) -> None:
    generate(client, seeded.project_id)
    response = client.get(f"{BASE}/{seeded.project_id}/tests/versions/1")

    assert response.status_code == 200
    body = response.json()
    assert body["version_no"] == 1
    assert body["test_suite"]["developer"][0]["test_id"] == "UT-001"


def test_a_superseded_version_is_still_readable(api_db: Session, seeded: Seeded) -> None:
    """The table is append-only: version 1 survives version 2."""
    second = qa_only_suite(seeded) | {"developer": valid_suite_payload(seeded)["developer"][:1]}
    with build_client(api_db, valid_suite_payload(seeded), second) as test_client:
        generate(test_client, seeded.project_id)
        generate(test_client, seeded.project_id)
        body = test_client.get(f"{BASE}/{seeded.project_id}/tests/versions/1").json()

    assert body["version_no"] == 1
    assert body["is_current"] is False
    assert body["developer_count"] == 2


def test_an_unknown_version_is_404(client: TestClient, seeded: Seeded) -> None:
    generate(client, seeded.project_id)
    response = client.get(f"{BASE}/{seeded.project_id}/tests/versions/99")

    assert response.status_code == 404
    assert "no test suite version 99" in response.json()["detail"]


def test_a_version_number_on_a_project_with_none_is_404(client: TestClient, seeded: Seeded) -> None:
    response = client.get(f"{BASE}/{seeded.project_id}/tests/versions/1")
    assert response.status_code == 404


def test_a_specific_version_for_an_unknown_project_is_404(client: TestClient) -> None:
    response = client.get(f"{BASE}/{uuid.uuid4()}/tests/versions/1")
    assert response.status_code == 404


def test_another_projects_version_is_not_reachable_by_number(
    api_db: Session, seeded: Seeded
) -> None:
    """Requirement 9: reads are project-scoped, so no cross-boundary access."""
    other = seed_approved(api_db)
    with build_client(api_db, valid_suite_payload(other)) as test_client:
        generate(test_client, other.project_id)
        response = test_client.get(f"{BASE}/{seeded.project_id}/tests/versions/1")

    assert response.status_code == 404


def test_a_non_integer_version_is_422(client: TestClient, seeded: Seeded) -> None:
    response = client.get(f"{BASE}/{seeded.project_id}/tests/versions/latest")
    assert response.status_code == 422


# --- the router's place in the application -----------------------------------------


def test_every_endpoint_is_mounted_under_the_v1_prefix() -> None:
    paths = set(create_app().openapi()["paths"])
    assert "/api/v1/projects/{project_id}/tests" in paths
    assert "/api/v1/projects/{project_id}/tests/versions" in paths
    assert "/api/v1/projects/{project_id}/tests/versions/{version_no}" in paths


def test_the_review_approval_and_export_endpoints_are_mounted() -> None:
    """M6 added them, and they sit on this resource family rather than a new one.

    This test asserted their *absence* while M5 was the newest milestone. The
    paths are unchanged from the ones it reserved, which is the point of having
    named them: M6 mounted exactly what M5 said it would.
    """
    paths = set(create_app().openapi()["paths"])
    for added in (
        "/api/v1/projects/{project_id}/tests/approvals",
        "/api/v1/projects/{project_id}/tests/approved",
        "/api/v1/projects/{project_id}/tests/export",
    ):
        assert added in paths
    # The one path M5 reserved that M6 deliberately did *not* take: export is
    # scoped to the test suite, not to the project as a whole.
    assert "/api/v1/projects/{project_id}/export" not in paths


def test_the_m5_router_still_owns_only_generation_and_reads() -> None:
    """M6's endpoints live in their own module, so M5's router is untouched.

    The same arrangement M4 used to leave M3's router byte-identical: a
    separate module means M5's tests — including the one asserting what the
    generation router does *not* do — keep describing the file they describe.
    """
    from pathlib import Path

    import app.api.v1.tests as m5_router
    import app.api.v1.tests_review as m6_router

    m5_source = Path(m5_router.__file__).read_text(encoding="utf-8")
    for absent in ("approvals", "approved_suite", "build_workbook", "submit_edit"):
        assert absent not in m5_source, f"{absent} belongs in app/api/v1/tests_review.py"

    m6_paths = Path(m6_router.__file__).read_text(encoding="utf-8")
    for owned in ("/tests/versions", "/tests/approvals", "/tests/approved", "/tests/export"):
        assert owned in m6_paths


def test_the_flow_endpoints_are_untouched() -> None:
    """M3 and M4 keep every path they had."""
    paths = set(create_app().openapi()["paths"])
    for kept in (
        "/api/v1/projects/{project_id}/process",
        "/api/v1/projects/{project_id}/flow",
        "/api/v1/projects/{project_id}/flow/versions",
        "/api/v1/projects/{project_id}/flow/versions/{version_no}",
        "/api/v1/projects/{project_id}/flow/approvals",
        "/api/v1/projects/{project_id}/flow/approved",
    ):
        assert kept in paths


def test_the_tests_router_is_tagged_and_documented() -> None:
    spec = create_app().openapi()
    assert any(tag["name"] == "tests" for tag in spec["tags"])
    operation = spec["paths"]["/api/v1/projects/{project_id}/tests"]["post"]
    assert operation["tags"] == ["tests"]


def test_the_read_endpoints_do_not_commit(
    api_db: Session, seeded: Seeded, monkeypatch: pytest.MonkeyPatch
) -> None:
    with build_client(api_db, valid_suite_payload(seeded)) as test_client:
        generate(test_client, seeded.project_id)

        committed: list[bool] = []
        monkeypatch.setattr(type(api_db), "commit", lambda self: committed.append(True))
        test_client.get(f"{BASE}/{seeded.project_id}/tests")
        test_client.get(f"{BASE}/{seeded.project_id}/tests/versions")
        test_client.get(f"{BASE}/{seeded.project_id}/tests/versions/1")

    assert committed == []
