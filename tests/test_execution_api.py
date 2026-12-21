"""The execution endpoints, and the bounded client beneath them.

Nothing here reaches the execution service: the transport is substituted, and
the one test that exercises `HttpTransport` drives it against a stub `httpx`.
No browser, no website, no provider.

What is pinned:

* the HTTP contract of both endpoints, including the three error paths a
  caller has to be able to tell apart - nothing approved (404), nothing
  eligible (422), and the service being absent or unreachable (503);
* the client's bounds: one POST per case, an explicit timeout, no retries;
* that the report's `executed` count and execution statuses reflect real runs
  of *this* suite version, and stay zero when nothing has run.
"""

import uuid
from collections.abc import Iterator
from typing import Any

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.api.v1.execution import ExecutionNotConfigured, _service
from app.config import Settings, get_settings
from app.db import get_db
from app.execution.client import ExecutionClient, ExecutionUnavailable, HttpTransport
from app.execution.contract import EXECUTE_FUNCTIONAL_PATH
from app.main import create_app
from app.schemas.enums import ExecutionStatus
from tests.execution_fixtures import ExecutionSeed, seed_executable_project
from tests.test_execution_service import FakeTransport, failing, passing

BASE = "/api/v1/projects"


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
def transport() -> FakeTransport:
    return FakeTransport()


@pytest.fixture
def client(api_db: Session, transport: FakeTransport) -> Iterator[TestClient]:
    """The app with a configured execution service and a fake transport."""
    app = create_app()
    app.dependency_overrides[get_db] = lambda: api_db
    app.dependency_overrides[get_settings] = lambda: Settings(
        _env_file=None, execution_base_url="http://execution.test"
    )
    import app.api.v1.execution as endpoints
    from app.execution.service import ExecutionService

    original = endpoints._service
    # `_service` also takes the project's resolved settings, which may lower the
    # timeout and the concurrency. The fake ignores both — it stands in for the
    # transport, not for the configuration — but it has to accept the argument
    # the endpoint now passes.
    endpoints._service = lambda settings, resolved=None: ExecutionService(
        ExecutionClient(transport=transport, max_concurrency=1)
    )
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        endpoints._service = original


@pytest.fixture
def seeded(api_db: Session) -> ExecutionSeed:
    return seed_executable_project(api_db)


# --- 1. the happy path --------------------------------------------------------


def test_a_run_returns_one_record_per_case(
    client: TestClient, seeded: ExecutionSeed, transport: FakeTransport
) -> None:
    response = client.post(f"{BASE}/{seeded.project_id}/tests/execute")

    assert response.status_code == 200
    body = response.json()
    assert body["project_id"] == str(seeded.project_id)
    assert body["suite_version_no"] == 1
    assert body["tier"] == "execution_ready"
    assert body["runner_contract_version"] == 2
    assert len(body["results"]) == len(transport.sent)
    assert body["not_eligible"], "the withheld cases are reported too"
    for record in body["results"]:
        assert record["status"] in {member.value for member in ExecutionStatus}
        assert record["source_refs"], "provenance travels with the result"


def test_the_run_is_then_readable_from_the_list_endpoint(
    client: TestClient, seeded: ExecutionSeed
) -> None:
    client.post(f"{BASE}/{seeded.project_id}/tests/execute")

    response = client.get(f"{BASE}/{seeded.project_id}/tests/executions")

    assert response.status_code == 200
    body = response.json()
    assert body["run_count"] == 1
    run = body["runs"][0]
    assert run["suite_version_no"] == 1
    assert run["tier"] == "execution_ready"
    assert "stage" not in run, "the marker is internal"
    assert run["results"]


def test_the_list_endpoint_filters_by_suite_version(
    client: TestClient, seeded: ExecutionSeed
) -> None:
    client.post(f"{BASE}/{seeded.project_id}/tests/execute")

    assert (
        client.get(f"{BASE}/{seeded.project_id}/tests/executions?suite_version_no=1").json()[
            "run_count"
        ]
        == 1
    )
    assert (
        client.get(f"{BASE}/{seeded.project_id}/tests/executions?suite_version_no=2").json()[
            "run_count"
        ]
        == 0
    )


def test_the_exploratory_tier_is_opt_in(
    client: TestClient, seeded: ExecutionSeed, transport: FakeTransport
) -> None:
    default = client.post(f"{BASE}/{seeded.project_id}/tests/execute").json()
    dispatched_by_default = len(transport.sent)

    with_exploratory = client.post(
        f"{BASE}/{seeded.project_id}/tests/execute?include_exploratory=true"
    ).json()

    assert default["tier"] == "execution_ready"
    assert with_exploratory["tier"] == "with_exploratory"
    assert len(transport.sent) > dispatched_by_default * 2 - 1
    assert len(with_exploratory["results"]) > len(default["results"])
    # And nothing exploratory is called passed.
    extra = {r["test_id"] for r in with_exploratory["results"]} - {
        r["test_id"] for r in default["results"]
    }
    for record in with_exploratory["results"]:
        if record["test_id"] in extra:
            assert record["status"] != ExecutionStatus.PASSED.value


# --- 2. the three failures a caller must tell apart ---------------------------


def test_nothing_approved_is_a_404(client: TestClient, api_db: Session) -> None:
    from app.models.enums import ProjectStatus
    from app.models.project import Project
    from app.models.website import Website

    website = Website(id=uuid.uuid4(), name="w", base_url="http://x.test")
    project = Project(
        id=uuid.uuid4(), website_id=website.id, name="bare", status=ProjectStatus.DRAFT
    )
    api_db.add_all([website, project])
    api_db.flush()

    response = client.post(f"{BASE}/{project.id}/tests/execute")

    assert response.status_code == 404


def test_nothing_eligible_is_a_422_naming_the_tier(client: TestClient, api_db: Session) -> None:
    seed = seed_executable_project(api_db, inspection_only=True)

    response = client.post(f"{BASE}/{seed.project_id}/tests/execute")

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["code"] == "no_eligible_tests"
    assert detail["details"]["tier"] == "execution_ready"


def test_an_unreachable_service_is_a_503(
    client: TestClient, seeded: ExecutionSeed, transport: FakeTransport
) -> None:
    """Not a result: the application was never reached."""
    transport.error = ExecutionUnavailable("down", details={"url": "http://execution.test"})

    response = client.post(f"{BASE}/{seeded.project_id}/tests/execute")

    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "execution_unavailable"
    assert client.get(f"{BASE}/{seeded.project_id}/tests/executions").json()["run_count"] == 0


def test_an_unconfigured_service_is_a_503_naming_the_setting(api_db: Session) -> None:
    """No default host: guessing one would run someone's suite somewhere."""
    with pytest.raises(ExecutionNotConfigured) as exc:
        _service(Settings(_env_file=None))

    assert exc.value.details["setting"] == "EXECUTION_BASE_URL"
    assert exc.value.http_status == 503


def test_an_unknown_project_is_a_404_on_the_list_endpoint(client: TestClient) -> None:
    response = client.get(f"{BASE}/{uuid.uuid4()}/tests/executions")

    assert response.status_code == 404


# --- 3. the client's bounds ---------------------------------------------------


class StubResponse:
    def __init__(self, status_code: int, payload: Any, *, text: str = ""):
        self.status_code = status_code
        self._payload = payload
        self.text = text

    def json(self) -> Any:
        if self._payload is None:
            raise ValueError("not json")
        return self._payload


def stub_httpx(monkeypatch: pytest.MonkeyPatch, **behaviour: Any) -> list[dict[str, Any]]:
    """Replaces `httpx.post` and records the calls it was given."""
    import types

    calls: list[dict[str, Any]] = []

    def post(url: str, *, json: Any, timeout: float) -> Any:
        calls.append({"url": url, "json": json, "timeout": timeout})
        if behaviour.get("raises") is not None:
            raise behaviour["raises"]
        return behaviour.get("response") or StubResponse(200, {"result": passing("QA-1")})

    module = types.ModuleType("httpx")
    module.post = post  # type: ignore[attr-defined]
    monkeypatch.setitem(__import__("sys").modules, "httpx", module)
    return calls


def test_the_transport_posts_once_to_the_functional_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = stub_httpx(monkeypatch)
    transport = HttpTransport(base_url="http://execution.test", timeout_seconds=12.5)

    body = transport.post_case({"id": "QA-1"})

    assert len(calls) == 1
    assert calls[0]["url"] == f"http://execution.test{EXECUTE_FUNCTIONAL_PATH}"
    assert calls[0]["timeout"] == 12.5
    assert calls[0]["json"] == {"id": "QA-1"}
    assert body["result"]["test_id"] == "QA-1"


def test_a_trailing_slash_in_the_base_url_does_not_double_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = stub_httpx(monkeypatch)

    HttpTransport(base_url="http://execution.test/", timeout_seconds=1.0).post_case({"id": "x"})

    assert calls[0]["url"] == f"http://execution.test{EXECUTE_FUNCTIONAL_PATH}"


@pytest.mark.parametrize("status_code", [400, 404, 422, 500, 502, 503])
def test_an_error_status_is_unavailable_rather_than_a_result(
    monkeypatch: pytest.MonkeyPatch, status_code: int
) -> None:
    stub_httpx(monkeypatch, response=StubResponse(status_code, {"detail": "no"}))
    transport = HttpTransport(base_url="http://execution.test", timeout_seconds=1.0)

    with pytest.raises(ExecutionUnavailable) as exc:
        transport.post_case({"id": "QA-1"})

    assert exc.value.details["status_code"] == status_code


@pytest.mark.parametrize("status_code", [404, 405])
def test_an_absent_endpoint_names_the_wrong_address_rather_than_an_outage(
    monkeypatch: pytest.MonkeyPatch, status_code: int
) -> None:
    """Something answered, and it is not a Phase 2 runner.

    The live instance of this was `EXECUTION_BASE_URL` pointing at the Phase 1
    API's own origin: every other path answers, `/execute/functional` does not,
    and the dispatch came back as "the execution service rejected the request".
    That reads as an outage or a bad payload and sent a reader to the wrong
    place, so this status pair is reported as what it is - an address that is
    not an execution service - with both remedies named.
    """
    stub_httpx(monkeypatch, response=StubResponse(status_code, {"detail": "Not Found"}))
    transport = HttpTransport(base_url="http://execution.test", timeout_seconds=1.0)

    with pytest.raises(ExecutionUnavailable) as exc:
        transport.post_case({"id": "QA-1"})

    message = str(exc.value)
    assert EXECUTE_FUNCTIONAL_PATH in message
    assert "not a Phase 2 execution service" in message
    assert exc.value.details["setting"] == "EXECUTION_BASE_URL"
    assert exc.value.details["remedy"] == "EXECUTION_MODE=local"
    assert exc.value.details["status_code"] == status_code
    # Still 503, and still not a test result: nothing was learned about the
    # application, so no case may be recorded as passed or failed.
    assert exc.value.http_status == 503


def test_an_ordinary_rejection_is_still_reported_as_a_rejection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The new classification is narrow: 400 and 422 are unchanged.

    A runner that is present and refuses this payload is a different problem
    from an address that is not a runner, and collapsing the two back together
    would undo the distinction above.
    """
    stub_httpx(monkeypatch, response=StubResponse(422, {"detail": "bad payload"}))

    with pytest.raises(ExecutionUnavailable) as exc:
        HttpTransport(base_url="http://execution.test", timeout_seconds=1.0).post_case(
            {"id": "QA-1"}
        )

    assert "rejected the request" in str(exc.value)
    assert "setting" not in exc.value.details


def test_a_timeout_is_unavailable_and_is_not_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Re-sending a case may repeat an action that changed application state."""

    class Timeout(Exception):
        pass

    calls = stub_httpx(monkeypatch, raises=Timeout("timed out"))
    transport = HttpTransport(base_url="http://execution.test", timeout_seconds=1.0)

    with pytest.raises(ExecutionUnavailable) as exc:
        transport.post_case({"id": "QA-1"})

    assert len(calls) == 1, "one attempt, no retry"
    assert exc.value.details["reason"] == "Timeout"


def test_a_body_that_is_not_json_is_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    stub_httpx(monkeypatch, response=StubResponse(200, None, text="<html>"))

    with pytest.raises(ExecutionUnavailable):
        HttpTransport(base_url="http://execution.test", timeout_seconds=1.0).post_case({})


def test_the_client_sends_one_request_per_case_and_keeps_the_order() -> None:
    transport = FakeTransport({"QA-2": failing("QA-2", "assertion_failed", "assertion_failed")})
    client = ExecutionClient(transport=transport, max_concurrency=1)

    results = client.run_batch([{"id": "QA-1"}, {"id": "QA-2"}, {"id": "QA-3"}]).results

    assert [payload["id"] for payload in transport.sent] == ["QA-1", "QA-2", "QA-3"]
    assert [result.test_id for result in results] == ["QA-1", "QA-2", "QA-3"]
    assert results[1].status == "failed"


def test_concurrency_preserves_input_order() -> None:
    transport = FakeTransport()
    client = ExecutionClient(transport=transport, max_concurrency=4)

    results = client.run_batch([{"id": f"QA-{index}"} for index in range(6)]).results

    assert [result.test_id for result in results] == [f"QA-{index}" for index in range(6)]


def test_no_cases_is_no_requests() -> None:
    transport = FakeTransport()

    assert ExecutionClient(transport=transport).run_batch([]).results == []
    assert transport.sent == []


# --- 4. the report reflects real runs ----------------------------------------


def test_the_report_counts_executed_cases_after_a_run(
    client: TestClient, seeded: ExecutionSeed
) -> None:
    before = client.get(f"{BASE}/{seeded.project_id}/tests/report").json()
    assert before["final_summary"]["populations"]["executed"] == 0
    assert before["final_summary"]["execution_status"] == {"NOT_RUN": 14}

    run = client.post(f"{BASE}/{seeded.project_id}/tests/execute").json()
    after = client.get(f"{BASE}/{seeded.project_id}/tests/report").json()

    dispatched = len(run["results"])
    assert after["final_summary"]["populations"]["executed"] == dispatched
    statuses = after["final_summary"]["execution_status"]
    assert statuses.get("PASSED") == dispatched
    # The cases the run declined to dispatch are `BLOCKED`, which is what
    # "could not be attempted" means - and they are not counted as executed.
    assert statuses.get("BLOCKED") == 14 - dispatched
    assert "NOT_RUN" not in statuses, "every case is accounted for by the run"


def test_a_failed_run_is_reflected_without_changing_readiness(
    client: TestClient, seeded: ExecutionSeed, transport: FakeTransport
) -> None:
    """Running a case does not change what Phase 2 concluded about it."""
    before = client.get(f"{BASE}/{seeded.project_id}/tests/report").json()
    run = client.post(f"{BASE}/{seeded.project_id}/tests/execute").json()
    first = run["results"][0]["test_id"]
    transport.answers = {first: failing(first, "assertion_failed", "assertion_failed", "URL wrong")}
    client.post(f"{BASE}/{seeded.project_id}/tests/execute")

    after = client.get(f"{BASE}/{seeded.project_id}/tests/report").json()

    assert after["final_summary"]["execution_status"].get("FAILED") == 1
    for key in ("conversion", "by_readiness", "populations"):
        if key == "populations":
            before_counts = dict(before["final_summary"][key])
            after_counts = dict(after["final_summary"][key])
            before_counts.pop("executed")
            after_counts.pop("executed")
            assert before_counts == after_counts
        else:
            assert before["final_summary"][key] == after["final_summary"][key]
    assert before["execution_readiness"] == after["execution_readiness"]


def test_the_stored_suite_still_says_not_run_after_a_run(
    client: TestClient, api_db: Session, seeded: ExecutionSeed
) -> None:
    """The report overlays; the artifact is untouched."""
    client.post(f"{BASE}/{seeded.project_id}/tests/execute")

    approved = client.get(f"{BASE}/{seeded.project_id}/tests/approved").json()
    statuses = {case["status"] for case in approved["test_suite"]["qa"]}
    assert statuses == {"NOT_RUN"}
