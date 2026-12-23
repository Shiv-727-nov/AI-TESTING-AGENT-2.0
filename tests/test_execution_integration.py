"""The integration's contracts, checked without a browser.

`tests/test_execution_end_to_end.py` drives the real runner against a real
page, which needs Chromium and takes two minutes. Everything that does *not*
need a browser is here instead, so the guarantees stay checked on a machine
with no browser installed:

* the vendored runner has not forked from its Phase 2 source;
* the configuration contract refuses what it cannot honour;
* a saved configuration is what a run actually uses, and the run records it;
* the base-URL rewrite changes the origin and nothing else;
* readiness reports the same eligibility the service applies, and reports
  developer cases as unsupported rather than omitting them;
* a second submission is refused rather than dispatching everything twice;
* a timeout and a runner crash are environment errors, never passes;
* project isolation holds on every new surface.

Offline throughout: no provider, no browser, no network.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.db import get_db
from app.execution.client import ExecutionClient
from app.execution.configuration import (
    ExecutionSettings,
    apply_base_url,
    load_settings,
    resolve_settings,
    runner_capabilities,
    save_settings,
)
from app.execution.contract import RUNNER_ACTIONS, RUNNER_EXPECTED_TYPES
from app.execution.developer_report import UNSUPPORTED_STATUS, read_developer_report
from app.execution.local import LocalTransport
from app.execution.readiness import read_readiness
from app.execution.service import ExecutionInProgress, ExecutionService
from app.main import create_app
from app.schemas.enums import ExecutionStatus
from tests.execution_local_fixtures import FIXTURE_ORIGIN, seed_local_fixture_project
from tests.test_execution_service import FakeTransport, failing, passing

BASE = "/api/v1/projects"
PROJECT_ROOT = Path(__file__).resolve().parent.parent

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
def transport() -> FakeTransport:
    return FakeTransport()


@pytest.fixture
def client(api_db: Session, transport: FakeTransport) -> Iterator[TestClient]:
    """The app with a fake transport, so no browser is involved."""
    app = create_app()
    app.dependency_overrides[get_db] = lambda: api_db
    app.dependency_overrides[get_settings] = lambda: Settings(**OFFLINE_SETTINGS)

    import app.api.v1.execution as endpoints

    original = endpoints._service
    endpoints._service = lambda settings, resolved=None: ExecutionService(
        ExecutionClient(transport=transport, max_concurrency=1)
    )
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        endpoints._service = original
        app.dependency_overrides.clear()


@pytest.fixture
def seed(api_db: Session) -> Any:
    return seed_local_fixture_project(api_db)


def _settings() -> Settings:
    return Settings(**OFFLINE_SETTINGS)


# --- 1. the vendored runner has not forked -----------------------------------

VENDORED = PROJECT_ROOT / "app" / "execution" / "runner" / "playwright_runner.py"

#: Phase 2 checkouts this repository might sit beside. The first that exists
#: wins; when none does, the identity check skips rather than passing vacuously.
PHASE2_CANDIDATES = (
    PROJECT_ROOT.parent / "ai-testing-agent-devc-execution",
    PROJECT_ROOT.parent / "ai testing execution",
)


def _phase2_runner() -> Path | None:
    for root in PHASE2_CANDIDATES:
        candidate = root / "backend-execution" / "utils" / "playwright_runner.py"
        if candidate.is_file():
            return candidate
    return None


def test_the_vendored_runner_is_byte_identical_to_the_phase_two_source() -> None:
    """The copy in `app/execution/runner/` must never become a fork.

    It exists so the engine can be driven in-process; it is not a place to fix
    the runner. A change on either side fails here by name, and the fix is to
    change the Phase 2 source and re-copy - never to edit the copy.
    """
    source = _phase2_runner()
    if source is None:
        pytest.skip("no Phase 2 checkout is beside this repository")

    assert VENDORED.read_bytes() == source.read_bytes(), (
        f"{VENDORED} has drifted from {source}. Change the Phase 2 source and "
        "re-copy it; do not edit the vendored file."
    )


def test_the_vendored_runner_reports_the_contract_this_backend_reads() -> None:
    """A sanity check that needs no checkout beside us."""
    text = VENDORED.read_text(encoding="utf-8")

    assert "RUNNER_CONTRACT_VERSION = 2" in text
    # The one adaptation both copies carry. Without it the in-process runner
    # writes evidence into this repository's own source tree.
    assert 'EVIDENCE_DIR_ENV = "EXECUTION_EVIDENCE_DIR"' in text
    assert "def evidence_root(" in text


def test_the_reported_capabilities_are_the_contract_s_own() -> None:
    """The setup screen cannot claim an operation the runner would reject."""
    capabilities = runner_capabilities()

    assert set(capabilities.actions) == RUNNER_ACTIONS
    assert set(capabilities.assertions) == RUNNER_EXPECTED_TYPES
    # Phase 2 emits a subset; the difference is synonyms, not a gap.
    assert set(capabilities.emitted_actions) <= RUNNER_ACTIONS
    assert set(capabilities.emitted_assertions) <= RUNNER_EXPECTED_TYPES
    # The browser is the *selected engine's*, not the vendored copy's in every
    # mode: `local` runs Chromium, the service runs three. Asserted per mode in
    # `tests/test_execution_parity.py`; here it only has to be non-empty, since
    # this test is about the vocabularies.
    assert runner_capabilities("local").browser == "Chromium"
    assert capabilities.browser
    assert capabilities.headless is True
    # Every setting an operator might expect is explained rather than offered.
    named = {entry["setting"] for entry in capabilities.not_configurable}
    assert {"browser", "viewport", "video recording"} <= named
    assert all(entry["reason"] for entry in capabilities.not_configurable)


# --- 2. the configuration contract -------------------------------------------


@pytest.mark.parametrize(
    "value",
    [
        "staging.example.com",  # no scheme
        "ftp://staging.example.com",  # not http(s)
        "https://",  # no host
        "https://staging.example.com/app",  # a path would be dropped
        "https://staging.example.com/?a=b",  # so would a query
    ],
)
def test_a_base_url_that_is_not_an_origin_is_refused(value: str) -> None:
    """Refused at the edge, not discovered one browser launch per case later."""
    with pytest.raises(ValidationError):
        ExecutionSettings(base_url_override=value)


def test_a_valid_origin_is_normalised_and_an_empty_box_means_unset() -> None:
    assert (
        ExecutionSettings(base_url_override="HTTPS://Staging.Example.com").base_url_override
        == "https://Staging.Example.com"
    )
    assert ExecutionSettings(base_url_override="https://x.test/").base_url_override == (
        "https://x.test"
    )
    assert ExecutionSettings(base_url_override="   ").base_url_override is None


@pytest.mark.parametrize(
    "payload",
    [
        {"timeout_seconds": 0},
        {"timeout_seconds": 10_000},
        {"max_concurrency": 0},
        {"max_concurrency": 99},
        # A setting the runner does not honour must be refused, not dropped.
        {"browser": "firefox"},
        {"record_video": True},
        {"virtual_users": 50},
    ],
)
def test_settings_outside_the_contract_are_refused(payload: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        ExecutionSettings(**payload)


def test_configuration_round_trips_and_is_scoped_to_its_project(api_db: Session, seed: Any) -> None:
    other = seed_local_fixture_project(api_db, name="other")

    save_settings(
        api_db,
        project_id=seed.project_id,
        settings=ExecutionSettings(
            base_url_override="https://staging.test",
            include_exploratory=True,
            timeout_seconds=42.0,
            max_concurrency=3,
            environment_label="staging",
            updated_by="qa-lead",
        ),
    )

    saved = load_settings(api_db, project_id=seed.project_id)
    assert saved is not None
    assert saved.base_url_override == "https://staging.test"
    assert saved.include_exploratory is True
    assert saved.timeout_seconds == 42.0
    assert saved.max_concurrency == 3

    # Another project is untouched, and reports "never configured".
    assert load_settings(api_db, project_id=other.project_id) is None
    resolved = resolve_settings(api_db, project_id=other.project_id, settings=_settings())
    assert resolved.configured is False
    assert resolved.base_url_override is None
    assert resolved.timeout_seconds == _settings().execution_timeout_seconds


def test_saving_twice_edits_the_row_rather_than_adding_one(api_db: Session, seed: Any) -> None:
    """A project has one configuration, so saving again is an edit."""
    for label in ("first", "second"):
        save_settings(
            api_db,
            project_id=seed.project_id,
            settings=ExecutionSettings(environment_label=label),
        )

    rows = api_db.execute(
        sa.text("SELECT count(*) FROM execution_configs WHERE project_id = :pid"),
        {"pid": str(seed.project_id)},
    ).scalar()
    assert rows == 1
    saved = load_settings(api_db, project_id=seed.project_id)
    assert saved is not None and saved.environment_label == "second"


def test_the_config_endpoints_round_trip_through_the_api(client: TestClient, seed: Any) -> None:
    before = client.get(f"{BASE}/{seed.project_id}/execution/config")
    assert before.status_code == 200
    body = before.json()
    # Never configured is `null`, not the defaults wearing a disguise.
    assert body["settings"] is None
    assert body["resolved"]["configured"] is False
    assert body["capabilities"]["contract_version"] == 2
    assert body["dispatch_configured"] is True

    saved = client.put(
        f"{BASE}/{seed.project_id}/execution/config",
        json={"base_url_override": "https://staging.test", "max_concurrency": 2},
    )
    assert saved.status_code == 200

    after = client.get(f"{BASE}/{seed.project_id}/execution/config").json()
    assert after["settings"]["base_url_override"] == "https://staging.test"
    assert after["resolved"]["configured"] is True
    assert after["resolved"]["max_concurrency"] == 2


def test_an_invalid_config_is_a_422_and_stores_nothing(
    client: TestClient, seed: Any, api_db: Session
) -> None:
    response = client.put(
        f"{BASE}/{seed.project_id}/execution/config",
        json={"base_url_override": "not a url"},
    )

    assert response.status_code == 422
    assert load_settings(api_db, project_id=seed.project_id) is None


def test_the_config_of_an_unknown_project_is_a_404(client: TestClient) -> None:
    assert client.get(f"{BASE}/{uuid.uuid4()}/execution/config").status_code == 404
    assert (
        client.put(
            f"{BASE}/{uuid.uuid4()}/execution/config", json={"include_exploratory": True}
        ).status_code
        == 404
    )


# --- 3. the base-URL rewrite -------------------------------------------------


def test_the_rewrite_changes_the_origin_and_nothing_else() -> None:
    """The path is what the case is about; the origin is which deployment."""
    case = {
        "id": "QA-1",
        "name": "n",
        "url": "https://recorded.test/cart.html?id=4#top",
        "steps": [
            {"action": "goto", "value": "https://recorded.test/index.html"},
            {"action": "click", "selector": 'role=link[name="Cart"]'},
            # Not a navigation, so its value is data and must not be touched.
            {"action": "fill", "selector": "#q", "value": "https://recorded.test/x"},
        ],
        "expected": [{"type": "url_contains", "value": "cart"}],
    }

    rewritten = apply_base_url(case, "http://127.0.0.1:9999")

    assert rewritten["url"] == "http://127.0.0.1:9999/cart.html?id=4#top"
    assert rewritten["steps"][0]["value"] == "http://127.0.0.1:9999/index.html"
    assert rewritten["steps"][1] == case["steps"][1]
    assert rewritten["steps"][2]["value"] == "https://recorded.test/x"
    assert rewritten["expected"] == case["expected"]
    # The conversion's own output is never mutated: the export endpoint serves it.
    assert case["url"] == "https://recorded.test/cart.html?id=4#top"


def test_no_override_leaves_the_case_exactly_as_converted() -> None:
    case = {"id": "QA-1", "url": "https://recorded.test/", "steps": [], "expected": []}

    assert apply_base_url(case, None) is case
    assert apply_base_url(case, "") is case


def test_a_relative_url_is_left_alone_rather_than_guessed_at() -> None:
    case = {"id": "QA-1", "url": "/cart.html", "steps": []}

    assert apply_base_url(case, "http://x.test")["url"] == "/cart.html"


def test_the_saved_base_url_is_what_the_run_dispatches(
    client: TestClient, seed: Any, transport: FakeTransport
) -> None:
    """End of the configuration story, with a fake transport reading the payload."""
    client.put(
        f"{BASE}/{seed.project_id}/execution/config",
        json={"base_url_override": "http://127.0.0.1:4321", "environment_label": "ci"},
    )
    transport.answers = {case: passing(case) for case in ("QA-001", "QA-002", "QA-003", "QA-005")}

    run = client.post(f"{BASE}/{seed.project_id}/tests/execute").json()

    assert transport.sent, "nothing was dispatched"
    for payload in transport.sent:
        assert payload["url"].startswith("http://127.0.0.1:4321")
        assert FIXTURE_ORIGIN not in payload["url"]
    # And the run says which origin produced the verdicts.
    assert run["base_url_override"] == "http://127.0.0.1:4321"
    assert run["environment_label"] == "ci"


def test_the_saved_tier_is_used_and_the_query_parameter_still_overrides_it(
    client: TestClient, seed: Any, transport: FakeTransport
) -> None:
    client.put(
        f"{BASE}/{seed.project_id}/execution/config",
        json={"include_exploratory": True},
    )

    saved_tier = client.post(f"{BASE}/{seed.project_id}/tests/execute").json()
    assert saved_tier["tier"] == "with_exploratory"

    overridden = client.post(
        f"{BASE}/{seed.project_id}/tests/execute?include_exploratory=false"
    ).json()
    assert overridden["tier"] == "execution_ready"


# --- 4. readiness -------------------------------------------------------------


def test_readiness_reports_the_same_eligibility_the_service_applies(
    api_db: Session, seed: Any
) -> None:
    readiness = read_readiness(api_db, project_id=seed.project_id, settings=_settings())

    assert readiness.suite_version_no == seed.suite_version_no
    assert readiness.flow_version_no == seed.flow_version_no
    # QA-006 joined this set when the conversion learned to read an assertion
    # that quotes nothing: it declares `element state`, and the capture recorded
    # a link named "Cart", so the claim became `element_visible` against that
    # link. QA-007 joined it when the same reading learned to fall back to the
    # approved flow's own declaration: its "Clearance" link was never recorded,
    # so the locator is marked `inferred` rather than observed - and it is a
    # declaration, not an invention. Nothing is eligible on a name the evidence
    # never carried in any form, which QA-004 below is the control for.
    assert {case["test_id"] for case in readiness.eligible} == {
        "QA-001",
        "QA-002",
        "QA-003",
        "QA-005",
        "QA-006",
        "QA-007",
    }

    body = readiness.to_dict()
    # Seven QA cases: six eligible in this tier, and one withheld - QA-004,
    # which names neither an element nor a text and which the conversion
    # therefore declines.
    assert body["counts"]["qa_total"] == 7
    assert body["counts"]["eligible"] == 6
    assert body["counts"]["withheld"] == 1
    assert body["counts"]["developer_unsupported"] == 2
    assert body["ready"] is True

    eligible = {case["test_id"] for case in body["cases"] if case["eligible"]}
    assert eligible == {"QA-001", "QA-002", "QA-003", "QA-005", "QA-006", "QA-007"}
    withheld = {case["test_id"] for case in body["cases"] if not case["eligible"]}
    assert withheld == {"QA-004"}

    # And the one grounded on a declaration asserts something real: an
    # `element_visible` on the link the flow declares, not a bare navigation
    # that any page which loads would satisfy. The payload here is the
    # *runner's* shape and carries no modality by design - that the locator is
    # `inferred` rather than observed is pinned in
    # `tests/test_testgen_addressable_controls.py`, against the conversion
    # artifact that actually carries it.
    declared = next(case for case in body["cases"] if case["test_id"] == "QA-007")
    assert declared["runner_case"]["expected"], declared
    assert [entry["type"] for entry in declared["runner_case"]["expected"]] == ["element_visible"]
    assert all(entry["selector"] for entry in declared["runner_case"]["expected"]), declared

    # And the promoted case is only eligible because it asserts something real:
    # an `element_visible` on a locator read off the recording, not a bare
    # navigation that would pass on any page that loads.
    promoted = next(case for case in body["cases"] if case["test_id"] == "QA-006")
    assert promoted["runner_case"]["expected"], promoted
    assert promoted["execution_readiness"]["status"] == "READY"

    withheld = next(case for case in body["cases"] if not case["eligible"])
    assert withheld["test_id"] == "QA-004"
    assert withheld["supported"] is False
    assert withheld["reason"], "a withheld case must say why"
    assert withheld["runner_case"] is None


def test_readiness_reports_developer_cases_as_unsupported_not_absent(
    api_db: Session, seed: Any
) -> None:
    """The honest answer for a case a browser runner cannot execute."""
    body = read_readiness(api_db, project_id=seed.project_id, settings=_settings()).to_dict()

    assert {case["test_id"] for case in body["developer_cases"]} == {"UT-001", "UT-002"}
    for case in body["developer_cases"]:
        assert case["supported"] is False
        assert case["eligible"] is False
        assert case["readiness"] == "unsupported"
        assert "browser" in case["reason"]
        # Written is not run, in the artifact as well as here.
        assert case["canonical_status"] == ExecutionStatus.NOT_RUN.value
        assert case["source_refs"]

    codes = {finding["code"] for finding in body["findings"]}
    assert "developer_cases_unsupported" in codes
    assert "cases_withheld" in codes


def test_readiness_flags_an_unconfigured_dispatch_as_blocking(api_db: Session, seed: Any) -> None:
    """With no runner configured at all, nothing is ready."""
    body = read_readiness(
        api_db,
        project_id=seed.project_id,
        settings=Settings(_env_file=None),  # no EXECUTION_BASE_URL
    ).to_dict()

    blocking = [finding for finding in body["findings"] if finding["blocking"]]
    assert [finding["code"] for finding in blocking] == ["execution_not_configured"]
    assert body["ready"] is False


def test_readiness_announces_an_override_rather_than_applying_it_quietly(
    api_db: Session, seed: Any
) -> None:
    save_settings(
        api_db,
        project_id=seed.project_id,
        settings=ExecutionSettings(base_url_override="http://127.0.0.1:1"),
    )

    body = read_readiness(api_db, project_id=seed.project_id, settings=_settings()).to_dict()

    finding = next(f for f in body["findings"] if f["code"] == "base_url_overridden")
    assert finding["blocking"] is False
    assert "127.0.0.1:1" in finding["message"]


def test_readiness_needs_an_approved_suite(client: TestClient, api_db: Session) -> None:
    """Same 404 the export and execute endpoints give, for the same reason."""
    from app.models.project import Project
    from app.models.website import Website

    website = Website(id=uuid.uuid4(), name=f"w{uuid.uuid4().hex[:6]}", base_url="http://x.test")
    project = Project(id=uuid.uuid4(), website_id=website.id, name="unapproved")
    api_db.add_all([website, project])
    api_db.flush()

    assert client.get(f"{BASE}/{project.id}/execution/readiness").status_code == 404


# --- 5. one run at a time ----------------------------------------------------


def test_a_second_run_is_refused_while_one_is_in_flight(
    db_engine: sa.Engine, api_db: Session, seed: Any
) -> None:
    """The advisory lock, held on a real second connection.

    Two connections, which is what a double-clicked button or a second
    uvicorn worker actually produces. The first claim wins and the second is
    refused rather than dispatching every case again. Since R-16 the lock is a
    session-level lock on a connection of its own, not part of a transaction.
    """
    with ExecutionService.project_lock(db_engine, seed.project_id):
        with (
            pytest.raises(ExecutionInProgress),
            ExecutionService.project_lock(db_engine, seed.project_id),
        ):
            pass

        # And the readiness view reports it as a blocking finding.
        active = ExecutionService.active_run(api_db, project_id=seed.project_id)
        assert active is not None
        assert str(seed.project_id) in active["project_id"]


def test_two_projects_do_not_block_each_other(
    db_engine: sa.Engine, api_db: Session, seed: Any
) -> None:
    """The lock is per project, so one run does not serialise the whole system."""
    other = seed_local_fixture_project(api_db, name="other")
    # No exception: a different project's lock is a different lock.
    with (
        ExecutionService.project_lock(db_engine, seed.project_id),
        ExecutionService.project_lock(db_engine, other.project_id),
    ):
        pass


def test_a_crash_cannot_leave_a_run_claimed_forever(db_engine: sa.Engine, seed: Any) -> None:
    """The lock is released by its connection going away.

    This is why the guard is a lock and not a `running` status column: a column
    would still say `running` after the process died, and nothing would ever
    clear it.
    """
    holder = ExecutionService.project_lock(db_engine, seed.project_id)
    holder.__enter__()
    assert holder.connection is not None
    holder.connection.invalidate()  # the process died; no unlock was sent

    with Session(db_engine) as fresh:
        # Nothing holds it any more - the dead connection's lock went with it.
        assert ExecutionService.active_run(fresh, project_id=seed.project_id) is None
        with ExecutionService.project_lock(db_engine, seed.project_id):
            # Now it *is* held, and `active_run` says so, whoever owns it.
            assert ExecutionService.active_run(fresh, project_id=seed.project_id) is not None


def test_asking_whether_a_run_is_active_does_not_block_one(
    db_engine: sa.Engine, api_db: Session, seed: Any
) -> None:
    """The readiness probe must not be able to refuse the run it reports on.

    `active_run` reads `pg_locks`. Taking the lock to ask would have been the
    obvious implementation and would have been a real bug: a readiness request
    and a `POST /tests/execute` arriving together would have had the page that
    was only *asking* hold the lock, and the run would have been refused 409.
    """
    for _ in range(3):
        assert ExecutionService.active_run(api_db, project_id=seed.project_id) is None

    # The lock can still be taken, having been asked about three times.
    with ExecutionService.project_lock(db_engine, seed.project_id):
        pass


# --- 6. the local transport's failure modes ----------------------------------


class _FakeRunner:
    """Stands in for the vendored module, so no browser is needed here."""

    EVIDENCE_DIR_ENV = "EXECUTION_EVIDENCE_DIR"
    RUNNER_CONTRACT_VERSION = 2

    def __init__(self, behaviour: str) -> None:
        self.behaviour = behaviour

    def execute_playwright_test(self, test_case: dict[str, Any]) -> dict[str, Any]:
        if self.behaviour == "hang":
            import time

            time.sleep(5)
            return {"test_id": test_case.get("id"), "status": "passed"}
        raise RuntimeError("the browser exploded")


def _use(monkeypatch: pytest.MonkeyPatch, runner: _FakeRunner) -> None:
    monkeypatch.setattr("app.execution.local.load_runner", lambda: runner)


def test_a_case_that_outlives_the_timeout_is_an_environment_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Never a pass, and never silence."""
    _use(monkeypatch, _FakeRunner("hang"))
    transport = LocalTransport(evidence_dir=str(tmp_path), timeout_seconds=0.2)

    result = transport.post_case({"id": "QA-1", "name": "n"})["result"]

    assert result["status"] == "failed"
    assert result["failure"]["kind"] == "environment_error"
    assert result["failure"]["code"] == "wait_timeout"
    assert "0.2s" in result["error"]

    from app.execution.contract import CaseResult
    from app.execution.mapping import map_result

    verdict = map_result(CaseResult.read(result))
    assert verdict.status is ExecutionStatus.ENVIRONMENT_ERROR


def test_a_runner_exception_becomes_a_result_rather_than_killing_the_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _use(monkeypatch, _FakeRunner("raise"))
    transport = LocalTransport(evidence_dir=str(tmp_path), timeout_seconds=5)

    result = transport.post_case({"id": "QA-1", "name": "n"})["result"]

    assert result["status"] == "failed"
    assert result["failure"]["kind"] == "environment_error"
    assert "RuntimeError" in result["error"]

    from app.execution.contract import CaseResult
    from app.execution.mapping import map_result

    assert map_result(CaseResult.read(result)).status is ExecutionStatus.ENVIRONMENT_ERROR


def test_the_local_transport_does_not_leak_the_evidence_variable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The process-wide variable is restored, so one run cannot redirect another."""
    import os

    monkeypatch.delenv("EXECUTION_EVIDENCE_DIR", raising=False)
    _use(monkeypatch, _FakeRunner("raise"))

    LocalTransport(evidence_dir=str(tmp_path), timeout_seconds=5).post_case({"id": "X"})

    assert "EXECUTION_EVIDENCE_DIR" not in os.environ


# --- 7. the developer report, without a browser ------------------------------


def test_the_developer_report_never_infers_a_verdict_from_the_qa_suite(
    api_db: Session, seed: Any, transport: FakeTransport
) -> None:
    """Even with every QA case passing, no developer case is a pass."""
    # FakeTransport answers an unscripted case with a pass, which is what
    # every QA case gets here.
    ExecutionService(ExecutionClient(transport=transport, max_concurrency=1)).execute_approved(
        api_db, project_id=seed.project_id
    )

    report = read_developer_report(api_db, project_id=seed.project_id, settings=_settings())

    # Four passes plus QA-006 and QA-007, which both convert now - see the
    # eligibility assertion in
    # `test_readiness_reports_the_same_eligibility_the_service_applies`.
    assert report["counts"]["qa_passed"] == 6
    assert report["counts"]["developer_total"] == 2
    assert report["counts"]["developer_executed"] == 0
    assert all(case["status"] == UNSUPPORTED_STATUS for case in report["developer_cases"])
    assert report["qa_defects"] == []


def test_the_developer_report_separates_defects_from_automation_problems(
    api_db: Session, seed: Any, transport: FakeTransport
) -> None:
    """A locator problem is not handed to a developer as a defect."""
    transport.answers = {
        "QA-001": failing("QA-001", kind="assertion_failed", code="assertion_failed"),
        "QA-002": failing("QA-002", kind="automation_error", code="locator_not_found"),
        "QA-003": failing("QA-003", kind="environment_error", code="navigation_failed"),
        "QA-005": passing("QA-005"),
    }
    ExecutionService(ExecutionClient(transport=transport, max_concurrency=1)).execute_approved(
        api_db, project_id=seed.project_id
    )

    report = read_developer_report(api_db, project_id=seed.project_id, settings=_settings())

    assert [record["test_id"] for record in report["qa_defects"]] == ["QA-001"]
    assert {record["test_id"] for record in report["qa_not_defects"]} == {"QA-002", "QA-003"}
    assert report["empty_reason"] is None


def test_an_inspection_whose_element_is_hidden_is_reported_as_a_defect(
    api_db: Session, seed: Any, transport: FakeTransport
) -> None:
    """QA-007's shape, through the report an operator reads.

    The case reaches the runner as an `assert` step on
    `role=link[name="Clearance"]` *and* as an `element_visible` claim on that
    same selector. When the step fails because the element is not visible, the
    expected result is what just failed - so this is the application
    disagreeing with the test, not a check tripping on the way to one.
    `app.execution.diagnosis._settles` is what tells the two apart, and before
    it this run reported INCONCLUSIVE and listed no defect at all.
    """
    selector = 'role=link[name="Clearance"]'
    not_visible = f"the element {selector!r} is not visible"
    transport.answers = {
        "QA-007": {
            "test_id": "QA-007",
            "name": "QA-007",
            "status": "failed",
            "runner_contract_version": 2,
            "error": not_visible,
            "failure": {
                "kind": "assertion_failed",
                "code": "assertion_failed",
                "detail": not_visible,
                "step": 2,
                "action": "assert",
                "selector": selector,
            },
            "steps": [
                {"step": 1, "action": "goto", "status": "passed"},
                {
                    "step": 2,
                    "action": "assert",
                    "status": "failed",
                    "error": not_visible,
                    "kind": "assertion_failed",
                    "code": "assertion_failed",
                    "selector": selector,
                },
            ],
        }
    }
    ExecutionService(ExecutionClient(transport=transport, max_concurrency=1)).execute_approved(
        api_db, project_id=seed.project_id
    )

    report = read_developer_report(api_db, project_id=seed.project_id, settings=_settings())

    assert [record["test_id"] for record in report["qa_defects"]] == ["QA-007"]
    assert "QA-007" not in {record["test_id"] for record in report["qa_not_defects"]}
    defect = report["qa_defects"][0]
    assert defect["failure_classification"] == "PRODUCT_DEFECT", defect
    assert "not visible" in defect["detail"].lower(), defect


def test_the_developer_report_tells_no_run_from_a_failing_run(
    api_db: Session, seed: Any, transport: FakeTransport
) -> None:
    before = read_developer_report(api_db, project_id=seed.project_id, settings=_settings())
    assert before["empty_reason"] == "no_run"
    assert before["run"] is None

    transport.answers = {
        case: failing(case, kind="assertion_failed", code="assertion_failed")
        for case in ("QA-001", "QA-002", "QA-003", "QA-005")
    }
    ExecutionService(ExecutionClient(transport=transport, max_concurrency=1)).execute_approved(
        api_db, project_id=seed.project_id
    )

    after = read_developer_report(api_db, project_id=seed.project_id, settings=_settings())
    assert after["empty_reason"] is None
    assert after["run"] is not None
    assert after["counts"]["qa_defects"] >= 1


def test_a_developer_report_cannot_read_another_project_s_run(
    client: TestClient, api_db: Session, seed: Any, transport: FakeTransport
) -> None:
    run_id = client.post(f"{BASE}/{seed.project_id}/tests/execute").json()["run_id"]
    other = seed_local_fixture_project(api_db, name="other")

    response = client.get(
        f"{BASE}/{other.project_id}/execution/developer-report",
        params={"run_id": run_id},
    )

    assert response.status_code == 404


# --- 8. the migration is real ------------------------------------------------


def test_the_execution_configs_table_is_created_by_a_migration(
    db_engine: sa.Engine,
) -> None:
    """The model and the migration agree, in the database the suite migrated.

    The `migrated_database` fixture runs `alembic upgrade head` against the test
    database, so this reads what the migrations actually produced - not what the
    metadata declares. A column added to `ExecutionConfig` without a migration
    fails here rather than at the first deployment.
    """
    from app.models.execution import ExecutionConfig

    inspector = sa.inspect(db_engine)
    assert "execution_configs" in inspector.get_table_names()

    migrated = {column["name"] for column in inspector.get_columns("execution_configs")}
    declared = {column.name for column in ExecutionConfig.__table__.columns}
    assert declared == migrated, {
        "declared only": sorted(declared - migrated),
        "migrated only": sorted(migrated - declared),
    }

    # The row belongs to its project and goes with it.
    keys = inspector.get_foreign_keys("execution_configs")
    assert any(
        key["referred_table"] == "projects" and key["options"].get("ondelete") == "CASCADE"
        for key in keys
    ), keys
