"""Where a run is aimed, and what happens when nobody said.

These tests exist because of a measured failure: an approved suite of 110 QA
cases reported *every one* of them `missing_url` and converted none. The suite
was reconstructed from a 26-page specification, so no segment recorded a URL,
and the only URL the system knew - the project's own target - was never an
input to the conversion. `apply_base_url` could not help: it re-origins a case
that already has a URL, so it runs after the decision that there was none.

So what is checked here is the resolution itself, in both directions:

* a project that *has* a target resolves it, from the strongest source, and
  that URL is the one the conversion and the dispatch consume;
* a project that has none stays blocked, with a finding that says what to set;
* a stored value that is not a usable URL is **rejected and reported**, never
  repaired into something that would run;
* one project's target never answers for another's;
* the runner service's own address is never mistaken for the application.

Offline throughout: no provider, no browser, no network. The database is the
test database, and every artifact is seeded through the real Phase 1 schemas.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterator

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.db import get_db
from app.execution.configuration import ExecutionSettings, save_settings
from app.execution.readiness import read_readiness
from app.execution.target import TargetSource, resolve_target
from app.main import create_app
from app.models import Project, Website
from app.testgen.phase2 import FallbackTarget, convert_suite
from tests.execution_local_fixtures import (
    FIXTURE_ORIGIN,
    seed_local_fixture_project,
)

BASE = "/api/v1/projects"


# --- helpers ------------------------------------------------------------------


def _settings(**overrides: object) -> Settings:
    """Settings with no `.env` behind them, so a test states what it relies on."""
    return Settings(_env_file=None, **overrides)  # type: ignore[arg-type]


def _website_url(session: Session, project_id: uuid.UUID, url: str) -> None:
    """Rewrite the project's website target, as a project edit would."""
    project = session.get(Project, project_id)
    assert project is not None
    website = session.get(Website, project.website_id)
    assert website is not None
    website.base_url = url
    session.flush()


@pytest.fixture
def api_db(db_engine: sa.Engine) -> Iterator[Session]:
    """A session whose commits become savepoints, so a router may commit."""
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


# --- 1. the resolution order --------------------------------------------------


def test_the_saved_execution_configuration_is_the_strongest_source(
    db_session: Session,
) -> None:
    """What an operator typed into Execution Setup wins over the project record."""
    seed = seed_local_fixture_project(db_session, website_base_url="https://recorded.test")
    save_settings(
        db_session,
        project_id=seed.project_id,
        settings=ExecutionSettings(base_url_override="https://configured.test"),
    )

    resolution = resolve_target(db_session, project_id=seed.project_id)

    assert resolution.target is not None
    assert resolution.target.url == "https://configured.test"
    assert resolution.target.source is TargetSource.EXECUTION_CONFIG
    assert not resolution.rejected


def test_the_project_website_answers_when_nothing_is_configured(
    db_session: Session,
) -> None:
    """The URL the project was created against is a real source, not a guess."""
    seed = seed_local_fixture_project(db_session, website_base_url="https://recorded.test/app")

    resolution = resolve_target(db_session, project_id=seed.project_id)

    assert resolution.target is not None
    # The path survives: a website record may legitimately carry one, and it is
    # part of where the application lives.
    assert resolution.target.url == "https://recorded.test/app"
    assert resolution.target.source is TargetSource.PROJECT_WEBSITE


def test_a_project_with_no_usable_target_resolves_nothing(db_session: Session) -> None:
    """An absence is reported as one. Nothing is invented to fill it."""
    seed = seed_local_fixture_project(db_session, website_base_url="   ")

    resolution = resolve_target(db_session, project_id=seed.project_id)

    assert resolution.target is None
    assert resolution.fallback is None


# --- 2. a stored value that cannot be a target --------------------------------


@pytest.mark.parametrize(
    ("stored", "fragment"),
    [
        ("file:///etc/passwd", "not a scheme"),
        ("ftp://files.test/app", "not a scheme"),
        ("staging.example.com", "names no scheme"),
        ("https://", "names no host"),
    ],
)
def test_a_malformed_stored_target_is_rejected_and_reported(
    db_session: Session, stored: str, fragment: str
) -> None:
    """Rejected, named, and never repaired into something that would run.

    `file://` is the one that matters most: a case executed against it would
    make the runner read the host's disk, which is not a thing a stored project
    field should be able to ask for.
    """
    seed = seed_local_fixture_project(db_session, website_base_url=stored)

    resolution = resolve_target(db_session, project_id=seed.project_id)

    assert resolution.target is None
    assert [entry.source for entry in resolution.rejected] == [TargetSource.PROJECT_WEBSITE]
    rejection = resolution.rejected[0]
    assert fragment in rejection.reason
    assert rejection.value == stored


def test_a_rejected_website_does_not_stop_a_configured_target(
    db_session: Session,
) -> None:
    """Resolution continues past a rejection, and still reports it.

    Both halves are the point: the run can proceed on the configured URL, and
    the unusable project field is still something a human should fix.
    """
    seed = seed_local_fixture_project(db_session, website_base_url="not-a-url")
    save_settings(
        db_session,
        project_id=seed.project_id,
        settings=ExecutionSettings(base_url_override="https://configured.test"),
    )

    resolution = resolve_target(db_session, project_id=seed.project_id)

    assert resolution.target is not None
    assert resolution.target.source is TargetSource.EXECUTION_CONFIG
    assert len(resolution.rejected) == 1
    assert resolution.rejected[0].source is TargetSource.PROJECT_WEBSITE


# --- 3. what is deliberately not a source ------------------------------------


def test_the_runner_service_address_is_never_a_target(db_session: Session) -> None:
    """`EXECUTION_BASE_URL` is where the runner listens, not the app under test.

    Resolving it as a target would aim every case at this backend's own API, so
    the resolver does not take `Settings` at all - which is what this asserts.
    """
    seed = seed_local_fixture_project(db_session, website_base_url="  ")

    resolution = resolve_target(db_session, project_id=seed.project_id)

    assert resolution.target is None
    # The signature is the guarantee: there is no way to pass the setting in.
    import inspect

    assert "settings" not in inspect.signature(resolve_target).parameters


# --- 4. project isolation -----------------------------------------------------


def test_one_project_target_never_answers_for_another(db_session: Session) -> None:
    """Two projects, two targets, each resolved from its own rows."""
    first = seed_local_fixture_project(db_session, website_base_url="https://first.test")
    second = seed_local_fixture_project(db_session, website_base_url="  ")
    save_settings(
        db_session,
        project_id=first.project_id,
        settings=ExecutionSettings(base_url_override="https://first-configured.test"),
    )

    one = resolve_target(db_session, project_id=first.project_id)
    other = resolve_target(db_session, project_id=second.project_id)

    assert one.target is not None
    assert one.target.url == "https://first-configured.test"
    # The project with nothing of its own resolves nothing - it does not borrow
    # the neighbour's URL, its configuration, or its website.
    assert other.target is None


def test_an_unknown_project_resolves_nothing(db_session: Session) -> None:
    """No row, no target, and no exception: the callers own the 404."""
    assert resolve_target(db_session, project_id=uuid.uuid4()).target is None


# --- 5. the conversion consumes it -------------------------------------------


def test_a_document_sourced_suite_converts_once_the_target_is_supplied(
    db_session: Session,
) -> None:
    """The measured failure, in miniature, and its fix.

    The same seed twice, differing in one fact: whether the capture recorded a
    URL. Without a URL and without a fallback, every case is `missing_url` and
    none is built - which is what 110 of 110 cases did. With the project's own
    target supplied, the cases convert.
    """
    from app.execution.service import ExecutionService
    from app.testgen.approval_service import TestSuiteApprovalService

    seed = seed_local_fixture_project(db_session, records_url=False)
    approved = TestSuiteApprovalService().approved_suite(db_session, project_id=seed.project_id)
    flow = ExecutionService._pinned_flow(db_session, approved)
    segments = ExecutionService._segments(db_session, seed.project_id)

    without = convert_suite(approved.test_suite, flow, segments)
    assert not [outcome for outcome in without.outcomes if outcome.case is not None]
    assert all(
        any(problem.kind.value == "missing_url" for problem in outcome.problems)
        for outcome in without.outcomes
    )

    with_target = convert_suite(
        approved.test_suite,
        flow,
        segments,
        fallback_target=FallbackTarget(url="https://supplied.test", detail="a test"),
    )
    built = [outcome for outcome in with_target.outcomes if outcome.case is not None]
    assert built, "the fallback target should let the convertible cases build"
    assert all(case.case.url == "https://supplied.test" for case in built)
    # No case gained a `missing_url` problem, and none of the other gates moved.
    assert not [
        problem
        for outcome in with_target.outcomes
        for problem in outcome.problems
        if problem.kind.value == "missing_url"
    ]


def test_a_recorded_url_still_wins_over_the_project_target(
    db_session: Session,
) -> None:
    """The fallback is a fallback. A walkthrough's own URL is more specific."""
    from app.execution.service import ExecutionService
    from app.testgen.approval_service import TestSuiteApprovalService

    seed = seed_local_fixture_project(db_session)
    approved = TestSuiteApprovalService().approved_suite(db_session, project_id=seed.project_id)
    flow = ExecutionService._pinned_flow(db_session, approved)
    segments = ExecutionService._segments(db_session, seed.project_id)

    report = convert_suite(
        approved.test_suite,
        flow,
        segments,
        fallback_target=FallbackTarget(url="https://ignored.test", detail="a test"),
    )
    built = [outcome.case for outcome in report.outcomes if outcome.case is not None]

    assert built
    for case in built:
        assert case.url.startswith(FIXTURE_ORIGIN)
        # Recorded means traceable: the URL still cites the segment that
        # recorded it, which a configured URL cannot and does not pretend to.
        assert case.url_source_refs
        assert case.url_origin == "evidence"


def test_a_fallback_url_cites_no_segment_and_says_so(db_session: Session) -> None:
    """Provenance survives the fix: a configured URL is labelled as one.

    This is what stops the fallback from quietly laundering a configured value
    into something that reads as recorded evidence.
    """
    from app.execution.service import ExecutionService
    from app.testgen.approval_service import TestSuiteApprovalService

    seed = seed_local_fixture_project(db_session, records_url=False)
    approved = TestSuiteApprovalService().approved_suite(db_session, project_id=seed.project_id)
    report = convert_suite(
        approved.test_suite,
        ExecutionService._pinned_flow(db_session, approved),
        ExecutionService._segments(db_session, seed.project_id),
        fallback_target=FallbackTarget(
            url="https://supplied.test", detail="the base URL saved in Execution Setup"
        ),
    )
    built = [outcome.case for outcome in report.outcomes if outcome.case is not None]

    assert built
    for case in built:
        assert case.url_source_refs == ()
        assert case.url_origin == "the base URL saved in Execution Setup"


# --- 6. readiness reports it ---------------------------------------------------


def test_readiness_reports_the_resolved_target(db_session: Session) -> None:
    """Execution Setup shows the URL that will actually be consumed."""
    seed = seed_local_fixture_project(
        db_session, records_url=False, website_base_url="https://recorded.test"
    )

    payload = read_readiness(db_session, project_id=seed.project_id, settings=_settings()).to_dict()

    assert payload["target"]["target"]["url"] == "https://recorded.test"
    assert payload["target"]["target"]["source"] == "project_website"
    assert payload["counts"]["eligible"] > 0
    codes = {finding["code"] for finding in payload["findings"]}
    assert "target_resolved" in codes
    assert "no_target_url" not in codes


def test_readiness_blocks_and_explains_when_no_target_resolves(
    db_session: Session,
) -> None:
    """Blocked, with the remedy, rather than a green screen or a bare count."""
    seed = seed_local_fixture_project(db_session, records_url=False, website_base_url="  ")

    readiness = read_readiness(db_session, project_id=seed.project_id, settings=_settings())
    payload = readiness.to_dict()

    assert payload["counts"]["eligible"] == 0
    assert readiness.ready is False
    finding = next(item for item in payload["findings"] if item["code"] == "no_target_url")
    assert finding["blocking"] is True
    assert "Execution Setup" in finding["message"]


def test_readiness_reports_an_unusable_stored_target(db_session: Session) -> None:
    """A rejection is visible on the screen that could fix it."""
    seed = seed_local_fixture_project(
        db_session, records_url=False, website_base_url="file:///etc/passwd"
    )

    payload = read_readiness(db_session, project_id=seed.project_id, settings=_settings()).to_dict()

    finding = next(item for item in payload["findings"] if item["code"] == "invalid_target_url")
    assert "file:///etc/passwd" in finding["message"]
    assert payload["target"]["target"] is None


# --- 7. readiness and the dispatch cannot disagree ----------------------------


def test_readiness_and_execution_resolve_the_same_target(db_session: Session) -> None:
    """One resolver, so the two paths cannot drift.

    Checked by resolving independently along each path and comparing, rather
    than by trusting that both call the same function: a later edit that
    inlined one of them would fail here.
    """
    seed = seed_local_fixture_project(
        db_session, records_url=False, website_base_url="https://recorded.test"
    )
    from app.execution.service import ExecutionService
    from app.testgen.approval_service import TestSuiteApprovalService

    readiness = read_readiness(db_session, project_id=seed.project_id, settings=_settings())
    eligible_from_readiness = {case["test_id"] for case in readiness.cases if case["eligible"]}

    approved = TestSuiteApprovalService().approved_suite(db_session, project_id=seed.project_id)
    dispatch_report = convert_suite(
        approved.test_suite,
        ExecutionService._pinned_flow(db_session, approved),
        ExecutionService._segments(db_session, seed.project_id),
        fallback_target=resolve_target(db_session, project_id=seed.project_id).fallback,
    )
    eligible_from_dispatch = {
        outcome.test_id
        for outcome in dispatch_report.outcomes
        if outcome.case is not None and outcome.exported_in(readiness.tier)
    }

    assert eligible_from_readiness == eligible_from_dispatch
    assert eligible_from_readiness


def test_a_stale_readiness_cannot_bypass_execution_time_validation(
    api_db: Session,
) -> None:
    """The target is re-read at dispatch, not taken from the browser's copy.

    Readiness is computed while a target resolves; the target is then removed;
    the run is started with the *same* request a green screen would have sent.
    It must refuse, because the information that made the screen green is no
    longer true.
    """
    seed = seed_local_fixture_project(
        api_db, records_url=False, website_base_url="https://recorded.test"
    )
    app = create_app()
    app.dependency_overrides[get_db] = lambda: api_db
    app.dependency_overrides[get_settings] = lambda: _settings(
        execution_base_url="http://127.0.0.1:9", execution_mode="http"
    )

    with TestClient(app) as client:
        before = client.get(f"{BASE}/{seed.project_id}/execution/readiness")
        assert before.status_code == 200, before.text
        assert before.json()["counts"]["eligible"] > 0

        _website_url(api_db, seed.project_id, "   ")

        response = client.post(f"{BASE}/{seed.project_id}/tests/execute")

    app.dependency_overrides.clear()
    # 422 is this API's "nothing in the approved suite is executable", and the
    # detail names the target so the refusal is actionable. What must not
    # happen is a dispatch, or a recorded pass.
    assert response.status_code == 422, response.text
    detail = response.json()["detail"]
    assert detail["details"]["target"]["target"] is None


# --- 8. accounting survives ---------------------------------------------------


def test_a_mixed_suite_keeps_its_full_accounting(db_session: Session) -> None:
    """Every QA case is accounted for, eligible or not, and nothing vanishes."""
    seed = seed_local_fixture_project(
        db_session, records_url=False, website_base_url="https://recorded.test"
    )

    readiness = read_readiness(db_session, project_id=seed.project_id, settings=_settings())
    payload = readiness.to_dict()
    counts = payload["counts"]

    assert counts["qa_total"] == len(seed.suite.qa)
    assert counts["eligible"] + counts["withheld"] == counts["qa_total"]
    assert len(payload["cases"]) == counts["qa_total"]
    # A withheld case keeps a reason. "Blocked" with no explanation is the
    # thing this whole module exists to stop.
    for case in payload["cases"]:
        if not case["eligible"]:
            assert case["reason"]
    # The blocked case is still blocked: supplying a URL does not convert a
    # case that had nothing quotable to assert.
    withheld = {case["test_id"] for case in payload["cases"] if not case["eligible"]}
    assert seed.blocked_id in withheld


def test_developer_cases_stay_separate_from_the_browser_suite(
    db_session: Session,
) -> None:
    """A supplied target does not drag a unit test into a browser run."""
    seed = seed_local_fixture_project(
        db_session, records_url=False, website_base_url="https://recorded.test"
    )

    payload = read_readiness(db_session, project_id=seed.project_id, settings=_settings()).to_dict()

    qa_ids = {case["test_id"] for case in payload["cases"]}
    developer = payload["developer_cases"]
    assert {case["test_id"] for case in developer} == set(seed.developer_ids)
    assert not qa_ids & set(seed.developer_ids)
    for case in developer:
        assert case["supported"] is False
        assert case["eligible"] is False
        assert case["readiness"] == "unsupported"


def test_identity_and_citations_survive_the_fallback(db_session: Session) -> None:
    """Suite version, flow version, test IDs and step citations all come through."""
    seed = seed_local_fixture_project(
        db_session, records_url=False, website_base_url="https://recorded.test"
    )

    readiness = read_readiness(db_session, project_id=seed.project_id, settings=_settings())

    assert readiness.suite_version_id == seed.suite_version_id
    assert readiness.suite_version_no == seed.suite_version_no
    assert readiness.flow_version_no == seed.flow_version_no
    for case in readiness.cases:
        assert case["test_id"] in {qa.test_id for qa in seed.suite.qa}
        if case["eligible"]:
            assert case["runner_case"]["id"] == case["test_id"]
            # The steps still cite the segments behind them, even though the
            # URL no longer can.
            assert case["source_refs"]
            assert all(ref.startswith(seed.segment_prefix) for ref in case["source_refs"])


# --- 9. the recorded run says where it ran ------------------------------------


def test_a_recorded_run_names_the_target_it_ran_against(api_db: Session) -> None:
    """Provenance survives into the stored run, not just the readiness view.

    A result obtained against a URL that came from the project record rather
    than from the suite's own evidence has to say so, or a reader of the run
    cannot tell which application answered. Checked through the retrieval API,
    because the value is only useful if it is readable back.
    """
    # Closed loopback on purpose: the discard port refuses instantly, so the
    # run records a real environment error without a DNS lookup and without a
    # packet leaving this machine. Where the run *ran* is the subject here;
    # whether it passed is not.
    unreachable = "http://127.0.0.1:9"
    seed = seed_local_fixture_project(api_db, records_url=False, website_base_url=unreachable)
    app = create_app()
    app.dependency_overrides[get_db] = lambda: api_db
    app.dependency_overrides[get_settings] = lambda: _settings(execution_mode="local")

    with TestClient(app) as client:
        started = client.post(f"{BASE}/{seed.project_id}/tests/execute")
        assert started.status_code == 200, started.text
        run_id = started.json()["run_id"]
        assert started.json()["target"]["target"]["url"] == unreachable

        fetched = client.get(f"{BASE}/{seed.project_id}/tests/executions/{run_id}")

    app.dependency_overrides.clear()
    assert fetched.status_code == 200, fetched.text
    target = fetched.json()["target"]
    assert target["target"]["url"] == unreachable
    assert target["target"]["source"] == "project_website"
    # Nothing passed, and nothing was reported as a product defect: an
    # unreachable origin is the environment's problem, not the test's.
    statuses = set(fetched.json()["statuses"])
    assert "PASSED" not in statuses


# --- 10. where a run would be dispatched, said before it is -------------------


def test_readiness_names_the_runner_address_in_http_mode(db_session: Session) -> None:
    """The diagnostic that was missing when the UI said "could not be reached".

    Readiness could only say "configured" or "not configured", so the first
    sign that the address was not an execution service was a dispatch coming
    back 503 - which reads as an outage. Naming the address up front makes a
    wrong one visible without dispatching anything.
    """
    seed = seed_local_fixture_project(db_session, website_base_url="https://app.test")

    payload = read_readiness(
        db_session,
        project_id=seed.project_id,
        settings=_settings(execution_mode="http", execution_base_url="http://127.0.0.1:9100"),
    ).to_dict()

    finding = next(item for item in payload["findings"] if item["code"] == "runner_transport")
    assert finding["blocking"] is False
    assert finding["details"]["execution_mode"] == "http"
    assert finding["details"]["runner_address"] == "http://127.0.0.1:9100"
    # And it says what that address is not, because the live defect was an
    # application origin and a runner address being confused for each other.
    assert "not the application under test" in finding["message"]


def test_the_runner_address_is_reported_without_credentials_or_path(
    db_session: Session,
) -> None:
    """This string is served to a browser, so it carries scheme, host and port.

    A deployment is free to put credentials in the setting even though this
    integration never needs them there; echoing them back to a page would be
    this module leaking them.
    """
    seed = seed_local_fixture_project(db_session, website_base_url="https://app.test")

    payload = read_readiness(
        db_session,
        project_id=seed.project_id,
        settings=_settings(
            execution_mode="http",
            execution_base_url="https://user:s3cret@runner.test:8443/execute?k=v",
        ),
    ).to_dict()

    finding = next(item for item in payload["findings"] if item["code"] == "runner_transport")
    assert finding["details"]["runner_address"] == "https://runner.test:8443"
    # The credential and the query never appear anywhere in the payload, and
    # the address carries no path. (`/execute/functional` does occur in the
    # capability notes, as fixed documentation about the runner's own endpoint
    # rather than as an echo of this setting - so the path check is made on the
    # reported address itself.)
    serialised = json.dumps(payload)
    for leaked in ("s3cret", "user:s3cret", "k=v"):
        assert leaked not in serialised, leaked
    assert "/" not in finding["details"]["runner_address"].removeprefix("https://")


def test_readiness_says_so_when_the_runner_is_in_process(db_session: Session) -> None:
    """`local` mode needs no address, and must not be shown one."""
    seed = seed_local_fixture_project(db_session, website_base_url="https://app.test")

    payload = read_readiness(
        db_session, project_id=seed.project_id, settings=_settings(execution_mode="local")
    ).to_dict()

    finding = next(item for item in payload["findings"] if item["code"] == "runner_transport")
    assert finding["details"]["runner_address"] is None
    assert "in this process" in finding["message"]
    # `local` is configured by definition, so the blocking finding is absent.
    assert "execution_not_configured" not in {item["code"] for item in payload["findings"]}


def test_an_unconfigured_http_runner_still_blocks(db_session: Session) -> None:
    """The pre-existing blocking finding is unchanged by the new note."""
    seed = seed_local_fixture_project(db_session, website_base_url="https://app.test")

    payload = read_readiness(
        db_session,
        project_id=seed.project_id,
        settings=_settings(execution_mode="http", execution_base_url=None),
    ).to_dict()

    codes = {item["code"] for item in payload["findings"]}
    assert "execution_not_configured" in codes
    assert "runner_transport" not in codes, "nothing to name when nothing is set"
    assert payload["ready"] is False
