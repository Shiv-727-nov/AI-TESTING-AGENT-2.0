"""The integration's central claim, checked end to end and offline.

**What this proves.** An approved Phase 1 test suite, in the real Phase 1
schema, is converted by the real Phase 2 adapter, dispatched to the real Phase 2
Playwright runner, executed against a controlled local page, and its results are
persisted and readable back through the API - with the right verdict per case.

Nothing here is a stand-in for the thing being tested:

* the **suite** is built through `app.schemas.testing.TestSuite` and seeded as
  the pipeline's own rows, with a real approval pinning it to a real flow
  version (`tests/execution_local_fixtures.py`);
* the **adapter** is `app.testgen.phase2.convert_suite`, the same pure function
  the export endpoint serves;
* the **runner** is `app/execution/runner/playwright_runner.py` - the vendored,
  byte-identical Phase 2 engine - driven through `LocalTransport`, which
  launches a real headless Chromium;
* the **page** is `tests/fixtures/execution_html/`, served by a local HTTP
  server on an ephemeral port;
* the **persistence and retrieval** go through `POST /tests/execute`,
  `GET /tests/executions`, `GET /tests/executions/{run_id}` and
  `GET /execution/developer-report`.

**What is deliberately absent.** No provider call: `convert_suite` is pure and
nothing here generates or reconstructs anything. No public website: the approved
suite cites `http://fixture.local`, which does not resolve, and the configured
`base_url_override` is what points it at the local server - so a dropped
override fails DNS rather than reaching anything real. No destructive action:
the fixture pages are static, have no forms that submit and run no scripts.

These tests launch a browser, so they skip when `playwright` or its Chromium is
not installed. Everything else about the integration is checked without one in
`tests/test_execution_integration.py`.
"""

from __future__ import annotations

import functools
import threading
import uuid
from collections.abc import Iterator
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.db import get_db
from app.main import create_app
from app.schemas.enums import ExecutionStatus, FailureClassification
from app.schemas.testing import TestSuite
from tests.execution_local_fixtures import (
    HTML_ROOT,
    LocalExecutionSeed,
    seed_local_fixture_project,
)

BASE = "/api/v1/projects"


# --- a browser, or a skip -----------------------------------------------------


def _chromium_available() -> bool:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:  # pragma: no cover - depends on the environment
        return False
    try:
        with sync_playwright() as playwright:
            return Path(playwright.chromium.executable_path).is_file()
    except Exception:  # noqa: BLE001 - any failure here means "no browser"
        return False


pytestmark = pytest.mark.skipif(
    not _chromium_available(),
    reason="the local runner needs playwright and its Chromium; install with "
    "`pip install -e '.[walkthrough]' && python -m playwright install chromium`",
)


# --- the fixture application --------------------------------------------------


class _QuietHandler(SimpleHTTPRequestHandler):
    """`SimpleHTTPRequestHandler` without a line of log per request."""

    def log_message(self, format: str, *args: object) -> None:
        return


@pytest.fixture(scope="module")
def fixture_site() -> Iterator[str]:
    """The two fixture pages, served on an ephemeral loopback port.

    Loopback and ephemeral on purpose: the suite must not depend on a free
    well-known port, and nothing outside this machine can reach it.
    """
    handler = functools.partial(_QuietHandler, directory=str(HTML_ROOT))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


# --- the app, in local execution mode -----------------------------------------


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
def evidence_dir(tmp_path: Path) -> Path:
    """Where the runner writes screenshots and network logs for these tests.

    A temporary directory, so the suite leaves no artifacts in the repository -
    which is the whole reason the runner's evidence root is configurable.
    """
    return tmp_path / "evidence"


@pytest.fixture
def client(api_db: Session, evidence_dir: Path) -> Iterator[TestClient]:
    """The real app with `EXECUTION_MODE=local`: no execution service needed.

    Note what is *not* overridden: there is no fake transport and no patched
    `_service`. The request path is the production one, all the way down to a
    browser.
    """
    app = create_app()
    app.dependency_overrides[get_db] = lambda: api_db
    app.dependency_overrides[get_settings] = lambda: Settings(
        _env_file=None,
        execution_mode="local",
        execution_evidence_dir=str(evidence_dir),
        execution_timeout_seconds=120.0,
        execution_max_concurrency=2,
    )
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


@pytest.fixture
def seed(api_db: Session) -> LocalExecutionSeed:
    return seed_local_fixture_project(api_db)


@pytest.fixture
def configured(
    client: TestClient, seed: LocalExecutionSeed, fixture_site: str
) -> LocalExecutionSeed:
    """The project, with the fixture server saved as its base URL.

    Through `PUT /execution/config` rather than by writing the row, because the
    point is that the configuration the Execution Setup screen saves is the
    configuration a run uses.
    """
    response = client.put(
        f"{BASE}/{seed.project_id}/execution/config",
        json={"base_url_override": fixture_site, "environment_label": "local fixture"},
    )
    assert response.status_code == 200, response.text
    assert response.json()["resolved"]["base_url_override"] == fixture_site
    return seed


def _run(client: TestClient, project_id: uuid.UUID) -> dict:
    response = client.post(f"{BASE}/{project_id}/tests/execute")
    assert response.status_code == 200, response.text
    return response.json()


def _by_id(run: dict) -> dict[str, dict]:
    records = [*run.get("results", []), *run.get("not_eligible", [])]
    return {record["test_id"]: record for record in records}


# --- 1. the real runner, the real suite, the real verdicts -------------------


def test_the_approved_suite_executes_against_the_local_page(
    client: TestClient, configured: LocalExecutionSeed, fixture_site: str
) -> None:
    """The whole claim in one test.

    Four cases are dispatched to a real browser, and each gets the verdict the
    application actually supports: three assertions hold, one does not. The one
    that does not is `FAILED` - the application disagreeing with the test - and
    not an automation error, because the steps ran and the assertion was really
    evaluated.
    """
    run = _run(client, configured.project_id)
    records = _by_id(run)

    # The run is tied to the exact approved version, not to "the newest".
    assert run["suite_version_no"] == configured.suite_version_no
    assert run["flow_version_no"] == configured.flow_version_no
    assert run["tier"] == "execution_ready"
    assert run["runner_mode"] == "local"
    assert run["runner_contract_version"] == 2

    # Four passes, each of which the mapping only records because the result
    # showed a verifying assertion that held.
    #
    # QA-006 is the fourth, and it is here because the conversion learned to
    # read an assertion that quotes nothing. "The Cart link is visible."
    # declares `element state`, and the capture recorded a link named "Cart" -
    # so the claim is expressed as `element_visible` scoped to that link, with
    # the literal taken from the recording rather than from the sentence. It
    # used to be exploratory and withheld from this tier.
    for test_id in ("QA-001", "QA-002", "QA-005", "QA-006"):
        record = records[test_id]
        assert record["status"] == ExecutionStatus.PASSED.value, record
        assert record["verified_assertions"], record
        assert record["answered"] is True

    # One failure, and it is a statement about the application.
    failed = records[configured.failing_id]
    assert failed["status"] == ExecutionStatus.FAILED.value, failed
    assert failed["failure_classification"] == FailureClassification.PRODUCT_DEFECT.value
    assert "Your cart is full" in failed["detail"]

    # The withheld case was never sent to a browser.
    blocked = records[configured.blocked_id]
    assert blocked["status"] == ExecutionStatus.BLOCKED.value
    assert blocked["dispatched"] is False

    # Every dispatched case answered, so the run completed rather than partly.
    assert run["lifecycle"] == "completed"
    # Two failures, because QA-007 converts too: the flow declares a
    # "Clearance" link the capture never recorded, and the claim is grounded on
    # that declaration - marked `inferred`, so nothing downstream can mistake
    # it for an observation. The worry that a declared locator would make the
    # case pass against a page that does not show the element is answered by
    # the page itself: the element resolves, it is not visible, and the case
    # fails. `test_an_inspection_of_a_hidden_element_fails_as_a_product_defect`
    # is where that failure's classification is pinned.
    assert run["statuses"] == {"BLOCKED": 1, "FAILED": 2, "PASSED": 4}
    assert records[configured.inspection_fail_id]["status"] == ExecutionStatus.FAILED.value


def test_the_failing_case_keeps_its_own_phase_one_identity(
    client: TestClient, configured: LocalExecutionSeed
) -> None:
    """A failure is attributed to the case that failed, and to its evidence.

    The ID is the canonical Phase 1 `test_id`, not an index into a payload, and
    the segments behind the steps travel with the result - so "this failed" can
    be followed back to the recorded observations it was built from.
    """
    records = _by_id(_run(client, configured.project_id))

    failed = records[configured.failing_id]
    assert failed["test_id"] == "QA-003"
    assert failed["source_refs"], "provenance travels with the result"
    assert all(ref.startswith(configured.segment_prefix) for ref in failed["source_refs"])

    # And the step that failed is the assertion, named as the runner named it.
    assertion_steps = [step for step in failed["steps"] if str(step["step"]).startswith("Expected")]
    assert assertion_steps, failed["steps"]
    assert assertion_steps[0]["status"] == "failed"
    assert assertion_steps[0]["kind"] == "assertion_failed"
    assert assertion_steps[0]["action"] == "text_contains"


def test_the_runner_captured_evidence_for_every_dispatched_case(
    client: TestClient, configured: LocalExecutionSeed, evidence_dir: Path
) -> None:
    """Screenshots and network logs really are written, where configured.

    This is what makes `EXECUTION_EVIDENCE_DIR` worth having: the artifacts land
    outside the source tree, and the record points at them.
    """
    run = _run(client, configured.project_id)

    assert evidence_dir.is_dir(), "the runner wrote nothing"
    shots = list(evidence_dir.rglob("*.png"))
    logs = list(evidence_dir.rglob("network_logs.json"))
    assert shots, "no screenshot was captured"
    assert logs, "no network log was written"

    for record in run["results"]:
        assert record["screenshots"], record["test_id"]
        assert record["evidence_dir"], record["test_id"]


# --- 2. the base URL is applied, and recorded --------------------------------


def test_the_configured_base_url_is_what_was_executed(
    client: TestClient, configured: LocalExecutionSeed, fixture_site: str
) -> None:
    """The override is applied to the payload and recorded on the run.

    Recorded because a result obtained against a different origin from the one
    the approved suite cites must say so. A reader of this run can see which
    deployment the verdicts are about.
    """
    run = _run(client, configured.project_id)

    assert run["base_url_override"] == fixture_site
    assert run["environment_label"] == "local fixture"

    # Readiness shows the same payload that was dispatched, before dispatch.
    readiness = client.get(f"{BASE}/{configured.project_id}/execution/readiness").json()
    eligible = [case for case in readiness["cases"] if case["eligible"]]
    assert eligible
    for case in eligible:
        assert case["runner_case"]["url"].startswith(fixture_site)
        assert "fixture.local" not in case["runner_case"]["url"]


def test_without_the_override_the_unresolvable_origin_is_never_a_pass(
    client: TestClient, seed: LocalExecutionSeed
) -> None:
    """The safety net behind the fixture's placeholder origin.

    With no base URL configured the cases are executed against
    `http://fixture.local`, which does not resolve. Every case must therefore
    fail as an environment problem - never pass, and never be reported as the
    application disagreeing with the test.
    """
    run = _run(client, seed.project_id)

    dispatched = run["results"]
    assert dispatched
    for record in dispatched:
        assert record["status"] != ExecutionStatus.PASSED.value, record
        assert record["status"] in {
            ExecutionStatus.ENVIRONMENT_ERROR.value,
            ExecutionStatus.AUTOMATION_ERROR.value,
            ExecutionStatus.INCONCLUSIVE.value,
        }, record


# --- 3. persistence and retrieval --------------------------------------------


def test_the_run_is_persisted_and_readable_back_by_id(
    client: TestClient, configured: LocalExecutionSeed
) -> None:
    """A result survives the request that produced it, which is what a refresh
    depends on.
    """
    run = _run(client, configured.project_id)
    run_id = run["run_id"]

    listed = client.get(f"{BASE}/{configured.project_id}/tests/executions").json()
    assert listed["run_count"] == 1
    assert listed["runs"][0]["run_id"] == run_id

    detail = client.get(f"{BASE}/{configured.project_id}/tests/executions/{run_id}")
    assert detail.status_code == 200
    body = detail.json()
    assert body["run_id"] == run_id
    assert body["suite_version_no"] == configured.suite_version_no
    assert body["lifecycle"] == "completed"
    # The per-case verdicts are in the stored record, not only in the response
    # to the POST.
    statuses = {record["test_id"]: record["status"] for record in body["results"]}
    assert statuses["QA-003"] == ExecutionStatus.FAILED.value
    for test_id in configured.passing_ids:
        assert statuses[test_id] == ExecutionStatus.PASSED.value


def test_a_run_cannot_be_read_through_another_project(
    client: TestClient, configured: LocalExecutionSeed, api_db: Session
) -> None:
    """Project isolation on the detail endpoint, which is a new surface."""
    run_id = _run(client, configured.project_id)["run_id"]
    other = seed_local_fixture_project(api_db, name="another project")

    response = client.get(f"{BASE}/{other.project_id}/tests/executions/{run_id}")

    assert response.status_code == 404
    assert client.get(f"{BASE}/{other.project_id}/tests/executions").json()["run_count"] == 0


def test_the_approved_suite_is_unchanged_by_a_run(
    client: TestClient, configured: LocalExecutionSeed, api_db: Session
) -> None:
    """A failing run must not mutate the signed-off artifact.

    Every canonical `status` stays `NOT_RUN`, including the case that just
    failed in a real browser. The results are a separate observation.
    """
    _run(client, configured.project_id)

    from app.models.artifact import TestCaseVersion

    row = api_db.get(TestCaseVersion, configured.suite_version_id)
    assert row is not None
    stored = TestSuite.model_validate(row.artifact)
    assert stored.model_dump(mode="json") == configured.suite.model_dump(mode="json")
    for case in [*stored.qa, *stored.developer]:
        assert case.status is ExecutionStatus.NOT_RUN, case.test_id


# --- 4. the developer report --------------------------------------------------


def test_the_developer_report_reads_the_run_it_is_given(
    client: TestClient, configured: LocalExecutionSeed
) -> None:
    """Developer cases are unsupported, and the QA findings are split honestly."""
    run_id = _run(client, configured.project_id)["run_id"]

    report = client.get(
        f"{BASE}/{configured.project_id}/execution/developer-report",
        params={"run_id": run_id},
    )
    assert report.status_code == 200
    body = report.json()

    assert body["run_id"] == run_id
    assert body["suite_version_no"] == configured.suite_version_no
    assert body["empty_reason"] is None

    # Both developer cases are present, unsupported, and tied to Phase 1.
    assert body["counts"]["developer_total"] == 2
    assert body["counts"]["developer_executed"] == 0
    for case in body["developer_cases"]:
        assert case["status"] == "UNSUPPORTED"
        assert case["executed"] is False
        assert case["in_run"] is False
        assert case["run_id"] == run_id
        assert case["phase1_test_id"] in configured.developer_ids
        assert case["suite_version_no"] == configured.suite_version_no
        assert case["reason"]

    # Both QA failures are defects, and nothing that is not a defect is listed
    # as one: QA-003's assertion does not hold, and QA-007's hidden element
    # resolves and is not visible. A locator or environment problem would be
    # neither - `test_the_developer_report_separates_defects_from_automation_problems`
    # is where that separation is pinned.
    assert [record["test_id"] for record in body["qa_defects"]] == ["QA-003", "QA-007"]
    # Four, since QA-006 now converts - see the status assertion in
    # `test_the_approved_suite_executes_against_the_local_page`.
    assert body["counts"]["qa_passed"] == 4


def test_the_developer_report_says_when_there_is_no_run(
    client: TestClient, configured: LocalExecutionSeed
) -> None:
    """An unavailable report is never a passing one."""
    body = client.get(f"{BASE}/{configured.project_id}/execution/developer-report").json()

    assert body["run"] is None
    assert body["run_id"] is None
    assert body["empty_reason"] == "no_run"
    # The developer cases are still listed, still unsupported: that fact does
    # not depend on a run having happened.
    assert body["counts"]["developer_total"] == 2
    assert all(case["status"] == "UNSUPPORTED" for case in body["developer_cases"])
    assert body["qa_defects"] == []


def test_the_developer_report_defaults_to_this_suite_version_s_latest_run(
    client: TestClient, configured: LocalExecutionSeed
) -> None:
    """Without a run ID the newest run of *this version* is used."""
    first = _run(client, configured.project_id)["run_id"]
    second = _run(client, configured.project_id)["run_id"]
    assert first != second

    body = client.get(f"{BASE}/{configured.project_id}/execution/developer-report").json()

    assert body["run_id"] == second


# --- 7. a document-sourced suite, executed through the resolved target -------


@pytest.fixture
def document_sourced(api_db: Session, fixture_site: str) -> LocalExecutionSeed:
    """The same project, seeded as a suite reconstructed from a document.

    One fact differs from `seed`: no segment records a URL. That is the shape
    of a specification-sourced suite - a PDF says what an application does
    without saying where it is deployed - and it is the shape that converted to
    nothing at all before the project's own target became an input to the
    conversion.

    The target is the project's website record, written straight to the row
    rather than through Execution Setup, because the point of this test is the
    *other* source: a project nobody has configured still has somewhere its
    tests are aimed.
    """
    return seed_local_fixture_project(api_db, records_url=False, website_base_url=fixture_site)


def test_a_document_sourced_suite_really_executes_against_the_local_page(
    client: TestClient, document_sourced: LocalExecutionSeed
) -> None:
    """The regression, proved by a browser rather than by a label.

    Changing a readiness label would have been easy and worthless. What this
    asserts is that the case converted from a suite with no recorded URL is
    dispatched to a real Chromium against the real fixture page, and comes back
    with the verdict the page actually supports - including the one case whose
    assertion does not hold, which must fail *as a product defect* and not as
    an automation error.
    """
    run = _run(client, document_sourced.project_id)
    records = _by_id(run)

    assert run["suite_version_no"] == document_sourced.suite_version_no
    assert run["runner_mode"] == "local"

    # QA-002 and QA-005 quote text and a title, so their assertions are
    # grounded in the case's own words and survive the loss of the capture.
    for test_id in ("QA-002", "QA-005"):
        record = records[test_id]
        assert record["status"] == ExecutionStatus.PASSED.value, record
        assert record["verified_assertions"], record

    # The truthfulness check: this case's assertion is false of the page, and
    # the result says so for the right reason.
    failed = records[document_sourced.failing_id]
    assert failed["status"] == ExecutionStatus.FAILED.value, failed
    assert failed["failure_classification"] == FailureClassification.PRODUCT_DEFECT.value

    # And supplying a URL did not convert the case that had nothing to assert.
    assert records[document_sourced.blocked_id]["status"] == ExecutionStatus.BLOCKED.value
    assert records[document_sourced.blocked_id]["dispatched"] is False
    assert run["lifecycle"] == "completed"


def test_a_url_assertion_is_not_invented_once_the_url_is_configured(
    client: TestClient, document_sourced: LocalExecutionSeed
) -> None:
    """The fix supplies a URL to *start* on, and nothing more.

    QA-001's expected result is a navigation - "the cart page opens" - which
    becomes `url_contains` only because a capture recorded which URL that
    screen has. Strip the capture and that grounding is gone, so the case
    converts its steps and asserts nothing: it is `exploratory`, outside the
    default tier, and is recorded BLOCKED rather than dispatched.

    This is the boundary of the fix, asserted deliberately. A configured target
    says where a case begins; it is not evidence about where a click leads, and
    treating it as such would manufacture an assertion that passes on any page.
    """
    readiness = client.get(f"{BASE}/{document_sourced.project_id}/execution/readiness").json()
    case = next(item for item in readiness["cases"] if item["test_id"] == "QA-001")

    assert case["readiness"] == "exploratory"
    assert case["eligible"] is False
    assert case["runner_case"]["expected"] == [], "no assertion was invented"
    # Its steps did convert, and they start on the configured target.
    assert case["runner_case"]["steps"]
    assert case["runner_case"]["url"].startswith("http://127.0.0.1:")

    records = _by_id(_run(client, document_sourced.project_id))
    assert records["QA-001"]["status"] == ExecutionStatus.BLOCKED.value
    assert records["QA-001"]["dispatched"] is False


def test_a_document_sourced_suite_with_no_target_dispatches_nothing(
    client: TestClient, api_db: Session
) -> None:
    """The honest other half: no URL anywhere means no run, not a guessed one.

    No recorded URL and no project target. The suite is intact and approved,
    and the API refuses rather than inventing an origin - which is the property
    that keeps the fix from being "make everything green".
    """
    seed = seed_local_fixture_project(api_db, records_url=False, website_base_url="   ")

    readiness = client.get(f"{BASE}/{seed.project_id}/execution/readiness")
    assert readiness.status_code == 200, readiness.text
    assert readiness.json()["counts"]["eligible"] == 0
    assert readiness.json()["ready"] is False

    response = client.post(f"{BASE}/{seed.project_id}/tests/execute")

    assert response.status_code == 422, response.text
    assert response.json()["detail"]["details"]["target"]["target"] is None


# --- 9. an inspection verified by the element it named ------------------------


@pytest.fixture
def exploratory(
    client: TestClient, seed: LocalExecutionSeed, fixture_site: str
) -> LocalExecutionSeed:
    """The project with the exploratory tier enabled, through the real endpoint.

    QA-006 and QA-007 are inspections whose stated outcome - "The Cart link is
    visible." - was once thought beyond any assertion. Both now convert to an
    `element_visible` claim and run in the default tier, so this fixture no
    longer decides whether they are dispatched; it keeps the tier enabled so
    the two tests below hold whichever tier they fall in, and remains the
    honest place to prove that their *steps* really do check something: the
    runner's `assert` step resolves the element and fails when it is not
    visible.
    """
    response = client.put(
        f"{BASE}/{seed.project_id}/execution/config",
        json={
            "base_url_override": fixture_site,
            "include_exploratory": True,
            "environment_label": "local fixture",
        },
    )
    assert response.status_code == 200, response.text
    assert response.json()["resolved"]["include_exploratory"] is True
    return seed


def test_an_inspection_case_is_verified_by_a_real_browser_check(
    client: TestClient, exploratory: LocalExecutionSeed
) -> None:
    """A case whose whole verification is an inspection step, really run.

    "Locate the Cart link" names the element to look at and quotes no text. The
    conversion expresses that as the runner's `assert` step with a selector and
    no value, which resolves the element uniquely and checks that it is
    visible. The case therefore carries an empty `expected` list and is still
    execution-ready - and the result records it as a pass *because the check
    held*, not because nothing threw.

    Before this, such a case was reported `unmappable_expected_result` and
    converted to nothing: 87 cases across the stored suites, this shape.
    """
    records = _by_id(_run(client, exploratory.project_id))

    passed = records[exploratory.inspection_pass_id]
    assert passed["status"] == ExecutionStatus.PASSED.value, passed
    # The verification is the step, and it is counted as one.
    assert passed["verified_assertions"], passed
    assert passed["answered"] is True


def test_an_inspection_of_a_hidden_element_fails_as_a_product_defect(
    client: TestClient, exploratory: LocalExecutionSeed
) -> None:
    """The truthfulness half: the page hides it, so the case fails.

    `clearance-link` is declared by the approved flow and `hidden` on the page.
    The element resolves - so this is not the automation failing to find it -
    and the claim that it is visible does not hold, which is the application
    disagreeing with the test.
    """
    records = _by_id(_run(client, exploratory.project_id))

    failed = records[exploratory.inspection_fail_id]
    assert failed["status"] == ExecutionStatus.FAILED.value, failed
    assert failed["failure_classification"] == FailureClassification.PRODUCT_DEFECT.value
    assert "not visible" in failed["detail"].lower(), failed["detail"]


def test_an_inspection_naming_nothing_is_still_withheld(
    client: TestClient, configured: LocalExecutionSeed
) -> None:
    """The control, so the fix stays narrow.

    QA-004 quotes no text and declares no target, so there is nothing for a
    runner to check. It is still converted to nothing and recorded BLOCKED -
    the fix added a second way to express an inspection, not a way to pass one
    that says nothing.
    """
    records = _by_id(_run(client, configured.project_id))

    blocked = records[configured.blocked_id]
    assert blocked["status"] == ExecutionStatus.BLOCKED.value
    assert blocked["dispatched"] is False
