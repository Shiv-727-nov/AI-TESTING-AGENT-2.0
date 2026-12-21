"""Excel export of an approved test suite (M6).

The last step of Phase 1: **generate -> retrieve -> edit -> approve ->
export**. What matters about it, and what this module is organised around:

*It ships what was signed off.* Not the newest artifact — a suite edited or
regenerated after approval must not leak into a download, and nothing can be
exported before a human has approved something.

*Traceability survives the last step.* The whole pipeline exists so a test can
be traced back to the source material that justified it; an export that dropped
the citations would break that at the only point a human actually reads.

*The file is a real `.xlsx`.* Read back with openpyxl, not asserted by byte
count — including the padded `test_data` M5.2 widened the schema to keep, which
Excel would happily coerce away.

**No provider, no network, no LLM.** The exporter is pure, so most of this
module tests it directly on an artifact; the endpoint tests cover the HTTP
contract.
"""

import uuid
from collections.abc import Iterator
from datetime import UTC, datetime
from io import BytesIO
from typing import Any

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient
from openpyxl import load_workbook
from sqlalchemy.orm import Session

from app.api.v1.tests_review import get_test_approval_service
from app.core.errors import NotFoundError
from app.db import get_db
from app.flow.schemas import ApprovalRequest, ReviewAction
from app.main import create_app
from app.schemas.testing import TestSuite
from app.testgen.approval_service import TestSuiteApprovalService
from app.testgen.export import (
    DEVELOPER_SHEET,
    MEDIA_TYPE,
    QA_SHEET,
    SUMMARY_SHEET,
    build_workbook,
    export_filename,
)
from app.testgen.review_service import TestSuiteReviewService
from app.testgen.schemas import TestSuiteEditRequest
from tests.testgen_fixtures import (
    FIXTURE_SCREEN_IDS,
    QA_CASES_PER_SCREEN,
    Seeded,
    generate_suite,
    seed_approved,
    valid_suite_payload,
)

BASE = "/api/v1/projects"
EXPECTED_QA_COUNT = len(FIXTURE_SCREEN_IDS) * QA_CASES_PER_SCREEN

pytestmark = pytest.mark.usefixtures("db_session")


# --- the pure exporter -----------------------------------------------------------


@pytest.fixture
def suite(db_session: Session) -> TestSuite:
    """A realistic suite, built from the shared fixture, parsed once."""
    return TestSuite.model_validate(valid_suite_payload(seed_approved(db_session)))


def workbook_of(suite: TestSuite, **overrides: Any) -> Any:
    """Build and immediately read back, which is the only honest assertion."""
    kwargs: dict[str, Any] = {
        "project_name": "ShopSphere Auth",
        "suite_version_no": 3,
        "flow_version_no": 2,
        "approved_by": "human:qa-lead",
        "approved_at": datetime(2026, 10, 9, 11, 30, tzinfo=UTC),
        "approval_comment": "Reviewed against the signed-off flow",
    }
    kwargs.update(overrides)
    return load_workbook(BytesIO(build_workbook(suite, **kwargs)))


def rows_of(sheet: Any) -> list[list[Any]]:
    """Every data row (the header is row 1), as lists."""
    return [list(row) for row in sheet.iter_rows(min_row=2, values_only=True)]


def column(sheet: Any, header: str) -> list[Any]:
    """One column's data values, addressed by its header text."""
    headers = [cell.value for cell in sheet[1]]
    index = headers.index(header)
    return [row[index] for row in rows_of(sheet)]


def test_the_workbook_has_the_three_sheets(suite: TestSuite) -> None:
    assert workbook_of(suite).sheetnames == [QA_SHEET, DEVELOPER_SHEET, SUMMARY_SHEET]


def test_every_qa_case_becomes_a_row(suite: TestSuite) -> None:
    """Nothing is filtered, sampled or truncated on the way out."""
    sheet = workbook_of(suite)[QA_SHEET]

    assert len(rows_of(sheet)) == EXPECTED_QA_COUNT == len(suite.qa)
    assert column(sheet, "Test ID") == [case.test_id for case in suite.qa]


def test_every_developer_case_becomes_a_row(suite: TestSuite) -> None:
    sheet = workbook_of(suite)[DEVELOPER_SHEET]

    assert len(rows_of(sheet)) == len(suite.developer)
    assert column(sheet, "Test ID") == [case.test_id for case in suite.developer]
    assert column(sheet, "Function Under Test") == [
        case.function_under_test for case in suite.developer
    ]


def test_a_qa_row_carries_the_fields_a_tester_needs(suite: TestSuite) -> None:
    """ID, title, category, priority, screen, preconditions, steps, data,
    expected result — the whole executable case, not a summary of it."""
    sheet = workbook_of(suite)[QA_SHEET]
    case = suite.qa[0]

    assert [cell.value for cell in sheet[1]] == [
        "Test ID",
        "Title",
        "Category",
        "Priority",
        "Screen ID",
        "Preconditions",
        "Steps",
        "Test Data",
        "Expected Result",
        "Source Segments",
    ]
    row = rows_of(sheet)[0]
    assert row[0] == case.test_id
    assert row[1] == case.title
    assert row[2] == case.category.value
    assert row[3] == case.priority.value
    assert row[4] == case.screen_id
    assert case.preconditions[0] in row[5]
    assert row[8] == case.expected_result
    # Steps are numbered in execution order, with each step's own data beside it.
    assert row[6].startswith("1. ")
    assert f"{len(case.steps)}. {case.steps[-1].action}" in row[6]
    assert "[data: user@example.com]" in row[6]


def test_a_developer_row_carries_setup_assertions_and_mocks(suite: TestSuite) -> None:
    sheet = workbook_of(suite)[DEVELOPER_SHEET]
    case = suite.developer[0]
    row = rows_of(sheet)[0]

    assert [cell.value for cell in sheet[1]] == [
        "Test ID",
        "Title",
        "Component",
        "Function Under Test",
        "Framework",
        "Setup",
        "Assertions",
        "Mocks Needed",
        "Screen ID",
        "File Path Hint",
        "Source Segments",
    ]
    assert row[2] == case.component
    assert row[4] == case.framework
    assert case.assertions[0] in row[6]


def test_source_references_survive_the_export(suite: TestSuite) -> None:
    """The traceability identifiers, preserved where a human reads them.

    Segment ID *and* confidence: an inferred citation is a conclusion someone
    drew, and a reader deciding how much to trust a case needs to know which
    kind it is.
    """
    book = workbook_of(suite)
    qa_refs = column(book[QA_SHEET], "Source Segments")
    dev_refs = column(book[DEVELOPER_SHEET], "Source Segments")

    for case, rendered in zip(suite.qa, qa_refs, strict=True):
        for ref in case.source_refs:
            assert ref.segment_id in rendered
            assert ref.confidence.value in rendered
    for case, rendered in zip(suite.developer, dev_refs, strict=True):
        for ref in case.source_refs:
            assert ref.segment_id in rendered

    # Every distinct cited segment is also listed once on the summary sheet,
    # so the workbook as a whole says what source it was built from.
    summary = dict(rows_of(book[SUMMARY_SHEET]))
    assert summary["Cited source segments"] == str(len(suite.referenced_segment_ids()))
    for segment_id in suite.referenced_segment_ids():
        assert segment_id in summary["Source segment IDs"]


def test_an_inference_reason_is_exported_with_its_reference(
    db_session: Session,
) -> None:
    """An inferred ref's reason is the audit of the conclusion; it ships too."""
    from tests.testgen_fixtures import inferred

    seeded = seed_approved(db_session)
    payload = valid_suite_payload(seeded)
    payload["qa"][0]["source_refs"] = [
        inferred(seeded.seg(2), "the lockout window follows from the stated rule")
    ]

    sheet = workbook_of(TestSuite.model_validate(payload))[QA_SHEET]
    rendered = column(sheet, "Source Segments")[0]

    assert "inferred" in rendered
    assert "the lockout window follows from the stated rule" in rendered


def test_the_summary_names_the_approval_it_came_from(suite: TestSuite) -> None:
    """Without it an exported workbook is an orphan."""
    summary = dict(rows_of(workbook_of(suite)[SUMMARY_SHEET]))

    assert summary["Project"] == "ShopSphere Auth"
    assert summary["Test suite version"] == "3"
    assert summary["Approved flow version"] == "2"
    assert summary["Approved by"] == "human:qa-lead"
    assert summary["Approved at"].startswith("2026-10-09T11:30")
    assert summary["Approval comment"] == "Reviewed against the signed-off flow"
    assert summary["QA test cases"] == str(len(suite.qa))
    assert summary["Developer tests"] == str(len(suite.developer))


def test_padded_test_data_is_not_coerced_away(db_session: Session) -> None:
    """The M5.2 guarantee, carried to the last step.

    A case that enters "  Test@Example.com  " to exercise a trimming rule is
    worthless if the export strips the padding — and Excel strips eagerly
    unless the cell is explicitly text.
    """
    seeded = seed_approved(db_session)
    payload = valid_suite_payload(seeded)
    payload["qa"][0]["steps"] = [
        {
            "action": "Enter the email with surrounding spaces and uppercase",
            "test_data": "  Test@Example.com  ",
        },
        {"action": "Submit"},
    ]

    sheet = workbook_of(TestSuite.model_validate(payload))[QA_SHEET]

    assert "step 1:   Test@Example.com  " in column(sheet, "Test Data")[0]
    assert "[data:   Test@Example.com  ]" in column(sheet, "Steps")[0]


@pytest.mark.parametrize("value", ["=1+1", "0123", "+44 7700 900000", "-5", "@handle", "1/2"])
def test_values_excel_would_reinterpret_are_written_as_text(
    db_session: Session, value: str
) -> None:
    """Leading zeros, phone numbers, fractions and formula-looking values.

    A boundary value of `0123` silently becoming `123` would make the exported
    case test something the generator never meant. Formula-leading values are
    escaped the way Excel itself escapes them, so the text is preserved and
    nothing is evaluated on open.
    """
    seeded = seed_approved(db_session)
    payload = valid_suite_payload(seeded)
    payload["qa"][0]["steps"] = [
        {"action": "Enter the value", "test_data": value},
        {"action": "Submit"},
    ]

    sheet = workbook_of(TestSuite.model_validate(payload))[QA_SHEET]
    cell = sheet.cell(row=2, column=8)  # Test Data

    assert isinstance(cell.value, str), "never coerced to a number or a date"
    assert cell.number_format == "@"
    assert value in cell.value


def test_a_null_test_data_step_exports_without_inventing_a_value(
    db_session: Session,
) -> None:
    """A click needs no data, and the export must not imply that it does."""
    seeded = seed_approved(db_session)
    payload = valid_suite_payload(seeded)
    payload["qa"][0]["steps"] = [{"action": "Click Sign in"}]

    sheet = workbook_of(TestSuite.model_validate(payload))[QA_SHEET]

    # An empty cell reads back as `None`: openpyxl does not distinguish "" from
    # blank, which is exactly the right rendering for "this step needs no data".
    assert column(sheet, "Test Data")[0] is None
    assert column(sheet, "Steps")[0] == "1. Click Sign in"
    assert "[data:" not in column(sheet, "Steps")[0]


def test_the_export_is_deterministic(suite: TestSuite) -> None:
    """Same artifact, same bytes — so a test can assert on the workbook."""
    kwargs: dict[str, Any] = {
        "project_name": "ShopSphere",
        "suite_version_no": 1,
        "flow_version_no": 1,
        "approved_by": "human:qa",
        "approved_at": datetime(2026, 10, 9, tzinfo=UTC),
    }
    assert build_workbook(suite, **kwargs) == build_workbook(suite, **kwargs)


def test_a_qa_only_suite_exports_an_empty_developer_sheet(suite: TestSuite) -> None:
    """Defensive: the sheet exists with its header even with nothing to put in it.

    Approval refuses a one-sided suite, so this is unreachable through the
    endpoint — but a sheet that vanishes would be a worse failure than an empty
    one if it ever became reachable.
    """
    qa_only = TestSuite.model_validate(
        {"qa": [case.model_dump(mode="json") for case in suite.qa], "developer": []}
    )
    book = workbook_of(qa_only)

    assert book.sheetnames == [QA_SHEET, DEVELOPER_SHEET, SUMMARY_SHEET]
    assert rows_of(book[DEVELOPER_SHEET]) == []
    assert book[DEVELOPER_SHEET]["A1"].value == "Test ID"


@pytest.mark.parametrize(
    ("project_name", "expected"),
    [
        ("ShopSphere Auth", "shopsphere-auth-tests-v2.xlsx"),
        ("கடை சோதனை", "test-suite-tests-v2.xlsx"),
        ("Checkout / Payments!", "checkout-payments-tests-v2.xlsx"),
    ],
)
def test_the_filename_is_safe_for_a_content_disposition_header(
    project_name: str, expected: str
) -> None:
    """`Content-Disposition` is latin-1 only, and this pipeline expects Tamil.

    A non-ASCII project name degrades to a usable default rather than
    producing a header the client cannot parse.
    """
    assert export_filename(project_name=project_name, suite_version_no=2) == expected
    assert export_filename(project_name=project_name, suite_version_no=2).isascii()


def test_the_exporter_imports_no_database_provider_or_prompt() -> None:
    """Pure by construction, which is what makes it testable on an artifact."""
    from pathlib import Path

    import app.testgen.export as module

    body = Path(module.__file__).read_text(encoding="utf-8").split('"""', 2)[2]
    for forbidden in (
        "sqlalchemy",
        "Session",
        "fastapi",
        "generate_structured",
        "google",
        "anthropic",
        "openai",
    ):
        assert forbidden not in body, f"the exporter must not import {forbidden}"


# --- the endpoint ----------------------------------------------------------------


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
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def api_seeded(api_db: Session) -> Seeded:
    return seed_approved(api_db)


def api_generate(api_db: Session, seeded: Seeded) -> Any:
    return generate_suite(api_db, seeded)


def api_approve(api_db: Session, seeded: Seeded, *, version_no: int = 1) -> Any:
    return TestSuiteApprovalService().submit_approval(
        api_db,
        project_id=seeded.project_id,
        request=ApprovalRequest(
            version_no=version_no, action=ReviewAction.APPROVED, actor="human:qa-lead"
        ),
    )


def api_edit(api_db: Session, seeded: Seeded, payload: dict[str, Any], *, base: int) -> Any:
    return TestSuiteReviewService().submit_edit(
        api_db,
        project_id=seeded.project_id,
        request=TestSuiteEditRequest(
            test_suite=TestSuite.model_validate(payload), base_version_no=base
        ),
    )


def download(client: TestClient, project_id: uuid.UUID) -> Any:
    return client.get(f"{BASE}/{project_id}/tests/export")


def test_the_export_returns_a_downloadable_workbook(
    client: TestClient, api_db: Session, api_seeded: Seeded
) -> None:
    """The whole point: a file a browser saves, with the right type and name."""
    api_generate(api_db, api_seeded)
    api_approve(api_db, api_seeded)

    response = download(client, api_seeded.project_id)

    assert response.status_code == 200
    assert response.headers["content-type"] == MEDIA_TYPE
    disposition = response.headers["content-disposition"]
    assert disposition.startswith("attachment; ")
    assert disposition.endswith('-tests-v1.xlsx"')
    # It is a real workbook, not merely bytes with the right header.
    book = load_workbook(BytesIO(response.content))
    assert book.sheetnames == [QA_SHEET, DEVELOPER_SHEET, SUMMARY_SHEET]
    assert len(rows_of(book[QA_SHEET])) == EXPECTED_QA_COUNT
    assert len(rows_of(book[DEVELOPER_SHEET])) == 2


def test_the_export_is_blocked_until_something_is_approved(
    client: TestClient, api_db: Session, api_seeded: Seeded
) -> None:
    """A generated suite is not an approved suite, and the 404 says so."""
    api_generate(api_db, api_seeded)

    response = download(client, api_seeded.project_id)

    assert response.status_code == 404
    assert "no approved test suite" in response.json()["detail"]
    assert "approve a version before exporting" in response.json()["detail"]


def test_the_export_for_a_project_with_no_suite_is_404(
    client: TestClient, api_seeded: Seeded
) -> None:
    assert download(client, api_seeded.project_id).status_code == 404


def test_the_export_for_an_unknown_project_is_404(client: TestClient) -> None:
    response = download(client, uuid.uuid4())
    assert response.status_code == 404
    assert "does not exist" in response.json()["detail"]


def test_the_export_ships_the_approved_version_not_the_newest(
    client: TestClient, api_db: Session, api_seeded: Seeded
) -> None:
    """The headline requirement, end to end.

    v1 is approved; v2 is then saved with an unmistakable title and never
    approved. The download must still be v1 — exporting the newest artifact
    would ship tests nobody signed off.
    """
    api_generate(api_db, api_seeded)
    api_approve(api_db, api_seeded, version_no=1)

    payload = valid_suite_payload(api_seeded)
    payload["qa"][0]["title"] = "AN UNAPPROVED LATER EDIT"
    api_edit(api_db, api_seeded, payload, base=1)

    response = download(client, api_seeded.project_id)
    book = load_workbook(BytesIO(response.content))

    assert response.status_code == 200
    assert "AN UNAPPROVED LATER EDIT" not in column(book[QA_SHEET], "Title")
    summary = dict(rows_of(book[SUMMARY_SHEET]))
    assert summary["Test suite version"] == "1"
    assert 'filename="' in response.headers["content-disposition"]
    assert "-tests-v1.xlsx" in response.headers["content-disposition"]


def test_approving_the_newer_version_moves_the_export(
    client: TestClient, api_db: Session, api_seeded: Seeded
) -> None:
    """And once the edit *is* approved, that is what ships."""
    api_generate(api_db, api_seeded)
    api_approve(api_db, api_seeded, version_no=1)
    payload = valid_suite_payload(api_seeded)
    payload["qa"][0]["title"] = "the approved later edit"
    api_edit(api_db, api_seeded, payload, base=1)
    api_approve(api_db, api_seeded, version_no=2)

    book = load_workbook(BytesIO(download(client, api_seeded.project_id).content))

    assert "the approved later edit" in column(book[QA_SHEET], "Title")
    assert dict(rows_of(book[SUMMARY_SHEET]))["Test suite version"] == "2"


def test_the_export_does_not_commit(
    client: TestClient, api_db: Session, api_seeded: Seeded, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A read, so it writes nothing — not even an audit row."""
    api_generate(api_db, api_seeded)
    api_approve(api_db, api_seeded)

    committed: list[bool] = []
    monkeypatch.setattr(type(api_db), "commit", lambda self: committed.append(True))

    assert download(client, api_seeded.project_id).status_code == 200
    assert committed == []


def test_the_export_calls_no_provider(
    client: TestClient, api_db: Session, api_seeded: Seeded, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Observed: exporting cannot construct an LLM provider."""
    from app.llm import factory

    api_generate(api_db, api_seeded)
    api_approve(api_db, api_seeded)

    def explode(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("export must never construct an LLM provider")

    monkeypatch.setattr(factory, "get_provider", explode)

    assert download(client, api_seeded.project_id).status_code == 200


def test_the_approved_suite_endpoint_returns_the_artifact(
    client: TestClient, api_db: Session, api_seeded: Seeded
) -> None:
    """The JSON counterpart of the export, for a UI that renders the suite."""
    api_generate(api_db, api_seeded)
    api_approve(api_db, api_seeded)

    response = client.get(f"{BASE}/{api_seeded.project_id}/tests/approved")

    assert response.status_code == 200
    body = response.json()
    assert body["version_no"] == 1
    assert body["approval"]["actor"] == "human:qa-lead"
    assert body["flow_version_no"] == 1
    assert len(body["test_suite"]["qa"]) == EXPECTED_QA_COUNT
    assert len(body["test_suite"]["developer"]) == 2
    assert body["test_suite"]["qa"][0]["source_refs"], "traceability is in the payload"


def test_the_approved_suite_endpoint_is_404_before_approval(
    client: TestClient, api_db: Session, api_seeded: Seeded
) -> None:
    api_generate(api_db, api_seeded)
    response = client.get(f"{BASE}/{api_seeded.project_id}/tests/approved")
    assert response.status_code == 404


def test_the_export_is_registered_in_swagger_with_its_media_type() -> None:
    """Discoverable, and declared as a binary download rather than JSON."""
    spec = create_app().openapi()
    operation = spec["paths"]["/api/v1/projects/{project_id}/tests/export"]["get"]

    assert operation["tags"] == ["test-review"]
    assert MEDIA_TYPE in operation["responses"]["200"]["content"]
    assert operation["responses"]["200"]["content"][MEDIA_TYPE]["schema"] == {
        "type": "string",
        "format": "binary",
    }
    assert any(tag["name"] == "test-review" for tag in spec["tags"])


def test_the_export_endpoint_delegates_to_the_approval_service(
    api_db: Session, api_seeded: Seeded
) -> None:
    """The router resolves nothing itself: one definition of "approved"."""
    api_generate(api_db, api_seeded)
    api_approve(api_db, api_seeded)

    calls: list[uuid.UUID] = []
    real = TestSuiteApprovalService()

    class Observed(TestSuiteApprovalService):
        __test__ = False

        def approved_suite(
            self, session: Session, *, project_id: uuid.UUID, require_live_flow: bool = False
        ) -> Any:
            calls.append(project_id)
            assert require_live_flow, "an export requires a live flow approval (R-20)"
            return real.approved_suite(
                session, project_id=project_id, require_live_flow=require_live_flow
            )

    app = create_app()
    app.dependency_overrides[get_db] = lambda: api_db
    app.dependency_overrides[get_test_approval_service] = Observed
    with TestClient(app) as test_client:
        assert download(test_client, api_seeded.project_id).status_code == 200

    assert calls == [api_seeded.project_id]


def test_the_service_raises_rather_than_exporting_an_unapproved_suite(db_session: Session) -> None:
    """The guarantee the endpoint rests on, asserted at the service."""
    seeded = seed_approved(db_session)
    generate_suite(db_session, seeded)

    with pytest.raises(NotFoundError, match="no approved test suite"):
        TestSuiteApprovalService().approved_suite(db_session, project_id=seeded.project_id)
