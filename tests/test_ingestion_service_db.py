"""DB-backed ingestion tests.

These run against a separate `<database>_test` database and roll back after
every test, so the development database is never modified.
"""

import io
import json
import uuid

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.core.errors import AdapterError
from app.core.ids import parse_segment_id
from app.ingestion import IngestionService, RawInput
from app.models import Document, SourceSegment
from app.schemas.enums import SourceType
from tests.ingestion_fixtures import make_pdf_bytes

SPEC = (
    "The login screen collects an email address and a password from the user. "
    "The password must be at least eight characters long.\n\n"
    "After a successful sign in the dashboard is displayed with recent activity."
)


def segments_of(session: Session, document_id: uuid.UUID) -> list[SourceSegment]:
    return list(
        session.execute(
            sa.select(SourceSegment)
            .where(SourceSegment.document_id == document_id)
            .order_by(SourceSegment.ordinal)
        ).scalars()
    )


def test_text_ingestion_persists_document_and_segments(
    db_session: Session, project_id: uuid.UUID
) -> None:
    result = IngestionService().ingest(
        db_session,
        project_id=project_id,
        raw=RawInput(name="spec.txt", content=SPEC),
    )

    document = db_session.get(Document, result.document_id)
    assert document is not None
    assert document.project_id == project_id
    assert document.filename == "spec.txt"
    assert document.source_type.value == "text"
    assert document.metadata_["adapter"] == "txt"
    assert document.metadata_["segment_count"] == result.segment_count
    assert document.storage_path.startswith("inline://txt/")

    rows = segments_of(db_session, result.document_id)
    assert len(rows) == result.segment_count > 0
    assert [r.ordinal for r in rows] == list(range(len(rows)))
    assert [r.segment_id for r in rows] == result.segment_ids
    assert all(r.source_type.value == "text" for r in rows)
    assert "login screen" in rows[0].text


def test_segment_ids_are_canonical_and_match_ordinals(
    db_session: Session, project_id: uuid.UUID
) -> None:
    result = IngestionService().ingest(
        db_session, project_id=project_id, raw=RawInput(name="spec.txt", content=SPEC)
    )

    for row in segments_of(db_session, result.document_id):
        parsed = parse_segment_id(row.segment_id)
        assert parsed.ordinal == row.ordinal
        assert row.segment_id.startswith("seg_")
        assert len(row.segment_id) <= 64
    assert result.doc_short_id_length == 6


def test_two_documents_do_not_collide_on_segment_ids(
    db_session: Session, project_id: uuid.UUID
) -> None:
    service = IngestionService()
    first = service.ingest(
        db_session, project_id=project_id, raw=RawInput(name="a.txt", content=SPEC)
    )
    second = service.ingest(
        db_session, project_id=project_id, raw=RawInput(name="b.txt", content=SPEC)
    )

    assert first.document_id != second.document_id
    assert set(first.segment_ids).isdisjoint(second.segment_ids)
    total = db_session.execute(
        sa.select(sa.func.count()).select_from(SourceSegment.__table__)
    ).scalar()
    assert total == len(first.segment_ids) + len(second.segment_ids)


def test_shared_uuid_prefix_widens_the_short_id(db_session: Session, project_id: uuid.UUID) -> None:
    """Two documents whose UUIDs share the first 6 hex chars must not collide."""
    taken = uuid.UUID("abcdef00-0000-4000-8000-000000000001")
    twin = uuid.UUID("abcdef00-0000-4000-8000-000000000002")

    for document_id in (taken, twin):
        db_session.add(
            Document(
                id=document_id,
                project_id=project_id,
                filename=f"{document_id}.txt",
                source_type="text",
                storage_path="inline://seed",
                metadata_={},
            )
        )
    db_session.flush()
    db_session.add(
        SourceSegment(
            document_id=taken,
            segment_id="seg_abcdef_0000",
            text="Already ingested content for the first document.",
            source_type="text",
            ordinal=0,
            metadata_={},
        )
    )
    db_session.flush()

    result = IngestionService().ingest(
        db_session,
        project_id=project_id,
        raw=RawInput(name="twin.txt", content=SPEC),
        document_id=twin,
    )

    assert result.doc_short_id_length > 6
    assert all(not s.startswith("seg_abcdef_") for s in result.segment_ids)
    assert (
        parse_segment_id(result.segment_ids[0]).doc_short_id
        == twin.hex[: result.doc_short_id_length]
    )


def test_re_ingesting_replaces_previous_segments(
    db_session: Session, project_id: uuid.UUID
) -> None:
    service = IngestionService()
    first = service.ingest(
        db_session, project_id=project_id, raw=RawInput(name="spec.txt", content=SPEC)
    )

    second = service.ingest(
        db_session,
        project_id=project_id,
        raw=RawInput(name="spec-v2.txt", content="A single short replacement sentence."),
        document_id=first.document_id,
    )

    assert second.document_id == first.document_id
    rows = segments_of(db_session, first.document_id)
    assert [r.segment_id for r in rows] == second.segment_ids
    assert len(rows) == 1
    document = db_session.get(Document, first.document_id)
    assert document.filename == "spec-v2.txt"


def test_pdf_ingestion_persists_page_numbers(db_session: Session, project_id: uuid.UUID) -> None:
    pdf = make_pdf_bytes(
        ["The login screen collects an email address.", "The dashboard shows activity."]
    )
    result = IngestionService().ingest(
        db_session, project_id=project_id, raw=RawInput(name="spec.pdf", content=pdf)
    )

    rows = segments_of(db_session, result.document_id)
    assert {r.page for r in rows} == {1, 2}
    assert all(r.source_type.value == "pdf" for r in rows)
    assert db_session.get(Document, result.document_id).metadata_["page_count"] == 2


def test_transcript_ingestion_persists_timings(db_session: Session, project_id: uuid.UUID) -> None:
    transcript = (
        "[00:00:05] Alice: I open the login page and type my email address.\n"
        "[00:00:20] Bob: Then you press the sign in button to continue.\n"
    )
    result = IngestionService().ingest(
        db_session,
        project_id=project_id,
        raw=RawInput(name="call.transcript", content=transcript),
    )

    rows = segments_of(db_session, result.document_id)
    assert rows[0].start_time == 5.0 and rows[0].end_time == 20.0
    assert rows[0].metadata_["speaker"] == "Alice"
    assert all(r.source_type.value == "transcript" for r in rows)


def test_json_ingestion_persists_structured_metadata(
    db_session: Session, project_id: uuid.UUID
) -> None:
    payload = {
        "source_type": "pdf",
        "segments": [
            {
                "text": "The email field is required on the login screen.",
                "page": 3,
                "requirement_id": "REQ-1",
            }
        ],
    }
    result = IngestionService().ingest(
        db_session,
        project_id=project_id,
        raw=RawInput(name="export.json", content=json.dumps(payload)),
    )

    row = segments_of(db_session, result.document_id)[0]
    assert row.page == 3
    assert row.metadata_["requirement_id"] == "REQ-1"
    assert row.source_type.value == "pdf"
    document = db_session.get(Document, result.document_id)
    assert document.metadata_["input_format"] == "json"


def test_enum_values_are_stored_as_native_postgres_enums(
    db_session: Session, project_id: uuid.UUID
) -> None:
    result = IngestionService().ingest(
        db_session,
        project_id=project_id,
        raw=RawInput(
            name="notes.md", content="# Title\n\nSome prose about the login screen and its fields."
        ),
    )
    row = db_session.execute(
        sa.text(
            "SELECT source_type::text, pg_typeof(source_type)::text "
            "FROM source_segments WHERE document_id = :d LIMIT 1"
        ),
        {"d": result.document_id},
    ).one()
    assert row == ("markdown", "source_type")


def test_unsupported_input_writes_nothing(db_session: Session, project_id: uuid.UUID) -> None:
    before = db_session.execute(sa.select(sa.func.count()).select_from(Document.__table__)).scalar()

    with pytest.raises(AdapterError):
        IngestionService().ingest(
            db_session,
            project_id=project_id,
            raw=RawInput(name="sheet.xlsx", content=b"PK\x03\x04binary"),
        )

    after = db_session.execute(sa.select(sa.func.count()).select_from(Document.__table__)).scalar()
    assert after == before


def test_malformed_pdf_writes_nothing(db_session: Session, project_id: uuid.UUID) -> None:
    with pytest.raises(AdapterError):
        IngestionService().ingest(
            db_session,
            project_id=project_id,
            raw=RawInput(name="broken.pdf", content=b"%PDF-1.4 broken"),
        )
    assert segments_of(db_session, uuid.uuid4()) == []
    assert (
        db_session.execute(sa.select(sa.func.count()).select_from(Document.__table__)).scalar() == 0
    )


def test_unknown_document_id_is_rejected(db_session: Session, project_id: uuid.UUID) -> None:
    with pytest.raises(ValueError, match="does not exist"):
        IngestionService().ingest(
            db_session,
            project_id=project_id,
            raw=RawInput(name="a.txt", content=SPEC),
            document_id=uuid.uuid4(),
        )


def test_preview_does_not_touch_the_database(db_session: Session, project_id: uuid.UUID) -> None:
    drafts = IngestionService().preview(RawInput(name="spec.txt", content=SPEC))
    assert [d.ordinal for d in drafts] == list(range(len(drafts)))
    assert drafts[0].source_type is SourceType.TEXT
    assert (
        db_session.execute(sa.select(sa.func.count()).select_from(Document.__table__)).scalar() == 0
    )


# --- CSV, XLSX and HTML: the formats that had no adapter -------------------------
#
# Persistence is where the point of these adapters has to hold: a row's values
# must still be joined to the headers that name them once the block has become a
# `source_segments` row with a canonical `seg_*` ID, because that row is what
# flow reconstruction cites and what evidence resolves back to.


def test_csv_ingestion_persists_one_row_per_segment(
    db_session: Session, project_id: uuid.UUID
) -> None:
    csv_text = (
        "Field,Required,Max length\n"
        "Email,Yes,254\n"
        "Password,Yes,72\n"
    )
    result = IngestionService().ingest(
        db_session, project_id=project_id, raw=RawInput(name="fields.csv", content=csv_text)
    )

    document = db_session.get(Document, result.document_id)
    assert document.source_type.value == "csv"
    assert document.metadata_["adapter"] == "csv"
    assert document.metadata_["columns"] == ["Field", "Required", "Max length"]

    rows = segments_of(db_session, result.document_id)
    assert all(r.source_type.value == "csv" for r in rows)
    # Header block plus one per data row, each kept whole.
    assert [r.metadata_["block_type"] for r in rows] == [
        "table_header",
        "table_row",
        "table_row",
    ]
    assert rows[1].text == "Field: Email | Required: Yes | Max length: 254"
    assert rows[1].metadata_["row_number"] == 1


def test_xlsx_ingestion_persists_the_sheet_a_row_came_from(
    db_session: Session, project_id: uuid.UUID
) -> None:
    from openpyxl import Workbook

    book = Workbook()
    book.remove(book.active)
    fields = book.create_sheet("Fields")
    fields.append(["Field", "Required"])
    fields.append(["Email", "Yes"])
    rules = book.create_sheet("Rules")
    rules.append(["Rule", "Detail"])
    rules.append(["BR-01", "Orders over 500 ship free"])
    buffer = io.BytesIO()
    book.save(buffer)

    result = IngestionService().ingest(
        db_session, project_id=project_id, raw=RawInput(name="spec.xlsx", content=buffer.getvalue())
    )

    document = db_session.get(Document, result.document_id)
    assert document.source_type.value == "xlsx"
    assert document.metadata_["sheet_count"] == 2

    rows = [
        r
        for r in segments_of(db_session, result.document_id)
        if r.metadata_.get("block_type") == "table_row"
    ]
    assert [(r.metadata_["sheet"], r.text) for r in rows] == [
        ("Fields", "Field: Email | Required: Yes"),
        ("Rules", "Rule: BR-01 | Detail: Orders over 500 ship free"),
    ]


def test_html_ingestion_persists_form_fields_with_their_attributes(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """The attributes are what make an HTML spec worth ingesting, so they have
    to survive into the row a generated test will cite."""
    page = (
        "<html><head><title>Sign in</title></head><body>"
        "<h1>Sign in</h1>"
        '<form><label for="email">Email address</label>'
        '<input id="email" name="email" type="email" required maxlength="254">'
        "</form></body></html>"
    )
    result = IngestionService().ingest(
        db_session, project_id=project_id, raw=RawInput(name="signin.html", content=page)
    )

    document = db_session.get(Document, result.document_id)
    assert document.source_type.value == "html"
    assert document.metadata_["adapter"] == "html"
    assert document.metadata_["title"] == "Sign in"

    fields = [
        r
        for r in segments_of(db_session, result.document_id)
        if r.metadata_.get("block_type") == "form_field"
    ]
    assert len(fields) == 1
    assert "label: Email address" in fields[0].text
    assert "required: true" in fields[0].text
    assert fields[0].metadata_["attributes"]["maxlength"] == "254"
    assert isinstance(fields[0].metadata_["line_number"], int)


@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("fields.csv", "A,B\n1,2\n"),
        ("page.html", "<html><body><h1>Heading</h1><p>Some prose here.</p></body></html>"),
    ],
)
def test_new_text_formats_get_canonical_segment_ids(
    db_session: Session, project_id: uuid.UUID, name: str, content: str
) -> None:
    """The traceability anchor: every segment addressable as `seg_<doc>_<ordinal>`."""
    result = IngestionService().ingest(
        db_session, project_id=project_id, raw=RawInput(name=name, content=content)
    )

    rows = segments_of(db_session, result.document_id)
    assert rows
    for row in rows:
        parsed = parse_segment_id(row.segment_id)
        assert parsed.ordinal == row.ordinal
        assert str(result.document_id).startswith(parsed.doc_short_id)
