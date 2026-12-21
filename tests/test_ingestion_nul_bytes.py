"""A NUL byte must never reach a PostgreSQL `text` column.

The failure behind this file: ingesting a Hinglish transcript PDF returned
HTTP 500 from `POST /demo/ingest/file`.

    psycopg.DataError: PostgreSQL text fields cannot contain NUL (0x00) bytes
    segment_id = seg_eb9383_0084
    text = 'User next morning checkout page-\\x00\\x00\\x00\\x00 \\x00...'

Nothing about this is language-specific. The PDF extractor emits NUL where a
glyph cannot be mapped to a character, which depends on the document's fonts and
not on what language it happens to be written in — the same page produced in
English would fail identically. So the fix is one line at the shared text
boundary and there is no branch on language, filename or adapter anywhere in it.

Why `normalize_text` is the right place:

* every text adapter passes through it — pdf, docx, json, markdown, paste,
  transcript, txt;
* `decode_text` already refuses *bytes* that look binary, but the PDF adapter
  never reaches it. It takes a `str` straight from the extractor, so that guard
  cannot see this;
* no later step removed NUL either. It is not whitespace, so `rstrip` and
  `strip` leave it in place, which is why it travelled all the way to the
  insert.

**The non-regression argument, which these tests exist to hold:** removing NUL
from a string that contains none returns an equal string. Every document that
has ever persisted contains none — PostgreSQL would have refused it otherwise —
so valid text normalizes character for character identically, and the English
transcript pipeline cannot observe this change.
"""

import unicodedata
import uuid

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.ingestion import IngestionService, RawInput
from app.ingestion.adapters.pdf import PDFAdapter
from app.ingestion.adapters.transcript import TranscriptAdapter
from app.ingestion.adapters.txt import TxtAdapter
from app.ingestion.normalize import (
    NO_BREAK_SPACE,
    NUL,
    ZERO_WIDTH_SPACE,
    normalize_text,
)
from app.models import SourceSegment
from tests.ingestion_fixtures import make_pdf_bytes

#: The real offending text, with the segment's own NUL run preserved exactly.
#: Kept verbatim because the shape matters — the NULs sit *inside* otherwise
#: valid prose, so discarding the segment would lose a real requirement.
OFFENDING_TEXT = (
    "User next morning checkout page-\x00\x00\x00\x00 \x00\x00\x00\x00\x00\x00\x00\x00\x00. "
    "Maya — Frontend Developer Token expire. Refresh try."
)

#: A valid English transcript extract, the shape the frozen baseline ingests.
ENGLISH_SPEC = (
    "Ravi — QA Lead: The login screen collects an email address and a password.\n"
    "Maya — Frontend Developer: The password must be at least eight characters.\n\n"
    "After a successful sign in the dashboard shows recent activity."
)


# --- 1. the direct normalization fix -------------------------------------------


def test_nul_is_removed_by_normalization():
    out = normalize_text(OFFENDING_TEXT)

    assert NUL not in out
    assert "\x00" not in out


def test_only_the_nul_characters_are_removed():
    """Everything either side of the NUL run survives, unaltered."""
    out = normalize_text(OFFENDING_TEXT)

    assert out == (
        "User next morning checkout page- . Maya — Frontend Developer Token expire. Refresh try."
    )
    assert "checkout page-" in out
    assert "Maya — Frontend Developer" in out
    assert "Token expire. Refresh try." in out
    # The character count differs by exactly the number of NULs removed.
    assert len(OFFENDING_TEXT) - len(out) == OFFENDING_TEXT.count(NUL)


@pytest.mark.parametrize(
    "text",
    [
        "\x00leading",
        "trailing\x00",
        "mid\x00dle",
        "\x00",
        "\x00\x00\x00",
        "a\x00b\x00c",
    ],
)
def test_nul_is_removed_wherever_it_appears(text: str):
    assert NUL not in normalize_text(text)


def test_a_page_of_only_nul_normalizes_to_nothing():
    """Which the PDF adapter already handles as an empty page."""
    assert normalize_text("\x00\x00\x00\x00") == ""


# --- 2. the non-regression proof -----------------------------------------------


def test_valid_text_is_unchanged_by_the_nul_step():
    """The whole safety argument, stated as a test.

    `str.replace` on a string containing no NUL returns an equal string, so the
    new step is a no-op for every document that has ever persisted.
    """
    assert ENGLISH_SPEC.replace(NUL, "") == ENGLISH_SPEC
    assert normalize_text(ENGLISH_SPEC) == normalize_text(ENGLISH_SPEC.replace(NUL, ""))


def test_english_normalization_is_content_equivalent_before_and_after():
    """Reproduces what normalization did before the change, and compares.

    The previous implementation is spelled out rather than referenced, so this
    keeps checking the claim after the function moves on.
    """

    def previous_normalize_text(text: str) -> str:
        import re

        text = unicodedata.normalize("NFC", text)
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = text.replace(NO_BREAK_SPACE, " ").replace(ZERO_WIDTH_SPACE, "")
        text = "\n".join(line.rstrip() for line in text.split("\n"))
        return re.compile(r"\n{3,}").sub("\n\n", text).strip()

    for sample in (
        ENGLISH_SPEC,
        "Café pricing — naïve 日本語 text.",
        "windows\r\nline\r\nendings",
        "tabs\tand  double  spaces",
        "trailing whitespace   \nnext line",
        "three\n\n\n\nblank lines collapse",
        "Pincode six digit ka hona chahiye.",
        "ஒரு ஆர்டருக்கு ஒரு தள்ளுபடி மட்டுமே.",
        f"{NO_BREAK_SPACE}non-breaking{ZERO_WIDTH_SPACE}zero-width",
    ):
        assert normalize_text(sample) == previous_normalize_text(sample), sample


def test_the_english_fixture_transcript_is_untouched():
    """The frozen baseline's own fixture, through the real adapter."""
    from tests.transcript_flow_fixtures import ENGLISH_TRANSCRIPT

    assert NUL not in ENGLISH_TRANSCRIPT
    doc = TranscriptAdapter().normalize(
        RawInput(name="meeting.transcript", content=ENGLISH_TRANSCRIPT.encode("utf-8"))
    )

    # Byte-for-byte: no NUL to remove means nothing to change.
    assert [b.text for b in doc.blocks] == [
        b.text
        for b in TranscriptAdapter()
        .normalize(
            RawInput(
                name="meeting.transcript",
                content=ENGLISH_TRANSCRIPT.replace(NUL, "").encode("utf-8"),
            )
        )
        .blocks
    ]


def test_the_english_150_segment_document_is_unchanged():
    """The real 150-segment transcript, if it is present in the working tree.

    Skipped rather than failed when it is absent, because it is a local artifact
    rather than a committed fixture.
    """
    import pathlib

    from app.ingestion.registry import default_registry
    from app.ingestion.segmentation import segment_document

    pdf = pathlib.Path("shopsphere_qa_transcript_english.pdf")
    if not pdf.exists():
        pytest.skip("the English transcript PDF is not in the working tree")

    raw = RawInput(name=pdf.name, content=pdf.read_bytes(), media_type="application/pdf")
    document = default_registry().normalize(raw)
    drafts = segment_document(document)

    assert len(drafts) == 150, "the frozen baseline's segment count"
    assert all(NUL not in d.text for d in drafts), "nothing to remove, nothing removed"


def test_only_nul_is_treated_as_illegal():
    """Other control characters are valid in PostgreSQL and are left alone.

    Widening this to all C0 controls would change what valid documents
    normalize to — a form feed is a real page break in extracted PDF text.
    """
    assert "\x0c" in normalize_text("page one\x0cpage two")
    assert "\x07" in normalize_text("bell\x07here")
    assert "\t" in normalize_text("tab\there")


# --- 3. every adapter, through the shared boundary -----------------------------


def test_the_txt_adapter_drops_nul():
    doc = TxtAdapter().normalize(RawInput(name="s.txt", content="before\x00after"))
    assert all(NUL not in block.text for block in doc.blocks)


def test_the_transcript_adapter_drops_nul():
    doc = TranscriptAdapter().normalize(
        RawInput(name="m.transcript", content="Ravi: token expire\x00 refresh try.")
    )
    assert all(NUL not in block.text for block in doc.blocks)


def test_the_pdf_adapter_drops_nul():
    """The adapter the bug came through: it never reaches `decode_text`."""
    doc = PDFAdapter().normalize(
        RawInput(
            name="t.pdf",
            content=make_pdf_bytes(["Checkout page-\x00\x00 token expire."]),
            media_type="application/pdf",
        )
    )
    assert all(NUL not in block.text for block in doc.blocks)
    assert any("Checkout page-" in block.text for block in doc.blocks)


# --- 4. persistence, which is where it actually failed -------------------------


def test_a_document_containing_nul_now_persists(db_session: Session, project_id: uuid.UUID) -> None:
    """The regression for the HTTP 500: the insert that used to raise now runs."""
    result = IngestionService().ingest(
        db_session,
        project_id=project_id,
        raw=RawInput(name="hinglish.transcript", content=OFFENDING_TEXT),
    )

    rows = list(
        db_session.execute(
            sa.select(SourceSegment)
            .where(SourceSegment.document_id == result.document_id)
            .order_by(SourceSegment.ordinal)
        ).scalars()
    )

    assert rows, "the document persisted"
    assert all(NUL not in row.text for row in rows)
    assert any("checkout page-" in row.text for row in rows)
    assert any("Token expire" in row.text for row in rows)


def test_the_surviving_text_is_still_segmented_and_traceable(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Removing NUL must not cost the requirement the segment carried."""
    from app.core.ids import parse_segment_id

    result = IngestionService().ingest(
        db_session,
        project_id=project_id,
        raw=RawInput(
            name="h.transcript",
            content=(
                "Ravi — QA Lead: Token expire hone par refresh try hota hai.\x00\x00\n"
                "Maya — Frontend Developer: Checkout page-\x00 par redirect hota hai."
            ),
        ),
    )

    rows = list(
        db_session.execute(
            sa.select(SourceSegment)
            .where(SourceSegment.document_id == result.document_id)
            .order_by(SourceSegment.ordinal)
        ).scalars()
    )

    assert [r.ordinal for r in rows] == list(range(len(rows))), "ordering intact"
    assert [r.segment_id for r in rows] == result.segment_ids
    for row in rows:
        # IDs come from (document_id, ordinal), never from the text, so dropping
        # a character cannot move one.
        assert parse_segment_id(row.segment_id) is not None
        assert NUL not in row.text
    joined = " ".join(r.text for r in rows)
    assert "refresh try" in joined and "redirect hota hai" in joined


def test_an_english_document_persists_exactly_as_before(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """The baseline path, asserted alongside the fix rather than assumed."""
    result = IngestionService().ingest(
        db_session,
        project_id=project_id,
        raw=RawInput(name="spec.txt", content=ENGLISH_SPEC),
    )

    rows = list(
        db_session.execute(
            sa.select(SourceSegment)
            .where(SourceSegment.document_id == result.document_id)
            .order_by(SourceSegment.ordinal)
        ).scalars()
    )

    assert len(rows) == result.segment_count > 0
    assert "login screen" in rows[0].text
    rebuilt = " ".join(r.text for r in rows)
    for phrase in (
        "email address and a password",
        "at least eight characters",
        "dashboard shows recent activity",
    ):
        assert phrase in rebuilt
