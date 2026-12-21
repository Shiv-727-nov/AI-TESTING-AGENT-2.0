import json
import re
import unicodedata
from pathlib import Path

import pytest

from app.core.errors import AdapterError
from app.ingestion import RawInput
from app.ingestion.adapters import (
    DocxAdapter,
    JSONAdapter,
    MarkdownAdapter,
    PasteAdapter,
    PDFAdapter,
    TranscriptAdapter,
    TxtAdapter,
)
from app.ingestion.base import TextBlock
from app.ingestion.segmentation import MAX_ATOMIC_CHARS, MAX_SEGMENT_CHARS, SegmentDraft
from app.ingestion.service import IngestionService
from app.schemas.enums import SourceType
from tests.ingestion_fixtures import make_docx_bytes, make_pdf_bytes

TXT = (
    "The login screen collects an email address and a password.\n"
    "The password must be at least eight characters.\n"
    "\n"
    "After a successful sign in the dashboard is displayed.\n"
)


# --- TXT ---------------------------------------------------------------------


def test_txt_ingestion() -> None:
    doc = TxtAdapter().normalize(RawInput(name="spec.txt", content=TXT.encode()))

    assert doc.source_type is SourceType.TEXT
    assert doc.filename == "spec.txt"
    assert len(doc.blocks) == 2
    assert doc.blocks[0].text.startswith("The login screen collects")
    # Wrapped lines inside a paragraph are joined back into one line.
    assert "\n" not in doc.blocks[0].text
    assert doc.metadata["adapter"] == "txt" and doc.metadata["encoding"] == "utf-8"


def test_txt_preserves_unicode_and_normalizes_form() -> None:
    decomposed = "Café pricing — naïve 日本語 text."
    doc = TxtAdapter().normalize(RawInput(name="u.txt", content=decomposed))

    text = doc.blocks[0].text
    assert "日本語" in text and "—" in text
    assert text == unicodedata.normalize("NFC", text)
    assert "Café" in text


def test_txt_decodes_legacy_encoding() -> None:
    doc = TxtAdapter().normalize(
        RawInput(name="legacy.txt", content="Café costs £5.".encode("cp1252"))
    )
    assert "Café costs £5." in doc.blocks[0].text
    assert doc.metadata["encoding"] == "cp1252"


def test_binary_content_is_rejected_by_text_adapter() -> None:
    with pytest.raises(AdapterError, match="binary data"):
        TxtAdapter().normalize(RawInput(name="x.txt", content=b"\x00\x01\x02binary"))


def test_text_with_nothing_in_it_is_refused_by_the_adapter() -> None:
    """Every adapter refuses its own empty input, at its own boundary.

    This used to return a document with no blocks, and the failure surfaced one
    layer later as `segmentation_error: input produced no usable text segments`
    — which reads as a problem inside the pipeline rather than as "there was
    nothing to ingest". `pdf`, `docx` and `json` all already said so
    themselves; the text adapters now do too.
    """
    with pytest.raises(AdapterError, match="contains no text"):
        TxtAdapter().normalize(RawInput(name="empty.txt", content="   \n\n  "))


# --- Markdown ----------------------------------------------------------------

MARKDOWN = """# Login

The user signs in with an email address and password.

## Validation

Passwords must be at least eight characters long.

```python
assert validate("x") is False
```
"""


def test_markdown_ingestion_keeps_heading_context() -> None:
    doc = MarkdownAdapter().normalize(RawInput(name="spec.md", content=MARKDOWN))

    assert doc.source_type is SourceType.MARKDOWN
    prose = [b for b in doc.blocks if b.metadata.get("block_type") == "paragraph"]
    assert prose[0].metadata["heading"] == "Login"
    assert prose[1].metadata["heading"] == "Validation"
    assert prose[1].metadata["heading_level"] == 2

    headings = [b for b in doc.blocks if b.metadata.get("block_type") == "heading"]
    assert [h.text for h in headings] == ["Login", "Validation"]


def test_markdown_code_fence_is_atomic() -> None:
    doc = MarkdownAdapter().normalize(RawInput(name="spec.md", content=MARKDOWN))
    code = [b for b in doc.blocks if b.metadata.get("block_type") == "code"]
    assert len(code) == 1
    assert code[0].atomic is True
    assert 'assert validate("x") is False' in code[0].text


# --- pasted text -------------------------------------------------------------


def test_pasted_text_ingestion() -> None:
    doc = PasteAdapter().normalize(RawInput.from_text("Users can reset their password by email."))

    assert doc.source_type is SourceType.TEXT
    assert doc.filename == "pasted-text.txt"
    assert doc.metadata["origin"] == "paste"
    assert doc.blocks[0].text == "Users can reset their password by email."


def test_paste_adapter_declines_non_text_declarations() -> None:
    assert PasteAdapter().can_handle(RawInput.from_text("x")) is True
    assert (
        PasteAdapter().can_handle(
            RawInput(name="a.pdf", content=b"%PDF-1.4", declared_type=SourceType.PDF)
        )
        is False
    )


# --- transcript --------------------------------------------------------------

TRANSCRIPT = """[00:00:05] Alice: I open the login page.
[00:00:12.500] Bob: Then you enter the email address.
Alice: And the password.
The recording ends here.
"""


def test_transcript_ingestion_parses_timings_and_speakers() -> None:
    doc = TranscriptAdapter().normalize(RawInput(name="session.transcript", content=TRANSCRIPT))

    assert doc.source_type is SourceType.TRANSCRIPT
    assert [b.text for b in doc.blocks] == [
        "I open the login page.",
        "Then you enter the email address.",
        "And the password.",
        "The recording ends here.",
    ]
    assert doc.blocks[0].start_time == 5.0
    assert doc.blocks[1].start_time == 12.5
    # An utterance ends where the next timed one starts.
    assert doc.blocks[0].end_time == 12.5
    assert doc.blocks[1].end_time is None
    assert doc.blocks[2].metadata["speaker"] == "Alice"
    assert doc.blocks[3].start_time is None
    assert doc.metadata["speakers"] == ["Alice", "Bob"]
    assert doc.metadata["timed_utterance_count"] == 2


def test_transcript_skips_webvtt_cue_lines() -> None:
    vtt = "WEBVTT\n\n1\n00:00:01.000 --> 00:00:04.000\nAlice: We start on the home page.\n"
    doc = TranscriptAdapter().normalize(RawInput(name="c.vtt", content=vtt))
    assert [b.text for b in doc.blocks] == ["We start on the home page."]


def test_a_webvtt_cue_range_times_the_utterance_it_introduces() -> None:
    """The cue carries no words, but it does carry the timing.

    `.vtt` and `.srt` are both advertised in `TRANSCRIPT_SUFFIXES`, and the
    timing is the one thing they carry that a plain transcript does not. The
    cue line used to be discarded whole, so every cue-formatted file reached
    `SourceSegment` with `start_time` null and lost that provenance before any
    flow could cite it.
    """
    vtt = (
        "WEBVTT\n\n"
        "1\n00:00:01.000 --> 00:00:04.000\nAlice: We start on the home page.\n\n"
        "2\n00:00:04.000 --> 00:00:09.500\nBob: Then we sign in.\n"
    )

    doc = TranscriptAdapter().normalize(RawInput(name="c.vtt", content=vtt))

    assert [b.text for b in doc.blocks] == [
        "We start on the home page.",
        "Then we sign in.",
    ]
    assert [b.start_time for b in doc.blocks] == [1.0, 4.0]
    # An utterance ends where the next timed one begins, as before.
    assert doc.blocks[0].end_time == 4.0
    assert doc.metadata["speakers"] == ["Alice", "Bob"]


def test_an_inline_timestamp_still_wins_over_the_cue_range() -> None:
    """The utterance's own stamp is more specific than the cue's."""
    vtt = "WEBVTT\n\n00:00:01.000 --> 00:00:09.000\n[00:00:07] Alice: Later than the cue.\n"

    doc = TranscriptAdapter().normalize(RawInput(name="c.vtt", content=vtt))

    assert [b.start_time for b in doc.blocks] == [7.0]


def test_a_webvtt_voice_tag_is_read_as_the_speaker() -> None:
    """`<v Ravi>` is WebVTT's own speaker form, and the same provenance."""
    vtt = "WEBVTT\n\n00:00:02.000 --> 00:00:05.000\n<v Ravi>The API returns a generic error.\n"

    doc = TranscriptAdapter().normalize(RawInput(name="c.vtt", content=vtt))

    assert [b.text for b in doc.blocks] == ["The API returns a generic error."]
    assert doc.blocks[0].metadata["speaker"] == "Ravi"
    assert doc.metadata["speakers"] == ["Ravi"]


def test_a_cue_range_with_no_following_text_times_nothing() -> None:
    """A trailing or orphaned cue must not stamp an unrelated later utterance."""
    vtt = (
        "WEBVTT\n\n"
        "00:00:01.000 --> 00:00:04.000\nAlice: Timed by its own cue.\n\n"
        "00:00:30.000 --> 00:00:33.000\n"
    )

    doc = TranscriptAdapter().normalize(RawInput(name="c.vtt", content=vtt))

    assert [b.text for b in doc.blocks] == ["Timed by its own cue."]
    assert [b.start_time for b in doc.blocks] == [1.0]


# --- PDF ---------------------------------------------------------------------


def test_pdf_extraction_preserves_page_numbers() -> None:
    pdf = make_pdf_bytes(
        [
            "The login screen collects an email address.",
            "The dashboard shows recent activity.",
        ]
    )
    doc = PDFAdapter().normalize(RawInput(name="spec.pdf", content=pdf))

    assert doc.source_type is SourceType.PDF
    assert doc.metadata["page_count"] == 2
    pages = {b.page for b in doc.blocks}
    assert pages == {1, 2}
    text_by_page = {b.page: b.text for b in doc.blocks}
    assert "login screen" in text_by_page[1]
    assert "dashboard" in text_by_page[2]
    assert all(b.metadata["page"] == b.page for b in doc.blocks)


def test_malformed_pdf_is_rejected() -> None:
    with pytest.raises(AdapterError) as exc:
        PDFAdapter().normalize(RawInput(name="broken.pdf", content=b"%PDF-1.4 not really a pdf"))
    assert exc.value.code == "adapter_error"
    assert "stack" not in exc.value.message.lower()


def test_pdf_without_extractable_text_is_rejected() -> None:
    with pytest.raises(AdapterError, match="no extractable text"):
        PDFAdapter().normalize(RawInput(name="scan.pdf", content=make_pdf_bytes([""])))


def test_pdf_adapter_requires_bytes() -> None:
    with pytest.raises(AdapterError, match="must be bytes"):
        PDFAdapter().normalize(RawInput(name="spec.pdf", content="not bytes"))


# --- DOCX --------------------------------------------------------------------


def test_docx_extraction() -> None:
    docx_bytes = make_docx_bytes(
        [("Login", "Heading 1"), "The user signs in with an email address.", ""],
        table_rows=[["Field", "Rule"], ["Email", "Must be valid"]],
    )
    doc = DocxAdapter().normalize(RawInput(name="spec.docx", content=docx_bytes))

    assert doc.source_type is SourceType.DOCX
    texts = [b.text for b in doc.blocks]
    assert "The user signs in with an email address." in texts
    assert "" not in texts, "empty paragraphs are dropped"

    heading = next(b for b in doc.blocks if b.metadata.get("block_type") == "heading")
    assert heading.text == "Login" and heading.atomic is True

    rows = [b for b in doc.blocks if b.metadata.get("block_type") == "table_row"]
    assert [r.text for r in rows] == ["Field | Rule", "Email | Must be valid"]
    assert doc.metadata["table_count"] == 1


def test_malformed_docx_is_rejected() -> None:
    with pytest.raises(AdapterError, match="not a DOCX"):
        DocxAdapter().normalize(RawInput(name="broken.docx", content=b"just text"))


def test_corrupt_zip_docx_is_rejected() -> None:
    with pytest.raises(AdapterError, match="could not read"):
        DocxAdapter().normalize(RawInput(name="broken.docx", content=b"PK\x03\x04garbage"))


# --- JSON --------------------------------------------------------------------


def test_json_envelope_ingestion() -> None:
    payload = {
        "source_type": "transcript",
        "metadata": {"meeting": "kickoff"},
        "segments": [
            {"text": "We open the login page.", "start_time": 5, "speaker": "Alice"},
            {"text": "The email field is required.", "page": 2, "source_type": "pdf"},
        ],
    }
    doc = JSONAdapter().normalize(RawInput(name="export.json", content=json.dumps(payload)))

    assert doc.source_type is SourceType.TRANSCRIPT
    assert doc.metadata["input_format"] == "json"
    assert doc.metadata["meeting"] == "kickoff"
    assert doc.blocks[0].start_time == 5.0
    assert doc.blocks[0].metadata["speaker"] == "Alice", "unknown fields are preserved"
    assert doc.blocks[1].page == 2
    assert doc.blocks[1].source_type is SourceType.PDF


def test_json_bare_list_of_strings() -> None:
    doc = JSONAdapter().normalize(
        RawInput(name="items.json", content=json.dumps(["First requirement.", "Second one."]))
    )
    assert [b.text for b in doc.blocks] == ["First requirement.", "Second one."]
    assert doc.source_type is SourceType.TEXT


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        ("{not json", "not valid JSON"),
        (json.dumps({"other": []}), "must contain one of"),
        (json.dumps({"segments": {}}), "must be a list"),
        (json.dumps([{"page": 1}]), "no 'text'"),
        (json.dumps([{"text": 42}]), "must be a string"),
        (json.dumps([{"text": "x", "source_type": "json"}]), "unknown source_type"),
        (json.dumps([{"text": "x", "page": "2"}]), "must be an integer"),
        (json.dumps([{"text": "x", "start_time": "5"}]), "must be a number"),
        (json.dumps([1, 2]), "must be an object or a string"),
        (json.dumps("just a string"), "must be an object or a list"),
        (json.dumps([{"text": "   "}]), "no usable text"),
    ],
)
def test_malformed_json_is_rejected(payload: str, match: str) -> None:
    with pytest.raises(AdapterError, match=match):
        JSONAdapter().normalize(RawInput(name="bad.json", content=payload))


# --- layering ----------------------------------------------------------------


def test_adapters_contain_no_database_code() -> None:
    adapter_dir = Path(__file__).resolve().parent.parent / "app" / "ingestion" / "adapters"
    for module in sorted(adapter_dir.glob("*.py")):
        source = module.read_text(encoding="utf-8")
        assert "sqlalchemy" not in source, f"{module.name} must not import SQLAlchemy"
        assert "app.models" not in source, f"{module.name} must not import ORM models"
        assert "Session" not in source, f"{module.name} must not use a DB session"


# --- Markdown lists -----------------------------------------------------------
#
# A list item is one claim and its marker is part of it. Before these tests,
# items were collapsed into prose and handed to the sentence splitter, which
# reads "3. " as a sentence boundary: an ordered list came back as
# "1. Open ... 2. Enter the email 3." followed by "Enter the password ...",
# severing item 3 from its number. Items are now atomic blocks.

MD_ORDERED = """\
## Steps

1. Open the login screen
2. Enter the email address
3. Enter the password
4. Click the Login button
"""

MD_UNORDERED = """\
## Rules

- Email must be a valid address
- Password must be at least 8 characters
- Both fields are required
"""


def md_segments(source: str) -> list[SegmentDraft]:
    """Real adapter output, really segmented — where the defect appeared."""
    return IngestionService().preview(RawInput(name="spec.md", content=source))


def md_blocks(source: str) -> list[TextBlock]:
    return MarkdownAdapter().normalize(RawInput(name="spec.md", content=source)).blocks


def list_items(source: str) -> list[SegmentDraft]:
    return [s for s in md_segments(source) if s.metadata.get("block_type") == "list_item"]


# 1. ordered lists


def test_ordered_list_items_keep_their_numbers() -> None:
    items = list_items(MD_ORDERED)
    assert [item.text for item in items] == [
        "1. Open the login screen",
        "2. Enter the email address",
        "3. Enter the password",
        "4. Click the Login button",
    ]


def test_no_segment_ends_with_a_bare_numeric_marker() -> None:
    """The exact corruption: a segment ending on "3." with its text elsewhere."""
    for segment in md_segments(MD_ORDERED):
        assert not re.search(r"\b\d{1,9}[.)]\s*$", segment.text), (
            f"segment ends on a bare marker: {segment.text!r}"
        )


def test_an_ordered_marker_is_not_a_sentence_boundary() -> None:
    """One item per segment, so the splitter never sees the marker at all."""
    items = list_items(MD_ORDERED)
    assert len(items) == 4
    for item in items:
        assert item.metadata["list_type"] == "ordered"
        assert re.match(r"^\d{1,9}[.)] \S", item.text)


@pytest.mark.parametrize("marker", ["1.", "1)"])
def test_both_ordered_marker_styles_are_recognised(marker: str) -> None:
    items = list_items(f"{marker} Open the login screen\n")
    assert len(items) == 1
    assert items[0].metadata["marker"] == marker


# 2. unordered lists


def test_unordered_list_items_keep_their_bullets() -> None:
    items = list_items(MD_UNORDERED)
    assert [item.text for item in items] == [
        "- Email must be a valid address",
        "- Password must be at least 8 characters",
        "- Both fields are required",
    ]


def test_no_segment_is_or_ends_with_a_standalone_bullet() -> None:
    for segment in md_segments(MD_UNORDERED):
        assert segment.text.strip() not in {"-", "*", "+"}
        assert not re.search(r"\s[-*+]\s*$", segment.text), (
            f"segment ends on a dangling bullet: {segment.text!r}"
        )


@pytest.mark.parametrize("marker", ["-", "*", "+"])
def test_every_bullet_style_is_recognised(marker: str) -> None:
    items = list_items(f"{marker} Email must be a valid address\n")
    assert len(items) == 1
    assert items[0].metadata["marker"] == marker
    assert items[0].metadata["list_type"] == "unordered"


# 3. long items: kept whole, deterministically


def test_an_item_over_the_segment_maximum_is_not_split() -> None:
    """Atomic blocks are exempt from sentence and size splitting."""
    item = "- " + ("the email address must contain a valid address format " * 7).strip() + "."
    assert len(item) > MAX_SEGMENT_CHARS

    segments = md_segments(item)
    assert len(segments) == 1
    assert segments[0].text == item


def test_an_item_over_the_atomic_maximum_is_still_not_split() -> None:
    """A single line has no interior boundary, so it stays one claim."""
    item = "- " + ("x" * (MAX_ATOMIC_CHARS + 500))
    segments = md_segments(item)
    assert len(segments) == 1
    assert segments[0].text == item


def test_long_item_segmentation_is_deterministic() -> None:
    item = "- " + ("the password must contain an uppercase letter and a digit " * 8).strip() + "."
    first = [s.text for s in md_segments(item)]
    second = [s.text for s in md_segments(item)]
    assert first == second == [item]


def test_a_long_list_keeps_every_item_intact() -> None:
    lines = [f"{n}. The field number {n} is required and must be completed" for n in range(1, 13)]
    items = list_items("## Rules\n\n" + "\n".join(lines) + "\n")
    assert [item.text for item in items] == lines


# item structure and metadata


def test_items_are_atomic_blocks() -> None:
    items = [b for b in md_blocks(MD_ORDERED) if b.metadata.get("block_type") == "list_item"]
    assert len(items) == 4
    assert all(block.atomic for block in items)


def test_items_are_numbered_within_their_list() -> None:
    assert [i.metadata["item_index"] for i in list_items(MD_ORDERED)] == [0, 1, 2, 3]


def test_a_new_list_restarts_the_item_index() -> None:
    combined = MD_ORDERED + "\nSome prose between the lists.\n\n" + MD_UNORDERED
    assert [i.metadata["item_index"] for i in list_items(combined)] == [0, 1, 2, 3, 0, 1, 2]


def test_items_inherit_the_heading_they_sit_under() -> None:
    for item in list_items(MD_ORDERED):
        assert item.metadata["heading"] == "Steps"
        assert item.metadata["heading_level"] == 2


def test_a_wrapped_item_is_joined_into_one_line() -> None:
    source = "- The email address field is required\n  and must be a valid address\n- Second item\n"
    items = list_items(source)
    assert items[0].text == "- The email address field is required and must be a valid address"
    assert items[1].text == "- Second item"


def test_a_blank_line_between_items_does_not_end_the_list() -> None:
    """A loose list is still one list, so numbering keeps counting."""
    items = list_items("- First item here\n\n- Second item here\n\n- Third item here\n")
    assert [i.metadata["item_index"] for i in items] == [0, 1, 2]


def test_indentation_is_recorded_for_nested_items() -> None:
    items = list_items("- Parent item text\n  - Nested item text\n")
    assert [i.metadata["indent"] for i in items] == [0, 2]


# things that merely look like markers


@pytest.mark.parametrize(
    "source",
    [
        "---\n",
        "5.5 million users are registered on the platform today.\n",
        "The release shipped in 2024. It replaced the previous sign-in flow.\n",
    ],
    ids=["horizontal-rule", "decimal", "year"],
)
def test_non_markers_are_not_read_as_list_items(source: str) -> None:
    assert list_items(source) == []


# 4. regression: everything else about Markdown is unchanged


def test_headings_paragraphs_and_fences_are_unaffected_by_list_support() -> None:
    doc = MarkdownAdapter().normalize(RawInput(name="spec.md", content=MARKDOWN))
    kinds = [b.metadata.get("block_type") for b in doc.blocks]
    assert kinds == ["heading", "paragraph", "heading", "paragraph", "code"]
    assert "list_item" not in kinds


def test_a_list_does_not_disturb_surrounding_blocks() -> None:
    source = MARKDOWN + "\n## Rules\n\n- Email is required\n\nClosing prose about the dashboard.\n"
    kinds = [b.metadata.get("block_type") for b in md_blocks(source)]
    assert kinds == [
        "heading",
        "paragraph",
        "heading",
        "paragraph",
        "code",
        "heading",
        "list_item",
        "paragraph",
    ]
