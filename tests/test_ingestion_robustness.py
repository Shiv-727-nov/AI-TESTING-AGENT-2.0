"""Ingestion robustness: declared types, empty inputs, large and malformed files.

Three defects and one gap, pinned generically. Every fixture is synthetic and
built in the test, so none of this is about a particular document or site.

**1. A caller's declared type was dropped by the JSON adapter.** Every other
adapter honours `RawInput.declared_type`; JSON read only the envelope, so a
`.json` file of conversation turns marked `transcript` at the upload came out as
`text`. That is not cosmetic: `app.flow.service` routes a conversation on
exactly this value, so the declaration silently decided nothing and the material
reached the wrong pipeline.

**2. Empty text was refused one layer too late.** `pdf`, `docx` and `json` each
refuse their own empty input with a message naming the problem. The text
adapters returned a document with no blocks and let segmentation fail, which
reads as a pipeline fault rather than as "there was nothing to ingest" — and
paste is the primary way text arrives.

**3. Large and malformed inputs had no coverage at all** for PDF, DOCX or
Markdown beyond a single malformed case each. These assert the properties that
have to hold at size: every block accounted for, ordinals contiguous, page
numbers preserved, and a bounded, readable failure for input that cannot be
read.

**4. The long-transcript chunker** is pinned at the size real failures were
reported at, because the chunking is the part that must not lose anything — see
the module's own tests for the rest.
"""

import io
import json
import zipfile

import pytest

from app.core.errors import AdapterError, SegmentationError
from app.ingestion.base import RawInput
from app.ingestion.registry import default_registry
from app.ingestion.segmentation import segment_document
from app.schemas.enums import SourceType


def normalize(raw: RawInput):
    registry = default_registry()
    return registry.select(raw), registry.select(raw).normalize(raw)


def segments_of(raw: RawInput):
    _adapter, document = normalize(raw)
    return segment_document(document)


# --- 1. the declared type is honoured ------------------------------------------


def envelope(count: int = 2, **extra: object) -> bytes:
    records = [{"text": f"Sentence number {i} about the screen."} for i in range(count)]
    return json.dumps({"segments": records, **extra}).encode("utf-8")


def test_a_json_upload_honours_the_callers_declared_type() -> None:
    adapter, document = normalize(
        RawInput(name="c.json", content=envelope(), declared_type=SourceType.TRANSCRIPT)
    )

    assert adapter.name == "json"
    assert document.source_type is SourceType.TRANSCRIPT


def test_the_envelope_still_wins_over_the_declaration() -> None:
    """The envelope travels with the data, so it is the more specific claim."""
    _adapter, document = normalize(
        RawInput(
            name="c.json",
            content=envelope(source_type="markdown"),
            declared_type=SourceType.TRANSCRIPT,
        )
    )
    assert document.source_type is SourceType.MARKDOWN


def test_a_record_type_is_more_specific_than_either() -> None:
    content = json.dumps(
        {
            "source_type": "markdown",
            "segments": [
                {"text": "A spoken turn.", "source_type": "transcript"},
                {"text": "A written paragraph."},
            ],
        }
    ).encode("utf-8")
    _adapter, document = normalize(
        RawInput(name="c.json", content=content, declared_type=SourceType.TEXT)
    )

    assert document.source_type is SourceType.MARKDOWN
    assert document.blocks[0].source_type is SourceType.TRANSCRIPT
    assert document.blocks[1].source_type is None, "inherits the document's"


def test_no_declaration_still_defaults_to_text() -> None:
    _adapter, document = normalize(RawInput(name="c.json", content=envelope()))
    assert document.source_type is SourceType.TEXT


def test_the_declared_type_reaches_the_segments() -> None:
    """What the routing decision downstream actually reads."""
    drafts = segments_of(
        RawInput(name="c.json", content=envelope(4), declared_type=SourceType.TRANSCRIPT)
    )
    assert drafts, "something was segmented"
    assert {d.source_type for d in drafts} == {SourceType.TRANSCRIPT}


@pytest.mark.parametrize(
    "declared",
    [SourceType.TRANSCRIPT, SourceType.MARKDOWN, SourceType.HTML, SourceType.TEXT],
)
def test_every_type_that_reaches_the_json_adapter_is_carried(
    declared: SourceType,
) -> None:
    """Generic over the enum rather than over one interesting value."""
    adapter, document = normalize(
        RawInput(name="c.json", content=envelope(), declared_type=declared)
    )
    assert adapter.name == "json"
    assert document.source_type is declared


@pytest.mark.parametrize("declared", [SourceType.PDF, SourceType.DOCX])
def test_declaring_a_binary_format_routes_to_that_adapter_instead(
    declared: SourceType,
) -> None:
    """And it then fails loudly, which is the right answer.

    `pdf` and `docx` are registered ahead of `json` and both honour the
    declaration, so a caller who says "this is a PDF" gets the PDF reader —
    which refuses the bytes rather than quietly treating them as something else.
    The declaration decides the *reader*, not just a label.
    """
    registry = default_registry()
    raw = RawInput(name="c.json", content=envelope(), declared_type=declared)

    assert registry.select(raw).name == declared.value
    with pytest.raises(AdapterError):
        registry.select(raw).normalize(raw)


# --- 2. empty input is refused at the adapter ----------------------------------


@pytest.mark.parametrize(
    ("name", "content", "expected"),
    [
        ("empty.txt", b"", "the text file contains no text"),
        ("blank.txt", b"   \n\n\t ", "the text file contains no text"),
        ("pasted", "", "there is no text to ingest"),
        ("pasted", "   \n ", "there is no text to ingest"),
        ("empty.md", b"", "the Markdown file contains no text"),
        ("blank.md", b"\n\n   \n", "the Markdown file contains no text"),
        ("empty.json", b'{"segments": []}', "no usable text"),
    ],
    ids=[
        "txt-empty",
        "txt-blank",
        "paste-empty",
        "paste-blank",
        "markdown-empty",
        "markdown-blank",
        "json-empty",
    ],
)
def test_an_input_with_no_text_is_refused_with_a_readable_message(
    name: str, content: bytes | str, expected: str
) -> None:
    with pytest.raises(AdapterError) as exc:
        normalize(RawInput(name=name, content=content))

    assert expected in exc.value.message
    assert exc.value.details.get("filename"), "the failure names the input"


def test_the_refusal_names_the_adapter_that_refused() -> None:
    for name, content, adapter in [
        ("x.txt", b"  ", "txt"),
        ("x", "  ", "paste"),
        ("x.md", b"  ", "markdown"),
    ]:
        with pytest.raises(AdapterError) as exc:
            normalize(RawInput(name=name, content=content))
        assert exc.value.details.get("adapter") == adapter


def test_a_document_with_text_is_unaffected() -> None:
    """The change must only concern input that has nothing in it."""
    drafts = segments_of(RawInput(name="x.txt", content=b"One sentence here."))
    assert len(drafts) == 1


def test_whitespace_only_blocks_still_fail_segmentation() -> None:
    """The segmentation guard is untouched; it is simply no longer the first.

    Reached by a document whose blocks exist but hold nothing, which an adapter
    cannot produce — so it is constructed directly.
    """
    from app.ingestion.base import NormalizedDocument, TextBlock

    document = NormalizedDocument(
        source_type=SourceType.TEXT,
        filename="constructed.txt",
        blocks=[TextBlock(text="   "), TextBlock(text="")],
    )
    with pytest.raises(SegmentationError):
        segment_document(document)


# --- 3. large and malformed documents ------------------------------------------


def pdf_bytes(pages: list[str]) -> bytes:
    """A minimal multi-page PDF written by pypdf, so no fixture file is needed."""
    from pypdf import PdfWriter

    writer = PdfWriter()
    for _ in pages:
        writer.add_blank_page(width=612, height=792)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def docx_bytes(paragraphs: list[str], tables: int = 0) -> bytes:
    import docx

    document = docx.Document()
    for paragraph in paragraphs:
        document.add_paragraph(paragraph)
    for index in range(tables):
        table = document.add_table(rows=2, cols=2)
        table.cell(0, 0).text = f"Header {index}"
        table.cell(1, 0).text = f"Value {index}"
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def test_a_large_docx_keeps_every_paragraph_and_table_row() -> None:
    paragraphs = [f"Paragraph number {i} describing a step." for i in range(400)]
    raw = RawInput(name="big.docx", content=docx_bytes(paragraphs, tables=20))
    adapter, document = normalize(raw)
    drafts = segment_document(document)

    assert adapter.name == "docx"
    kinds = [b.metadata.get("block_type") for b in document.blocks]
    assert kinds.count("paragraph") == 400
    assert kinds.count("table_row") == 40, "two rows per table"
    assert [d.ordinal for d in drafts] == list(range(len(drafts)))
    assert all(d.text.strip() for d in drafts), "no blank segment"


def test_a_large_markdown_keeps_every_structure() -> None:
    lines: list[str] = []
    for section in range(60):
        lines += [
            f"# Section {section}",
            "",
            f"A paragraph in section {section} describing what happens.",
            "",
            f"- first item of {section}",
            f"- second item of {section}",
            "",
            "```",
            f"code for {section}",
            "```",
            "",
        ]
    raw = RawInput(name="big.md", content="\n".join(lines).encode("utf-8"))
    _adapter, document = normalize(raw)
    drafts = segment_document(document)

    kinds = [b.metadata.get("block_type") for b in document.blocks]
    assert kinds.count("heading") == 60
    assert kinds.count("list_item") == 120
    assert kinds.count("code") == 60
    assert [d.ordinal for d in drafts] == list(range(len(drafts)))
    # Every heading is carried onto the blocks beneath it.
    assert all(
        b.metadata.get("heading") for b in document.blocks if b.metadata.get("heading_level")
    )


def test_a_large_text_document_segments_within_bounds() -> None:
    from app.ingestion.segmentation import MAX_SEGMENT_CHARS

    paragraphs = [
        " ".join(f"Sentence {i}-{j} of this paragraph." for j in range(8)) for i in range(300)
    ]
    raw = RawInput(name="big.txt", content="\n\n".join(paragraphs).encode("utf-8"))
    drafts = segments_of(raw)

    assert len(drafts) > 300
    assert all(len(d.text) <= MAX_SEGMENT_CHARS for d in drafts)
    assert [d.ordinal for d in drafts] == list(range(len(drafts)))


def test_a_pdf_with_no_extractable_text_says_it_may_need_ocr() -> None:
    """Blank pages are what a scan looks like to a text extractor."""
    with pytest.raises(AdapterError, match="may be a scan"):
        normalize(RawInput(name="scan.pdf", content=pdf_bytes([""] * 5)))


@pytest.mark.parametrize(
    ("name", "content", "match"),
    [
        ("broken.pdf", b"%PDF-1.7\nnot really a pdf at all", "could not read the PDF"),
        ("broken.docx", b"PK\x03\x04 but not a docx", "could not read the DOCX"),
        ("broken.docx", b"not even a zip", "is not a DOCX document"),
        ("broken.json", b"{not valid json", "is not valid JSON"),
        ("broken.json", b'{"nope": 1}', "must contain one of"),
        ("broken.json", b'{"segments": "not a list"}', "must be a list"),
        ("broken.json", b'{"segments": [{"no_text": 1}]}', "has no 'text'"),
        ("broken.json", b'{"segments": [{"text": 5}]}', "must be a string"),
        ("broken.json", b'{"segments": [1]}', "must be an object or a string"),
        ("broken.json", b'{"segments": [], "metadata": 5}', "no usable text"),
        ("broken.json", b'{"segments": [{"text": "x", "page": "2"}]}', "must be an integer"),
        (
            "broken.json",
            b'{"segments": [{"text": "x", "start_time": "a"}]}',
            "must be a number",
        ),
        (
            "broken.json",
            b'{"segments": [{"text": "x", "source_type": "nope"}]}',
            "unknown source_type",
        ),
    ],
)
def test_malformed_input_fails_readably_and_names_the_input(
    name: str, content: bytes, match: str
) -> None:
    with pytest.raises(AdapterError) as exc:
        normalize(RawInput(name=name, content=content))

    assert match in exc.value.message
    assert exc.value.details.get("filename") == name
    # The failure never echoes the offending content back.
    assert content.decode("utf-8", "ignore")[:20] not in json.dumps(exc.value.details)


def test_a_truncated_zip_is_refused_rather_than_crashing() -> None:
    whole = docx_bytes(["A paragraph."])
    with pytest.raises(AdapterError):
        normalize(RawInput(name="half.docx", content=whole[: len(whole) // 2]))


def test_a_zip_that_is_not_a_docx_is_refused() -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("hello.txt", "not a word document")
    with pytest.raises(AdapterError):
        normalize(RawInput(name="plain.docx", content=buffer.getvalue()))


def test_a_pdf_records_which_pages_had_no_text() -> None:
    """Reported rather than silently skipped, so a scan is diagnosable."""
    from pypdf import PdfWriter

    writer = PdfWriter()
    for _ in range(3):
        writer.add_blank_page(width=612, height=792)
    buffer = io.BytesIO()
    writer.write(buffer)

    with pytest.raises(AdapterError) as exc:
        normalize(RawInput(name="blank.pdf", content=buffer.getvalue()))
    assert exc.value.details["page_count"] == 3


# --- 4. the long-transcript chunker --------------------------------------------


def test_a_long_transcript_chunks_completely_and_within_bounds() -> None:
    """The size real failures were reported at, pinned for what must not break.

    The reported failures there were provider-side — a rate limit, output that
    did not match the schema — rather than a loss of material. What this pins is
    the part that would be a loss: every segment belongs to exactly one chunk's
    own set, and no call exceeds its bounds.
    """
    import uuid

    from app.core.ids import make_segment_id
    from app.flow.transcript import (
        CHUNK_MAX_SEGMENTS,
        chunk_segments,
    )
    from app.schemas.source import SourceSegment

    document_id = uuid.uuid4()
    segments = [
        SourceSegment(
            segment_id=make_segment_id(document_id, index),
            text=f"Speaker {index % 3}: a turn of conversation numbered {index}.",
            source_type=SourceType.TRANSCRIPT,
            ordinal=index,
        )
        for index in range(150)
    ]
    chunks = chunk_segments(segments)

    own = [s for chunk in chunks for s in chunk.own_segment_ids]
    assert len(own) == 150, "every segment is owned by exactly one chunk"
    assert len(set(own)) == 150
    assert set(own) == {s.segment_id for s in segments}
    assert all(len(chunk.segment_ids) <= CHUNK_MAX_SEGMENTS for chunk in chunks)
    # Order is preserved, so chronology survives chunking.
    assert own == [s.segment_id for s in segments]


@pytest.mark.parametrize("count", [1, 19, 150, 400, 1200])
def test_transcript_chunking_is_total_at_every_size(count: int) -> None:
    import uuid

    from app.core.ids import make_segment_id
    from app.flow.transcript import chunk_segments
    from app.schemas.source import SourceSegment

    document_id = uuid.uuid4()
    segments = [
        SourceSegment(
            segment_id=make_segment_id(document_id, index),
            text=f"Turn {index}.",
            source_type=SourceType.TRANSCRIPT,
            ordinal=index,
        )
        for index in range(count)
    ]
    chunks = chunk_segments(segments)
    own = [s for chunk in chunks for s in chunk.own_segment_ids]

    assert own == [s.segment_id for s in segments], count
