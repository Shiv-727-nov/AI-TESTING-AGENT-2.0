"""The CSV, XLSX and HTML adapters.

Three formats that were `SourceType` values with no adapter, so a `.csv`
requirements table was taken by the pasted-text fallback and flattened into
prose. The property every test here turns on is the one that made them worth
writing separately: **a row's values stay joined to the headers that name
them**, through normalization *and* through segmentation.

Offline, deterministic, and no database: the adapters deal only in bytes and
text (`app.ingestion.base`), so every assertion is against a
`NormalizedDocument` or the `SegmentDraft`s it produces.
"""

from __future__ import annotations

import datetime as dt
import io

import pytest

from app.core.errors import AdapterError
from app.ingestion import RawInput
from app.ingestion.adapters import CSVAdapter, HTMLAdapter, XLSXAdapter
from app.ingestion.adapters.xlsx import UNEVALUATED
from app.ingestion.registry import default_registry
from app.ingestion.segmentation import MAX_ATOMIC_CHARS, segment_document
from app.schemas.enums import SourceType

# --- fixtures ------------------------------------------------------------------

FIELDS_CSV = (
    "Field,Required,Max length,Notes\n"
    'Email,Yes,254,"Must contain @, validated on blur"\n'
    "Password,Yes,72,Minimum 8 characters\n"
    "Phone,No,15,\n"
)


def make_xlsx(sheets: dict[str, list[list[object]]], *, hidden: str | None = None) -> bytes:
    """A workbook from `{sheet name: rows}`, written by openpyxl.

    Written rather than fixtured because openpyxl never computes a formula, so
    a workbook it writes is exactly the "formula with no cached result" case the
    adapter has to report rather than drop.
    """
    from openpyxl import Workbook

    book = Workbook()
    book.remove(book.active)
    for name, rows in sheets.items():
        sheet = book.create_sheet(name)
        for row in rows:
            sheet.append(row)
        if name == hidden:
            sheet.sheet_state = "hidden"
    buffer = io.BytesIO()
    book.save(buffer)
    return buffer.getvalue()


def blocks_of(document: object, block_type: str) -> list:
    return [b for b in document.blocks if b.metadata.get("block_type") == block_type]


# --- CSV -------------------------------------------------------------------------


def test_csv_rows_keep_their_headers() -> None:
    document = CSVAdapter().normalize(RawInput.from_text(FIELDS_CSV, name="fields.csv"))

    assert document.source_type is SourceType.CSV
    assert document.metadata["columns"] == ["Field", "Required", "Max length", "Notes"]

    rows = blocks_of(document, "table_row")
    assert len(rows) == 3
    assert rows[0].text == (
        "Field: Email | Required: Yes | Max length: 254 | "
        "Notes: Must contain @, validated on blur"
    )


def test_a_quoted_comma_does_not_split_a_cell() -> None:
    """The reason a CSV needs a parser and not a `split(",")`."""
    rows = blocks_of(
        CSVAdapter().normalize(RawInput.from_text(FIELDS_CSV, name="f.csv")), "table_row"
    )
    assert "Must contain @, validated on blur" in rows[0].text


def test_a_blank_cell_is_absent_rather_than_empty() -> None:
    """`Notes:` with nothing after it reads as a value; the absence does not."""
    rows = blocks_of(
        CSVAdapter().normalize(RawInput.from_text(FIELDS_CSV, name="f.csv")), "table_row"
    )
    phone = rows[2]
    assert phone.text == "Field: Phone | Required: No | Max length: 15"
    assert "Notes" not in phone.metadata["columns"]


def test_a_row_survives_segmentation_whole() -> None:
    """The property the atomic flag exists for.

    Without it the splitter breaks `"Max length: 254 | Notes: Must contain @, …"`
    at the sentence boundary it thinks it sees, and the value parts company with
    the column that names it.
    """
    document = CSVAdapter().normalize(RawInput.from_text(FIELDS_CSV, name="f.csv"))
    segments = segment_document(document)

    assert len(segments) == len(document.blocks), "one segment per row, none split"
    assert any("Field: Email | Required: Yes" in s.text for s in segments)


@pytest.mark.parametrize(
    ("sample", "expected"),
    [
        ("a,b,c\n1,2,3\n", ","),
        ("a;b;c\n1;2;3\n", ";"),
        ("a\tb\tc\n1\t2\t3\n", "\t"),
        ("a|b|c\n1|2|3\n", "|"),
    ],
)
def test_the_delimiter_is_sniffed(sample: str, expected: str) -> None:
    document = CSVAdapter().normalize(RawInput.from_text(sample, name="t.csv"))
    assert document.metadata["delimiter"] == expected


def test_a_tsv_falls_back_to_tab_when_sniffing_fails() -> None:
    """One column, so there is no delimiter to find: the extension decides."""
    document = CSVAdapter().normalize(RawInput.from_text("Header\nvalue\n", name="one.tsv"))
    assert document.metadata["delimiter"] == "\t"


def test_an_overlong_row_names_its_extra_fields() -> None:
    """An extra field is content; content with no name is still content."""
    document = CSVAdapter().normalize(
        RawInput.from_text("A,B\n1,2,3\n", name="wide.csv")
    )
    row = blocks_of(document, "table_row")[0]

    assert "column_3: 3" in row.text
    assert row.metadata["extra_columns"] == 1
    assert document.metadata["malformed_row_count"] == 1


def test_a_short_row_records_what_is_missing() -> None:
    document = CSVAdapter().normalize(
        RawInput.from_text("A,B,C\n1\n", name="short.csv")
    )
    row = blocks_of(document, "table_row")[0]

    assert row.text == "A: 1"
    assert row.metadata["missing_columns"] == ["B", "C"]


def test_csv_rows_carry_a_findable_position() -> None:
    document = CSVAdapter().normalize(RawInput.from_text(FIELDS_CSV, name="f.csv"))
    rows = blocks_of(document, "table_row")

    assert [b.metadata["row_number"] for b in rows] == [1, 2, 3]
    assert [b.metadata["line_number"] for b in rows] == [2, 3, 4]


def test_a_quoted_newline_keeps_the_row_number_honest() -> None:
    """`row_number` counts rows and `line_number` counts lines; they differ here."""
    document = CSVAdapter().normalize(
        RawInput.from_text('A,B\n"one\ntwo",3\nx,y\n', name="multiline.csv")
    )
    rows = blocks_of(document, "table_row")

    assert [b.metadata["row_number"] for b in rows] == [1, 2]
    assert rows[1].metadata["line_number"] == 4, "the second row starts on line 4"


def test_an_empty_csv_is_refused() -> None:
    with pytest.raises(AdapterError) as err:
        CSVAdapter().normalize(RawInput.from_text("   \n\n", name="empty.csv"))
    assert "empty" in str(err.value)


def test_a_header_with_no_data_is_refused() -> None:
    """A schema and no rows says nothing about the application."""
    with pytest.raises(AdapterError) as err:
        CSVAdapter().normalize(RawInput.from_text("A,B,C\n", name="headers.csv"))
    assert "no data" in str(err.value)


def test_the_row_limit_refuses_an_oversized_table(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAX_TABLE_ROWS", "3")
    from app.config import get_settings

    get_settings.cache_clear()
    try:
        with pytest.raises(AdapterError) as err:
            CSVAdapter().normalize(
                RawInput.from_text("A\n" + "".join(f"{n}\n" for n in range(10)), name="big.csv")
            )
        assert err.value.details["limit"] == 3
    finally:
        get_settings.cache_clear()


# --- XLSX ------------------------------------------------------------------------


def test_each_worksheet_is_announced_and_attributed() -> None:
    content = make_xlsx(
        {
            "Fields": [["Field", "Required"], ["Email", "Yes"]],
            "Rules": [["Rule", "Detail"], ["BR-01", "Free over 500"]],
        }
    )
    document = XLSXAdapter().normalize(RawInput(name="spec.xlsx", content=content))

    assert document.source_type is SourceType.XLSX
    assert document.metadata["sheet_count"] == 2
    assert [b.text for b in blocks_of(document, "heading")] == [
        "Worksheet: Fields",
        "Worksheet: Rules",
    ]
    assert {b.metadata["sheet"] for b in blocks_of(document, "table_row")} == {"Fields", "Rules"}


def test_a_row_number_is_the_sheet_s_own() -> None:
    """So a reviewer who opens the file finds the row where the evidence says."""
    content = make_xlsx({"S": [["A"], ["one"], ["two"]]})
    rows = blocks_of(XLSXAdapter().normalize(RawInput(name="s.xlsx", content=content)), "table_row")

    assert [b.metadata["row_number"] for b in rows] == [2, 3]


def test_an_uncomputed_formula_is_reported_rather_than_dropped() -> None:
    """The case that would otherwise lose a business rule silently.

    openpyxl writes no cached result, so the value pass sees nothing. Reporting
    the formula keeps the rule; reporting a number would invent one.
    """
    content = make_xlsx({"S": [["Rule", "Computed"], ["BR-01", "=B2*1.18"]]})
    rows = blocks_of(XLSXAdapter().normalize(RawInput(name="s.xlsx", content=content)), "table_row")

    assert f"Computed: =B2*1.18{UNEVALUATED}" in rows[0].text


@pytest.mark.parametrize(
    ("value", "rendered"),
    [
        (True, "TRUE"),
        (False, "FALSE"),
        (72.0, "72"),
        (72.5, "72.5"),
        (dt.date(2026, 3, 1), "2026-03-01"),
    ],
)
def test_cells_are_rendered_without_inventing_precision(value: object, rendered: str) -> None:
    """`72.0` is how Excel stores 72; `"Max length: 72.0"` states a precision
    the source never did, and `TRUE` is not `1`."""
    content = make_xlsx({"S": [["Header"], [value]]})
    rows = blocks_of(XLSXAdapter().normalize(RawInput(name="s.xlsx", content=content)), "table_row")

    assert rows[0].text == f"Header: {rendered}"


def test_a_hidden_sheet_is_read_and_marked() -> None:
    """Hidden is a view property; the content is still a requirement."""
    content = make_xlsx(
        {"Visible": [["A"], ["1"]], "Internal": [["B"], ["2"]]}, hidden="Internal"
    )
    document = XLSXAdapter().normalize(RawInput(name="s.xlsx", content=content))

    by_sheet = {s["sheet"]: s for s in document.metadata["sheets"]}
    assert by_sheet["Internal"]["hidden"] is True
    assert by_sheet["Visible"]["hidden"] is False


def test_an_empty_workbook_is_refused() -> None:
    with pytest.raises(AdapterError) as err:
        XLSXAdapter().normalize(RawInput(name="blank.xlsx", content=make_xlsx({"S": []})))
    assert "no populated cells" in str(err.value)


def test_the_legacy_xls_format_is_refused_by_name() -> None:
    """Rather than failing inside the zip reader with a confusing error."""
    with pytest.raises(AdapterError) as err:
        XLSXAdapter().normalize(RawInput(name="old.xls", content=b"\xd0\xcf\x11\xe0"))
    assert ".xls" in str(err.value)


def test_a_spreadsheet_given_as_text_is_refused() -> None:
    with pytest.raises(AdapterError):
        XLSXAdapter().normalize(RawInput.from_text("not a workbook", name="s.xlsx"))


def test_a_corrupt_workbook_is_an_adapter_error() -> None:
    with pytest.raises(AdapterError):
        XLSXAdapter().normalize(RawInput(name="bad.xlsx", content=b"PK\x03\x04 not really a zip"))


# --- HTML ------------------------------------------------------------------------

PAGE = """<!doctype html>
<html><head><title>Checkout Requirements</title>
<style>.a{color:red}</style>
<script>var leaked = "script content";</script></head>
<body>
<h1>Checkout</h1>
<p>The checkout screen collects delivery details.</p>
<h2>Fields</h2>
<form>
  <label for="email">Email address</label>
  <input id="email" name="email" type="email" required maxlength="254"
         placeholder="you@example.com">
  <label><input name="gift" type="checkbox"> This is a gift</label>
  <button type="submit" data-testid="place-order">Place order</button>
</form>
<ul><li>Orders over 500 ship free.</li><li>Payment is captured on dispatch.</li></ul>
<table>
  <tr><th>Code</th><th>Meaning</th></tr>
  <tr><td>E-01</td><td>Card declined</td></tr>
</table>
<noscript>Enable JavaScript</noscript>
</body></html>"""


def test_html_structure_becomes_typed_blocks() -> None:
    document = HTMLAdapter().normalize(RawInput.from_text(PAGE, name="checkout.html"))

    assert document.source_type is SourceType.HTML
    assert document.metadata["title"] == "Checkout Requirements"
    counts = document.metadata["block_counts"]
    assert counts["heading"] == 2
    assert counts["list_item"] == 2
    assert counts["table_row"] == 1
    assert counts["form_field"] == 3


def test_scripts_styles_and_noscript_never_become_content() -> None:
    """A minified bundle in a requirements page is not a requirement."""
    document = HTMLAdapter().normalize(RawInput.from_text(PAGE, name="checkout.html"))
    text = "\n".join(b.text for b in document.blocks)

    assert "script content" not in text
    assert "color:red" not in text
    assert "Enable JavaScript" not in text


def test_a_form_field_states_its_testable_facts() -> None:
    """The reason this adapter exists: four facts prose usually leaves implicit."""
    document = HTMLAdapter().normalize(RawInput.from_text(PAGE, name="checkout.html"))
    email = blocks_of(document, "form_field")[0]

    assert "label: Email address" in email.text
    assert "name: email" in email.text
    assert "type: email" in email.text
    assert "required: true" in email.text
    assert "maxlength: 254" in email.text
    assert email.metadata["attributes"]["id"] == "email"


@pytest.mark.parametrize(
    ("markup", "expected_label"),
    [
        ('<label for="a">By id</label><input id="a" name="a">', "By id"),
        ("<label><input name=\"b\"> Wrapping</label>", "Wrapping"),
        ('<button type="submit">Caption</button>', "Caption"),
        ('<input name="d" aria-label="Accessible name">', "Accessible name"),
    ],
)
def test_every_way_of_naming_a_control_is_read(markup: str, expected_label: str) -> None:
    """A label can precede a control, wrap it, be its own text, or be an
    attribute. All four occur in exported pages and all four name the field."""
    document = HTMLAdapter().normalize(RawInput.from_text(f"<form>{markup}</form>", name="f.html"))
    fields = blocks_of(document, "form_field")

    assert len(fields) == 1
    assert f"label: {expected_label}" in fields[0].text


def test_a_button_caption_is_its_label_and_not_a_paragraph() -> None:
    """It used to become a stray paragraph beside the field it belongs to."""
    document = HTMLAdapter().normalize(
        RawInput.from_text("<form><button>Place order</button></form>", name="f.html")
    )
    assert blocks_of(document, "paragraph") == []
    assert "label: Place order" in blocks_of(document, "form_field")[0].text


def test_select_options_are_their_own_blocks() -> None:
    document = HTMLAdapter().normalize(
        RawInput.from_text(
            '<form><select name="country"><option>India</option>'
            "<option>United Kingdom</option></select></form>",
            name="f.html",
        )
    )
    assert [b.text for b in blocks_of(document, "form_option")] == [
        "Option: India",
        "Option: United Kingdom",
    ]


def test_html_table_rows_keep_their_headers() -> None:
    document = HTMLAdapter().normalize(RawInput.from_text(PAGE, name="checkout.html"))
    row = blocks_of(document, "table_row")[0]

    assert row.text == "Code: E-01 | Meaning: Card declined"


def test_a_block_records_the_heading_it_sits_under() -> None:
    document = HTMLAdapter().normalize(RawInput.from_text(PAGE, name="checkout.html"))
    items = blocks_of(document, "list_item")

    assert all(b.metadata["heading"] == "Fields" for b in items)


def test_every_block_carries_a_line_number() -> None:
    document = HTMLAdapter().normalize(RawInput.from_text(PAGE, name="checkout.html"))

    assert all(isinstance(b.metadata.get("line_number"), int) for b in document.blocks)


def test_malformed_markup_is_still_read() -> None:
    """An exported page is rarely well-formed; `html.parser` is lenient and the
    adapter must not be stricter than the input it exists to accept."""
    document = HTMLAdapter().normalize(
        RawInput.from_text("<h1>Title<p>Unclosed paragraph<ul><li>Item", name="loose.html")
    )
    assert [b.metadata["block_type"] for b in document.blocks] == [
        "heading",
        "paragraph",
        "list_item",
    ]


def test_a_page_with_only_scripts_is_refused() -> None:
    with pytest.raises(AdapterError) as err:
        HTMLAdapter().normalize(
            RawInput.from_text("<html><body><script>1</script></body></html>", name="x.html")
        )
    assert "no readable content" in str(err.value)


def test_an_oversized_html_document_is_refused_before_parsing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MAX_HTML_BYTES", "128")
    from app.config import get_settings

    get_settings.cache_clear()
    try:
        with pytest.raises(AdapterError) as err:
            HTMLAdapter().normalize(
                RawInput.from_text("<p>" + "x" * 500 + "</p>", name="big.html")
            )
        assert err.value.details["limit"] == 128
    finally:
        get_settings.cache_clear()


# --- the registry ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "content", "adapter"),
    [
        ("fields.csv", FIELDS_CSV, "csv"),
        ("fields.tsv", "A\tB\n1\t2\n", "csv"),
        ("page.html", PAGE, "html"),
        ("page.htm", PAGE, "html"),
    ],
)
def test_the_registry_routes_text_formats_to_their_own_adapter(
    name: str, content: str, adapter: str
) -> None:
    """Before these existed, `.csv` and `.html` were taken by the pasted-text
    fallback: every adapter after `TxtAdapter` reads text, so the order in
    `default_registry` is what keeps the narrower signal winning."""
    assert default_registry().select(RawInput.from_text(content, name=name)).name == adapter


def test_the_registry_routes_a_workbook_to_the_xlsx_adapter() -> None:
    content = make_xlsx({"S": [["A"], ["1"]]})
    assert default_registry().select(RawInput(name="s.xlsx", content=content)).name == "xlsx"


@pytest.mark.parametrize("source_type", [SourceType.CSV, SourceType.XLSX, SourceType.HTML])
def test_a_declared_type_selects_its_adapter(source_type: SourceType) -> None:
    """So a caller that knows the format is believed over the file extension."""
    raw = RawInput(name="unnamed", content=b"A,B\n1,2\n", declared_type=source_type)
    assert default_registry().select(raw).source_type is source_type


def test_video_remains_unsupported_and_says_so() -> None:
    """`SourceType.VIDEO` is still an enum value with no adapter. Pinned so the
    gap stays visible: a video routed to a text adapter would be far worse than
    a refusal, and this fails the day one is quietly added."""
    with pytest.raises(AdapterError) as err:
        default_registry().select(
            RawInput(
                name="walkthrough.mkv",
                content=b"\x1a\x45\xdf\xa3matroska",
                declared_type=SourceType.VIDEO,
            )
        )
    assert "no input adapter can handle this input" in str(err.value)


# --- the shared contract -------------------------------------------------------------


@pytest.mark.parametrize("fmt", ["csv", "xlsx", "html"])
def test_every_new_adapter_produces_the_unified_contract(fmt: str) -> None:
    """One `NormalizedDocument`, blocks that segment, and the document's own
    identity preserved - the contract every downstream stage depends on."""
    if fmt == "csv":
        raw = RawInput.from_text(FIELDS_CSV, name="doc.csv")
    elif fmt == "xlsx":
        raw = RawInput(name="doc.xlsx", content=make_xlsx({"S": [["A", "B"], ["1", "2"]]}))
    else:
        raw = RawInput.from_text(PAGE, name="doc.html")

    document = default_registry().normalize(raw)
    segments = segment_document(document)

    assert document.filename == raw.name, "the document's identity survives"
    assert document.metadata["adapter"] == fmt
    assert document.blocks and segments
    assert all(s.text.strip() for s in segments), "no segment is empty"
    assert all(len(s.text) <= MAX_ATOMIC_CHARS for s in segments)


@pytest.mark.parametrize("fmt", ["csv", "xlsx", "html"])
def test_normalization_is_deterministic(fmt: str) -> None:
    """The same bytes must always produce the same segments: a sniffed
    delimiter, a dict iteration or a set would each break this quietly."""
    if fmt == "csv":
        raw = RawInput.from_text(FIELDS_CSV, name="doc.csv")
    elif fmt == "xlsx":
        raw = RawInput(name="doc.xlsx", content=make_xlsx({"S": [["A", "B"], ["1", "2"]]}))
    else:
        raw = RawInput.from_text(PAGE, name="doc.html")

    first = [(s.text, s.ordinal) for s in segment_document(default_registry().normalize(raw))]
    second = [(s.text, s.ordinal) for s in segment_document(default_registry().normalize(raw))]

    assert first == second
