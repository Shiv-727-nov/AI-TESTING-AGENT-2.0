"""Excel export of an approved test suite (M6).

Pure, deterministic and offline: a `TestSuite` plus the identifiers that locate
it go in, `.xlsx` bytes come out. This module imports no database, no FastAPI,
no provider and no prompt — the same discipline `app.testgen.prompt` keeps, for
the same reason: the exporter can be tested on an artifact without a project,
a session or a network.

**What ships, and why those fields.** Three sheets, because QA cases and
developer cases have genuinely different shapes and squeezing them into one
table would leave half of every row empty:

* `QA Test Cases` — test id, title, category, priority, screen, preconditions,
  numbered steps with their test data, expected result, and the source refs;
* `Developer Tests` — test id, title, component, function under test,
  framework, setup, assertions, mocks, the optional screen and file-path hint,
  and the source refs;
* `Summary` — which project, which suite version, which **approved** flow
  version, who approved it and when. Without it an exported workbook is an
  orphan: a reader cannot tell which sign-off produced it.

**Traceability survives the export.** Every case's `source_refs` are rendered
as `segment_id (confidence)` — plus the inference reason when there is one —
in a dedicated column, and the distinct segment IDs are repeated on the
summary sheet. The contract in `docs/ARCHITECTURE.md` is that a generated
claim can always be traced back to the source material that justified it; an
export that dropped the citations would break that at the last step, which is
the step a human actually reads.

**`test_data` is written as text, always.** Excel is eager to coerce: a value
of `"  Test@Example.com  "` would lose its padding, `"0123"` would become 123,
and `"=1+1"` would be parsed as a formula. M5.2 widened `QATestStep.test_data`
precisely so a padded value survives validation, and losing it here would
undo that. Every cell is written with an explicit text format, and a value
that could be read as a formula is prefixed with an apostrophe — Excel's own
escape — so what a tester types is what the generator meant.

**openpyxl**, which `pyproject.toml` has named as this step's dependency since
M1 ("Additional deps (openpyxl, ...) will be added in later steps"). It writes
`.xlsx` without a running Excel, needs no system library, and is the only new
runtime dependency M6 adds.
"""

import re
import zipfile
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from io import BytesIO

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.worksheet import Worksheet

from app.schemas.source import SourceRef
from app.schemas.testing import QATestCase, TestSuite, UnitTestCase

__all__ = [
    "DEVELOPER_SHEET",
    "MEDIA_TYPE",
    "QA_SHEET",
    "SUMMARY_SHEET",
    "build_workbook",
    "export_filename",
]

#: The `.xlsx` media type. Spelled out rather than guessed from the extension,
#: because the browser's "save or open" decision depends on it.
MEDIA_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"

QA_SHEET = "QA Test Cases"
DEVELOPER_SHEET = "Developer Tests"
SUMMARY_SHEET = "Summary"

QA_HEADERS = (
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
)

DEVELOPER_HEADERS = (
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
)

#: Column widths, in Excel's character units. Chosen per column rather than
#: autofitted: openpyxl cannot measure rendered text, and a guessed autofit
#: makes the step and assertion columns unreadably wide.
_WIDTHS = {
    "Test ID": 16,
    "Title": 46,
    "Category": 14,
    "Priority": 10,
    "Screen ID": 16,
    "Preconditions": 40,
    "Steps": 60,
    "Test Data": 28,
    "Expected Result": 44,
    "Source Segments": 34,
    "Component": 20,
    "Function Under Test": 24,
    "Framework": 12,
    "Setup": 40,
    "Assertions": 50,
    "Mocks Needed": 28,
    "File Path Hint": 28,
}

_HEADER_FILL = PatternFill("solid", fgColor="1F3864")
_HEADER_FONT = Font(bold=True, color="FFFFFF")

#: Leading characters Excel treats as the start of a formula. A `test_data`
#: value beginning with one is escaped rather than evaluated.
_FORMULA_START = ("=", "+", "-", "@")

#: Excel rejects these control characters outright, and a transcript-derived
#: value can carry them. Stripped — with the substitution noted in the cell —
#: rather than failing the whole export at the last step.
_ILLEGAL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def _as_text(value: object) -> str:
    """One cell's value, as text Excel will not reinterpret.

    Padding, leading zeros and a leading `=` all survive: the first two because
    the cell is explicitly text, the last because `_write_row` marks the cell
    the way Excel itself does (see there).
    """
    if value is None:
        return ""
    return _ILLEGAL.sub("", str(value))


def _numbered(items: Sequence[str]) -> str:
    """A list of strings as numbered lines inside one cell."""
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    return "\n".join(f"{index}. {item}" for index, item in enumerate(items, start=1))


def _render_steps(case: QATestCase) -> str:
    """The case's steps, numbered, each with its own data where it has one.

    The data is repeated beside the action it belongs to as well as collected
    in the `Test Data` column: a tester executing step 3 should not have to
    work out which of four values is theirs.
    """
    lines = []
    for index, step in enumerate(case.steps, start=1):
        line = f"{index}. {step.action}"
        if step.test_data is not None:
            line = f"{line} [data: {step.test_data}]"
        lines.append(line)
    return "\n".join(lines)


def _render_test_data(case: QATestCase) -> str:
    """Every value the case supplies, addressed to the step that uses it.

    Null `test_data` is legitimate — a click needs none — so steps without one
    are simply absent rather than listed as empty.
    """
    return "\n".join(
        f"step {index}: {step.test_data}"
        for index, step in enumerate(case.steps, start=1)
        if step.test_data is not None
    )


def _render_refs(refs: Iterable[SourceRef]) -> str:
    """Source references, one per line, keeping confidence and reason.

    `segment_id (explicit)`, or `segment_id (inferred: why)`. Both halves
    matter to a reader deciding how much to trust a case: an inferred citation
    is a conclusion someone drew, and the reason is the audit of that
    conclusion.
    """
    lines = []
    for ref in refs:
        label = f"{ref.segment_id} ({ref.confidence.value}"
        label += f": {ref.inference_reason})" if ref.inference_reason else ")"
        lines.append(label)
    return "\n".join(lines)


def _write_header(sheet: Worksheet, headers: Sequence[str]) -> None:
    sheet.append(list(headers))
    for column, header in enumerate(headers, start=1):
        cell = sheet.cell(row=1, column=column)
        cell.fill = _HEADER_FILL
        cell.font = _HEADER_FONT
        cell.alignment = Alignment(vertical="center")
        sheet.column_dimensions[get_column_letter(column)].width = _WIDTHS.get(header, 20)
    sheet.freeze_panes = "A2"


def _write_row(sheet: Worksheet, values: Sequence[object]) -> None:
    """Append one row, every cell explicit text and wrapped.

    `number_format = "@"` is Excel's text format. Without it a value like
    `0123` or `1/2` is re-read as a number or a date when the file is opened,
    which would corrupt exactly the boundary values M5.2 works to preserve.
    """
    row = sheet.max_row + 1
    for column, value in enumerate(values, start=1):
        text = _as_text(value)
        cell = sheet.cell(row=row, column=column, value=text)
        if text.startswith(_FORMULA_START):
            # Never evaluated, and nothing added to what the tester reads.
            # This used to prepend a visible `'`, so `-1`, `+91 98...` and
            # `@user` reached the tester as `'-1` (review item R-19). Excel's
            # own mechanism is a string-typed cell with the hidden quote-prefix
            # flag: the same thing Excel stores when a person types `'=1+1`.
            cell.data_type = "s"
            cell.quotePrefix = True
        cell.number_format = "@"
        cell.alignment = Alignment(vertical="top", wrap_text=True)


def _qa_row(case: QATestCase) -> tuple[object, ...]:
    return (
        case.test_id,
        case.title,
        case.category.value,
        case.priority.value,
        case.screen_id,
        _numbered(case.preconditions),
        _render_steps(case),
        _render_test_data(case),
        case.expected_result,
        _render_refs(case.source_refs),
    )


def _developer_row(case: UnitTestCase) -> tuple[object, ...]:
    return (
        case.test_id,
        case.title,
        case.component,
        case.function_under_test,
        case.framework,
        _numbered(case.setup),
        _numbered(case.assertions),
        _numbered(case.mocks_needed),
        case.screen_id,
        case.file_path_hint,
        _render_refs(case.source_refs),
    )


def build_workbook(
    suite: TestSuite,
    *,
    project_name: str,
    suite_version_no: int,
    flow_version_no: int,
    approved_by: str,
    approved_at: datetime,
    approval_comment: str | None = None,
) -> bytes:
    """The approved suite as a `.xlsx` workbook, as bytes.

    Deterministic for a given input, so a test can assert on the workbook
    rather than on a screenshot of it. Nothing is filtered: every QA case and
    every developer case in `suite` becomes a row, in artifact order.

    The caller is responsible for having resolved an **approved** version —
    `app.testgen.approval_service.TestSuiteApprovalService.approved_suite` is
    the only thing that should be feeding this.
    """
    workbook = Workbook()

    qa_sheet = workbook.active
    qa_sheet.title = QA_SHEET
    _write_header(qa_sheet, QA_HEADERS)
    for case in suite.qa:
        _write_row(qa_sheet, _qa_row(case))

    developer_sheet = workbook.create_sheet(DEVELOPER_SHEET)
    _write_header(developer_sheet, DEVELOPER_HEADERS)
    for case in suite.developer:
        _write_row(developer_sheet, _developer_row(case))

    summary = workbook.create_sheet(SUMMARY_SHEET)
    _write_header(summary, ("Field", "Value"))
    cited = sorted(suite.referenced_segment_ids())
    for field, value in (
        ("Project", project_name),
        ("Test suite version", suite_version_no),
        ("Approved flow version", flow_version_no),
        ("Approved by", approved_by),
        ("Approved at", approved_at.isoformat()),
        ("Approval comment", approval_comment or ""),
        ("QA test cases", len(suite.qa)),
        ("Developer tests", len(suite.developer)),
        ("Cited source segments", len(cited)),
        ("Source segment IDs", "\n".join(cited)),
    ):
        _write_row(summary, (field, value))
    summary.column_dimensions["A"].width = 24
    summary.column_dimensions["B"].width = 60

    # openpyxl stamps `datetime.now()` into docProps/core.xml, which made two
    # exports of one artifact differ. The approval the workbook represents is
    # the honest document date, and it is fixed for a given input.
    stamp = approved_at.astimezone(UTC).replace(tzinfo=None)
    workbook.properties.created = stamp
    workbook.properties.modified = stamp

    buffer = BytesIO()
    workbook.save(buffer)
    return _with_fixed_timestamps(buffer.getvalue(), stamp)


#: The modification time stamped on every member of the produced archive.
#: `.xlsx` is a ZIP, and openpyxl writes the current wall clock into each
#: member header, so two exports of one artifact differed whenever they
#: straddled a second boundary — the determinism `build_workbook` promises held
#: only by luck. A fixed epoch makes the promise true. The value is arbitrary
#: and only has to be constant and valid for ZIP, whose format cannot represent
#: a year before 1980.
_FIXED_ZIP_TIMESTAMP = (1980, 1, 1, 0, 0, 0)


#: Where the package records its own document dates. openpyxl sets `modified`
#: to the current clock as it writes, overriding whatever the caller asked for,
#: so this one member is normalized by content as well as by header.
_CORE_PROPERTIES = "docProps/core.xml"
#: One pattern per tag rather than an alternation across both, so an opening
#: `created` can never be paired with a closing `modified`. The replacement
#: uses `\g<1>` and not `\1`: a bare `\1` followed by the year digits reads as
#: the octal escape `\120`, which silently writes "P" where the opening tag
#: belongs and produces a corrupt package.
_DOC_DATES = (
    re.compile(rb"(<dcterms:created[^>]*>)[^<]*(</dcterms:created>)"),
    re.compile(rb"(<dcterms:modified[^>]*>)[^<]*(</dcterms:modified>)"),
)


def _with_fixed_timestamps(workbook_bytes: bytes, stamp: datetime) -> bytes:
    """The same archive with every timestamp normalized to `stamp`.

    Two sources of drift, both of them clocks rather than content. Each member
    header carries the wall-clock time it was written, and
    `docProps/core.xml` carries the document's own created/modified dates —
    openpyxl rewrites `modified` during the save, so setting it on the
    `Workbook` is not enough on its own.

    Names, order, compression and every cell of every sheet are carried over
    untouched, so the workbook a reader opens is unchanged. What changes is
    that exporting the same approved suite twice now produces the same bytes,
    which is what lets a caller cache, hash or diff an export — and what lets
    a test assert on one rather than on a screenshot of it.
    """
    iso = stamp.strftime("%Y-%m-%dT%H:%M:%SZ").encode()
    source = BytesIO(workbook_bytes)
    out = BytesIO()
    with (
        zipfile.ZipFile(source) as original,
        zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as rewritten,
    ):
        for member in original.infolist():
            content = original.read(member.filename)
            if member.filename == _CORE_PROPERTIES:
                for pattern in _DOC_DATES:
                    content = pattern.sub(rb"\g<1>" + iso + rb"\g<2>", content)
            stamped = zipfile.ZipInfo(member.filename, date_time=_FIXED_ZIP_TIMESTAMP)
            stamped.compress_type = member.compress_type
            stamped.external_attr = member.external_attr
            rewritten.writestr(stamped, content)
    return out.getvalue()


def export_filename(*, project_name: str, suite_version_no: int) -> str:
    """A safe, descriptive download name.

    The project name is reduced to ASCII word characters: a `Content-
    Disposition` header is latin-1 only, and a project named with Tamil or
    Hinglish text — which this pipeline positively expects — would otherwise
    produce a header the client cannot parse.
    """
    slug = re.sub(r"[^A-Za-z0-9]+", "-", project_name).strip("-").lower()
    return f"{slug or 'test-suite'}-tests-v{suite_version_no}.xlsx"
