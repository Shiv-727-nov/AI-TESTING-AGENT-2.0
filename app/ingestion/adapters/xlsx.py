"""XLSX adapter.

The CSV adapter's reasoning applies unchanged — a row is one claim and keeps
its headers — with three things a spreadsheet adds.

**Worksheets are separate documents in one file.** A workbook's sheets usually
mean different things ("Fields", "Validation Rules", "Screens"), so each gets
its own heading block and every row records which sheet it came from. A row's
`row_number` is the sheet's own row number, which is what a reviewer sees when
they open the file.

**A formula has two readings, and the difference matters.** `=B2*1.18` is a
rule; `118.00` is what it evaluated to. Excel caches the result inside the file,
so both are available — but only if the workbook has been opened and saved by a
spreadsheet application. openpyxl exposes one or the other per load
(`data_only`), so this adapter streams the sheet **twice** and reports:

* the cached value where there is one, because that is what the document shows;
* the formula text, marked `(formula, not evaluated)`, where there is not.

The second case is a file written by a library that never computed anything.
Reporting the formula rather than silently dropping the cell is the point: a
blank where a rule should be is a requirement that vanished, and a number
invented for it would be worse.

**A zip can lie about its size.** `check_xlsx_unpacked_size` reads the central
directory and refuses a small archive that inflates to gigabytes, before
openpyxl opens anything — the same guard the DOCX adapter uses.

Read-only mode throughout, so a large workbook streams rather than loading
whole.
"""

from __future__ import annotations

import datetime as dt
import io
import re
from typing import TYPE_CHECKING, Any

from app.core.errors import AdapterError
from app.ingestion.adapters.csv import CELL_SEPARATOR, _column_name
from app.ingestion.base import NormalizedDocument, RawInput, TextBlock
from app.ingestion.limits import (
    check_table_size,
    check_xlsx_sheet_count,
    check_xlsx_unpacked_size,
)
from app.ingestion.normalize import normalize_text
from app.schemas.enums import SourceType

if TYPE_CHECKING:  # pragma: no cover - typing only
    from openpyxl.worksheet._read_only import ReadOnlyWorksheet

XLSX_SUFFIXES = frozenset({".xlsx", ".xlsm"})
XLSX_MEDIA_TYPES = frozenset(
    {
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "application/vnd.ms-excel.sheet.macroEnabled.12",
    }
)

#: Appended to a formula whose result the file does not carry, so a reader can
#: never mistake the expression for the value it would produce.
UNEVALUATED = " (formula, not evaluated)"

#: `.xls` is the pre-2007 binary format, which openpyxl cannot read at all.
#: Named so the refusal says that rather than failing inside the zip reader.
LEGACY_SUFFIXES = frozenset({".xls"})


def _has_time_component(number_format: str | None) -> bool:
    """Whether a cell's display format shows a time as well as a date.

    `h` is hours and `s` is seconds. `m` is deliberately not looked for: in
    Excel's format language `m` means *months* unless it follows an hour token,
    so treating it as minutes would call every `dd/mm/yyyy` cell a timestamp.
    """
    if not number_format:
        return False
    # Quoted literals in a format string are text, not tokens: `dd "hrs"` is a
    # date, and the `h` inside the quotes must not make it a timestamp.
    unquoted = re.sub(r'"[^"]*"', "", number_format)
    upper = unquoted.upper()
    if "AM/PM" in upper or "A/P" in upper:
        return True
    return any(token in unquoted.lower() for token in ("h", "s"))


def _render_cell(value: Any, *, number_format: str | None = None) -> str:
    """One cell as text, without inventing precision it does not have.

    Three cases where the obvious rendering states more than the source does:

    * **A float that is exactly an integer.** Excel stores every number as a
      double, so `3` arrives as `3.0` and `"Max length: 3.0"` reads as a
      precision nobody wrote.
    * **`bool`.** Checked before any numeric branch, because `bool` is a
      subclass of `int` and `TRUE` is not `1`.
    * **A date-only cell.** openpyxl returns `datetime(2026, 3, 1, 0, 0)` for a
      cell formatted `dd/mm/yyyy`, and `isoformat()` turns that into
      `2026-03-01T00:00:00` - a midnight timestamp the spreadsheet never showed.
      The cell's own number format says whether a time is displayed, so it
      decides; a genuine midnight timestamp in a date-formatted cell is
      indistinguishable from a date and is rendered as one.

    Otherwise ISO-8601, because a display format is a property of the view and
    `str()` on a datetime is not stable across types.
    """
    if value is None:
        return ""
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, dt.datetime):
        if value.time() == dt.time(0, 0) and not _has_time_component(number_format):
            return value.date().isoformat()
        return value.isoformat()
    if isinstance(value, (dt.date, dt.time)):
        return value.isoformat()
    return str(value)


class XLSXAdapter:
    """One atomic block per sheet heading, header row and data row."""

    name = "xlsx"
    source_type = SourceType.XLSX

    def can_handle(self, raw: RawInput) -> bool:
        if raw.suffix in XLSX_SUFFIXES:
            return True
        if raw.media_type in XLSX_MEDIA_TYPES:
            return True
        return raw.declared_type is SourceType.XLSX

    def normalize(self, raw: RawInput) -> NormalizedDocument:
        if raw.suffix in LEGACY_SUFFIXES:
            raise AdapterError(
                "the legacy .xls format is not supported; save the workbook as .xlsx",
                details={"filename": raw.name, "adapter": self.name, "suffix": raw.suffix},
            )
        if isinstance(raw.content, str):
            raise AdapterError(
                "a spreadsheet must be provided as bytes, not text",
                details={"filename": raw.name, "adapter": self.name},
            )

        check_xlsx_unpacked_size(raw.content, filename=raw.name)

        values_book = self._open(raw.content, filename=raw.name, data_only=True)
        try:
            sheet_names = list(values_book.sheetnames)
            check_xlsx_sheet_count(len(sheet_names), filename=raw.name)

            # The formula pass is loaded only when the value pass leaves a gap,
            # so a workbook saved by Excel - which caches every result - is read
            # once. `_formulas` is filled lazily by `_sheet_blocks`.
            self._formula_book = None
            self._formula_source = raw.content
            self._formula_filename = raw.name

            blocks: list[TextBlock] = []
            total_rows = 0
            total_cells = 0
            sheets_read: list[dict[str, Any]] = []

            for sheet_name in sheet_names:
                sheet = values_book[sheet_name]
                sheet_blocks, rows, cells = self._sheet_blocks(sheet, sheet_name=sheet_name)
                total_rows += rows
                total_cells += cells
                check_table_size(
                    rows=total_rows, cells=total_cells, filename=raw.name
                )
                if sheet_blocks:
                    sheets_read.append(
                        {"sheet": sheet_name, "rows": rows, "hidden": self._is_hidden(sheet)}
                    )
                    blocks.extend(sheet_blocks)
        finally:
            values_book.close()
            if self._formula_book is not None:
                self._formula_book.close()
                self._formula_book = None

        if not blocks:
            raise AdapterError(
                "the workbook contains no populated cells",
                details={"filename": raw.name, "adapter": self.name, "sheets": len(sheet_names)},
            )

        return NormalizedDocument(
            source_type=self.source_type,
            filename=raw.name,
            blocks=blocks,
            metadata={
                "adapter": self.name,
                "sheet_count": len(sheet_names),
                "sheets": sheets_read,
                "row_count": total_rows,
                "cell_count": total_cells,
                **raw.metadata,
            },
        )

    # --- the workbook ---------------------------------------------------------

    _formula_book: Any = None
    _formula_source: bytes = b""
    _formula_filename: str = ""

    def _open(self, content: bytes, *, filename: str, data_only: bool) -> Any:
        """`load_workbook` in read-only mode, with its failures named.

        openpyxl is imported here rather than at module scope so the adapter
        module stays importable without it, matching how the DOCX and PDF
        adapters treat their own parsers.
        """
        try:
            from openpyxl import load_workbook
        except ImportError as exc:  # pragma: no cover - openpyxl is a hard dependency
            raise AdapterError(
                "openpyxl is not installed, so spreadsheets cannot be read",
                details={"filename": filename, "adapter": self.name},
            ) from exc
        try:
            return load_workbook(
                io.BytesIO(content),
                read_only=True,
                data_only=data_only,
                keep_links=False,
            )
        except Exception as exc:
            raise AdapterError(
                "the spreadsheet could not be read",
                details={
                    "filename": filename,
                    "adapter": self.name,
                    "reason": type(exc).__name__,
                },
            ) from exc

    def _formula_rows(self, sheet_name: str) -> dict[tuple[int, int], str]:
        """`{(row, column): formula}` for one sheet, loaded on first need.

        Only consulted for cells whose cached value is missing, so the whole
        second pass is skipped for a workbook that carries its results.
        """
        if self._formula_book is None:
            self._formula_book = self._open(
                self._formula_source, filename=self._formula_filename, data_only=False
            )
        formulas: dict[tuple[int, int], str] = {}
        if sheet_name not in self._formula_book.sheetnames:
            return formulas
        for row in self._formula_book[sheet_name].iter_rows():
            for cell in row:
                if isinstance(cell.value, str) and cell.value.startswith("="):
                    formulas[(cell.row, cell.column)] = cell.value
        return formulas

    @staticmethod
    def _is_hidden(sheet: Any) -> bool:
        return getattr(sheet, "sheet_state", "visible") != "visible"

    # --- one sheet ------------------------------------------------------------

    def _sheet_blocks(
        self, sheet: ReadOnlyWorksheet, *, sheet_name: str
    ) -> tuple[list[TextBlock], int, int]:
        """Every block for one worksheet, plus its row and cell counts."""
        rows = list(sheet.iter_rows())
        # Strip trailing rows openpyxl reports for a dirty dimension record:
        # a sheet whose used range once extended further still streams those
        # rows, entirely empty, and they would become empty segments.
        populated: list[tuple[int, list[tuple[int, str]]]] = []
        formulas: dict[tuple[int, int], str] | None = None
        for row in rows:
            cells: list[tuple[int, str]] = []
            for cell in row:
                rendered = _render_cell(
                    cell.value, number_format=getattr(cell, "number_format", None)
                )
                if not rendered.strip() and cell.value is None:
                    # A missing value may be an uncomputed formula; ask the
                    # second pass, but only once per sheet and only if needed.
                    if formulas is None:
                        formulas = self._formula_rows(sheet_name)
                    formula = formulas.get((cell.row, cell.column))
                    if formula:
                        rendered = f"{formula}{UNEVALUATED}"
                if rendered.strip():
                    cells.append((cell.column, rendered.strip()))
            if cells:
                populated.append((row[0].row if row else 0, cells))

        if not populated:
            return [], 0, 0

        heading = TextBlock(
            text=f"Worksheet: {sheet_name}",
            atomic=True,
            metadata={
                "block_type": "heading",
                "heading": sheet_name,
                "heading_level": 1,
                "sheet": sheet_name,
                "hidden": self._is_hidden(sheet),
            },
        )

        header_row_number, header_cells = populated[0]
        headers_by_column = {column: text for column, text in header_cells}
        header_names = [text for _, text in header_cells]

        blocks: list[TextBlock] = [
            heading,
            TextBlock(
                text="Columns: " + CELL_SEPARATOR.join(header_names),
                atomic=True,
                metadata={
                    "block_type": "table_header",
                    "sheet": sheet_name,
                    "columns": header_names,
                    "column_count": len(header_names),
                    "row_number": header_row_number,
                },
            ),
        ]

        cell_count = len(header_cells)
        for row_number, cells in populated[1:]:
            parts: list[str] = []
            used: list[str] = []
            for column, text in cells:
                name = headers_by_column.get(column) or _column_name([], column - 1)
                used.append(name)
                parts.append(f"{name}: {text}")
            cell_count += len(cells)
            blocks.append(
                TextBlock(
                    text=normalize_text(CELL_SEPARATOR.join(parts)),
                    atomic=True,
                    metadata={
                        "block_type": "table_row",
                        "sheet": sheet_name,
                        "row_number": row_number,
                        "columns": used,
                    },
                )
            )

        return blocks, max(len(populated) - 1, 0), cell_count
