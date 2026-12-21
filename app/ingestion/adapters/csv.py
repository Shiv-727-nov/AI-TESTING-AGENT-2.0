"""CSV / TSV adapter.

A table is not prose, and segmenting it as prose destroys exactly what makes it
evidence. `"Field,Required,Max length"` followed by `"Email,Yes,254"` means
"the Email field is required and at most 254 characters" only while the row and
the header stay together; flattened into a paragraph and handed to the sentence
splitter, the two drift into different segments and the association is gone.

**So every data row is one atomic block, rendered with its own headers:**

    Field: Email | Required: Yes | Max length: 254

Atomic, so segmentation keeps the row whole (up to `MAX_ATOMIC_CHARS`), and
self-describing, so a citation of that one segment still carries which column
each value came from. The header row is emitted as its own block too, because
"these are the columns" is itself a statement about the data.

**Traceability.** Each block records `row_number` (1-based over data rows,
matching what a spreadsheet shows once the header is skipped), `line_number`
(the physical line in the file, which differs whenever a quoted field contains
a newline) and the column names it used, so evidence resolves back to a
position a reader can find.

**Malformed rows are reported, never discarded.** A row with more fields than
the header gets `column_8`-style names for the extras; a short row keeps the
columns it has and records `missing_columns`. Dropping either would silently
change what the document says.

**Determinism.** The delimiter is sniffed once over a bounded prefix and then
fixed for the whole file, so the same bytes always produce the same blocks. A
sniff that fails falls back to the extension's conventional delimiter rather
than guessing per row.
"""

from __future__ import annotations

import csv
import io
from typing import Any

from app.core.errors import AdapterError
from app.ingestion.base import NormalizedDocument, RawInput, TextBlock
from app.ingestion.limits import check_table_size
from app.ingestion.normalize import decode_text, normalize_text
from app.schemas.enums import SourceType

CSV_SUFFIXES = frozenset({".csv", ".tsv", ".tab"})
CSV_MEDIA_TYPES = frozenset(
    {"text/csv", "application/csv", "text/tab-separated-values", "text/tsv"}
)

#: Separator between a row's rendered cells. Chosen over a comma because cell
#: values routinely contain commas, and over a newline because the row must stay
#: one line for the atomic block to read as one claim.
CELL_SEPARATOR = " | "

#: How much of the file `csv.Sniffer` sees. Bounded so a 20 MB file does not
#: have its delimiter decided by reading all of it, and fixed so the decision is
#: reproducible.
_SNIFF_BYTES = 64 * 1024

#: Delimiters the sniffer may choose between. Restricted on purpose: given a
#: free hand it will pick a letter that happens to recur, and a file whose
#: delimiter is "e" parses into nonsense rather than failing.
_CANDIDATE_DELIMITERS = ",;\t|"

#: The CSV reader's own cap on one field. The default (131,072) is already
#: generous; raising it would let one pathological field hold the whole file in
#: memory, and lowering it would refuse legitimate prose cells.
_FIELD_SIZE_LIMIT = 131_072


def _default_delimiter(suffix: str) -> str:
    return "\t" if suffix in {".tsv", ".tab"} else ","


def _sniff_delimiter(sample: str, *, suffix: str) -> str:
    """The delimiter, from a bounded prefix, falling back to the extension's."""
    if not sample.strip():
        return _default_delimiter(suffix)
    try:
        return csv.Sniffer().sniff(sample, delimiters=_CANDIDATE_DELIMITERS).delimiter
    except csv.Error:
        return _default_delimiter(suffix)


def _column_name(headers: list[str], index: int) -> str:
    """The header for a position, or a positional name for an extra field.

    `column_9` rather than nothing: an extra field is content, and content with
    no name is still content. Named by its 1-based position so it lines up with
    what a spreadsheet's column numbering shows.
    """
    if index < len(headers):
        name = headers[index].strip()
        if name:
            return name
    return f"column_{index + 1}"


def _render_row(headers: list[str], values: list[str]) -> tuple[str, list[str]]:
    """`"Header: value | Header: value"`, and the column names it used.

    Empty cells are omitted rather than rendered as `Header:` with nothing
    after it: a blank cell is an absence, and writing it out invites a model to
    read the empty string as a value.
    """
    parts: list[str] = []
    used: list[str] = []
    for index, value in enumerate(values):
        cleaned = value.strip()
        if not cleaned:
            continue
        name = _column_name(headers, index)
        used.append(name)
        parts.append(f"{name}: {cleaned}")
    return CELL_SEPARATOR.join(parts), used


class CSVAdapter:
    """One atomic block per header and per data row, each row self-describing."""

    name = "csv"
    source_type = SourceType.CSV

    def can_handle(self, raw: RawInput) -> bool:
        if raw.suffix in CSV_SUFFIXES:
            return True
        if raw.media_type in CSV_MEDIA_TYPES:
            return True
        return raw.declared_type is SourceType.CSV

    def normalize(self, raw: RawInput) -> NormalizedDocument:
        text, encoding = decode_text(raw.content)
        # Normalized before parsing, not after: the parser has to see consistent
        # newlines to find row boundaries, and a NUL inside a quoted field would
        # otherwise travel all the way to the insert.
        normalized = normalize_text(text)
        if not normalized.strip():
            raise AdapterError(
                "the CSV file is empty",
                details={"filename": raw.name, "adapter": self.name},
            )

        delimiter = _sniff_delimiter(normalized[:_SNIFF_BYTES], suffix=raw.suffix)

        previous_limit = csv.field_size_limit()
        try:
            csv.field_size_limit(_FIELD_SIZE_LIMIT)
            rows = self._read_rows(normalized, delimiter=delimiter, filename=raw.name)
        finally:
            csv.field_size_limit(previous_limit)

        if not rows:
            raise AdapterError(
                "the CSV file contains no rows",
                details={"filename": raw.name, "adapter": self.name},
            )

        header_line, headers = rows[0]
        data_rows = rows[1:]
        check_table_size(
            rows=len(data_rows),
            cells=sum(len([v for v in values if v.strip()]) for _, values in rows),
            filename=raw.name,
        )

        blocks: list[TextBlock] = [
            TextBlock(
                text="Columns: " + CELL_SEPARATOR.join(h.strip() for h in headers if h.strip()),
                atomic=True,
                metadata={
                    "block_type": "table_header",
                    "columns": [h.strip() for h in headers],
                    "column_count": len(headers),
                    "line_number": header_line,
                    "delimiter": delimiter,
                },
            )
        ]

        malformed = 0
        for row_number, (line_number, values) in enumerate(data_rows, start=1):
            rendered, used = _render_row(headers, values)
            if not rendered:
                # Every cell was blank. A separator-only line carries nothing,
                # and emitting it would create a segment with no content.
                continue
            metadata: dict[str, Any] = {
                "block_type": "table_row",
                "row_number": row_number,
                "line_number": line_number,
                "columns": used,
            }
            if len(values) > len(headers):
                metadata["extra_columns"] = len(values) - len(headers)
                malformed += 1
            elif len(values) < len(headers):
                metadata["missing_columns"] = [h.strip() for h in headers[len(values) :]]
                malformed += 1
            blocks.append(TextBlock(text=rendered, atomic=True, metadata=metadata))

        if len(blocks) == 1:
            raise AdapterError(
                "the CSV file has a header row and no data",
                details={"filename": raw.name, "adapter": self.name, "columns": len(headers)},
            )

        return NormalizedDocument(
            source_type=self.source_type,
            filename=raw.name,
            blocks=blocks,
            metadata={
                "adapter": self.name,
                "encoding": encoding,
                "delimiter": delimiter,
                "columns": [h.strip() for h in headers],
                "row_count": len(blocks) - 1,
                "malformed_row_count": malformed,
                "character_count": len(normalized),
                **raw.metadata,
            },
        )

    @staticmethod
    def _read_rows(
        text: str, *, delimiter: str, filename: str
    ) -> list[tuple[int, list[str]]]:
        """Every non-empty row as `(line_number, values)`.

        `line_number` comes from the reader itself, so a quoted field spanning
        several physical lines reports where the row *started* rather than a
        count of rows seen.
        """
        stream = io.StringIO(text, newline="")
        reader = csv.reader(stream, delimiter=delimiter)
        rows: list[tuple[int, list[str]]] = []
        start_line = 1
        try:
            for values in reader:
                if any(value.strip() for value in values):
                    rows.append((start_line, values))
                start_line = reader.line_num + 1
        except csv.Error as exc:
            raise AdapterError(
                "the CSV file could not be parsed",
                details={
                    "filename": filename,
                    "adapter": "csv",
                    "line_number": reader.line_num,
                    "reason": str(exc)[:200],
                },
            ) from exc
        return rows
