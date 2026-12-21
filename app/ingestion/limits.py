"""Size limits on what one source file may expand into (R-06).

`MAX_UPLOAD_BYTES` bounds what is received; these bound what a small file can
turn into once it is opened: a PDF with an enormous page count, a DOCX whose
zip members inflate to gigabytes, or an audio file hours long that would be
sent, and paid for, as one transcription.

Each check raises `AdapterError` before the expensive step, so nothing is
parsed, inflated or sent. The limits are read from settings so an operator can
raise them; the functions also take them as arguments for tests.
"""

from __future__ import annotations

import io
import struct
import wave
import zipfile

from app.core.errors import AdapterError

#: A compressed recording is never smaller than this many bits per second of
#: audio once its size is divided out (320 kbit/s is the top MP3 rate; AAC and
#: Opus streams sit below it). Size / this rate is therefore a lower bound on
#: the duration, so a refusal based on it never rejects a recording that is in
#: fact within the limit.
_HIGHEST_COMPRESSED_BITRATE = 320_000


def _settings():
    from app.config import get_settings

    return get_settings()


def check_pdf_pages(page_count: int, *, filename: str, limit: int | None = None) -> None:
    limit = limit if limit is not None else _settings().max_pdf_pages
    if page_count > limit:
        raise AdapterError(
            f"the PDF has {page_count} pages; at most {limit} are accepted",
            details={"filename": filename, "page_count": page_count, "limit": limit},
        )


def check_docx_unpacked_size(content: bytes, *, filename: str, limit: int | None = None) -> None:
    """Refuse a DOCX whose members would inflate past `limit` bytes.

    The sizes come from the zip's central directory, which is read without
    inflating anything. A member whose declared size is a lie is still bounded:
    python-docx reads members through `zipfile`, which stops at the declared
    size and fails the CRC check on a mismatch.
    """
    limit = limit if limit is not None else _settings().max_docx_unpacked_bytes
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            total = sum(info.file_size for info in archive.infolist())
    except (zipfile.BadZipFile, ValueError, OSError) as exc:
        raise AdapterError(
            "could not read the DOCX file",
            details={"filename": filename, "reason": type(exc).__name__},
        ) from exc
    if total > limit:
        raise AdapterError(
            "the DOCX file unpacks to more than the accepted size",
            details={"filename": filename, "unpacked_bytes": total, "limit": limit},
        )


def _wav_seconds(audio: bytes) -> float | None:
    try:
        with wave.open(io.BytesIO(audio)) as reader:
            rate = reader.getframerate()
            return reader.getnframes() / rate if rate else None
    except (wave.Error, EOFError, ValueError):
        return None


def _flac_seconds(audio: bytes) -> float | None:
    # "fLaC", then a metadata block header (4 bytes) and STREAMINFO, whose
    # bytes 10..17 pack sample rate (20 bits), channels, bits per sample and
    # total samples (36 bits).
    if audio[:4] != b"fLaC" or len(audio) < 8 + 18:
        return None
    (packed,) = struct.unpack(">Q", audio[18:26])
    rate = packed >> 44
    total_samples = packed & ((1 << 36) - 1)
    if not rate or not total_samples:
        return None
    return total_samples / rate


def audio_seconds_lower_bound(audio: bytes, media_type: str) -> float:
    """The recording's duration where it can be read, else a lower bound."""
    exact = None
    if media_type == "audio/wav":
        exact = _wav_seconds(audio)
    elif media_type == "audio/flac":
        exact = _flac_seconds(audio)
    if exact is not None:
        return exact
    return len(audio) * 8 / _HIGHEST_COMPRESSED_BITRATE


#: The lowest bitrate a speech recording is plausibly encoded at (Opus and
#: AMR voice modes run at ~6 kbit/s). Size / this rate is an *upper* bound on
#: the duration, which is what a budget reservation needs: reserving from the
#: lower bound charged a 64 kbit/s hour as if it were twelve minutes.
_LOWEST_SPEECH_BITRATE = 6_000

#: Gemini accepts at most 9.5 hours of audio per prompt; no recording can be
#: billed for longer than that, whatever its size implies.
_PROVIDER_MAX_AUDIO_SECONDS = 9.5 * 3600


def audio_seconds_upper_bound(audio: bytes, media_type: str) -> float:
    """The recording's duration where it can be read, else an upper bound."""
    exact = None
    if media_type == "audio/wav":
        exact = _wav_seconds(audio)
    elif media_type == "audio/flac":
        exact = _flac_seconds(audio)
    if exact is not None:
        return exact
    return min(len(audio) * 8 / _LOWEST_SPEECH_BITRATE, _PROVIDER_MAX_AUDIO_SECONDS)


def check_audio_duration(
    audio: bytes, media_type: str, *, filename: str, limit: int | None = None
) -> None:
    limit = limit if limit is not None else _settings().max_audio_seconds
    seconds = audio_seconds_lower_bound(audio, media_type)
    if seconds > limit:
        raise AdapterError(
            f"the recording is at least {int(seconds)} s long; at most {limit} s are accepted",
            details={"filename": filename, "seconds": int(seconds), "limit": limit},
        )


# --- tabular and markup inputs ---------------------------------------------------
#
# A table becomes one segment per row and an HTML document one per element, so
# what has to be bounded is the *structure* a small file expands into, not its
# byte count. A 2 MB CSV of 400,000 narrow rows is well inside MAX_UPLOAD_BYTES
# and would become 400,000 segments.


def check_table_size(
    *,
    rows: int,
    cells: int,
    filename: str,
    row_limit: int | None = None,
    cell_limit: int | None = None,
) -> None:
    """Refuse a table that would expand past the row or cell limit.

    Both are checked because neither implies the other: a file can be inside the
    row limit and thousands of columns wide, or inside the cell limit and a
    single enormous column.
    """
    row_limit = row_limit if row_limit is not None else _settings().max_table_rows
    cell_limit = cell_limit if cell_limit is not None else _settings().max_table_cells
    if rows > row_limit:
        raise AdapterError(
            f"the table has {rows} data rows; at most {row_limit} are accepted",
            details={"filename": filename, "rows": rows, "limit": row_limit},
        )
    if cells > cell_limit:
        raise AdapterError(
            f"the table has {cells} populated cells; at most {cell_limit} are accepted",
            details={"filename": filename, "cells": cells, "limit": cell_limit},
        )


def check_xlsx_unpacked_size(content: bytes, *, filename: str, limit: int | None = None) -> None:
    """Refuse an XLSX whose members would inflate past `limit` bytes.

    An XLSX is a zip, so this is `check_docx_unpacked_size` against the same
    hazard with its own ceiling; the sizes come from the central directory and
    nothing is inflated to read them.
    """
    limit = limit if limit is not None else _settings().max_xlsx_unpacked_bytes
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            total = sum(info.file_size for info in archive.infolist())
    except (zipfile.BadZipFile, ValueError, OSError) as exc:
        raise AdapterError(
            "could not read the spreadsheet file",
            details={"filename": filename, "reason": type(exc).__name__},
        ) from exc
    if total > limit:
        raise AdapterError(
            "the spreadsheet unpacks to more than the accepted size",
            details={"filename": filename, "unpacked_bytes": total, "limit": limit},
        )


def check_xlsx_sheet_count(count: int, *, filename: str, limit: int | None = None) -> None:
    limit = limit if limit is not None else _settings().max_xlsx_sheets
    if count > limit:
        raise AdapterError(
            f"the workbook has {count} worksheets; at most {limit} are accepted",
            details={"filename": filename, "sheets": count, "limit": limit},
        )


def check_html_size(content: bytes | str, *, filename: str, limit: int | None = None) -> None:
    """Refuse HTML larger than `limit` bytes, before it is parsed.

    Checked on the encoded length so the limit means the same thing whether the
    caller passed bytes or text.
    """
    limit = limit if limit is not None else _settings().max_html_bytes
    size = len(content) if isinstance(content, bytes) else len(content.encode("utf-8", "replace"))
    if size > limit:
        raise AdapterError(
            f"the HTML document is {size} bytes; at most {limit} are accepted",
            details={"filename": filename, "byte_count": size, "limit": limit},
        )


def check_html_element_count(count: int, *, filename: str, limit: int | None = None) -> None:
    limit = limit if limit is not None else _settings().max_html_elements
    if count > limit:
        raise AdapterError(
            f"the HTML document has {count} elements; at most {limit} are accepted",
            details={"filename": filename, "elements": count, "limit": limit},
        )
