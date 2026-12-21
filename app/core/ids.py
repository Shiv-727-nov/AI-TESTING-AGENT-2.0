"""Canonical source-segment identifiers.

Format::

    seg_<doc-short-id>_<ordinal>        e.g. seg_7f3a91_0004

* `doc-short-id` is the leading hex of the document UUID (6 chars by default),
  so the ID is deterministic for a given document.
* `ordinal` is the segment's zero-based position in that document, zero-padded
  to 4 digits and widening beyond 9999 (`0004`, `12345`).

Uniqueness: `source_segments.segment_id` is UNIQUE across the whole table, not
per document, so IDs must be globally unique. That holds as long as two
documents never share a `doc-short-id`. The ingestion service (M2) must check
the derived short ID against existing documents and, on collision, re-derive
with a longer `length` — see `docs/ARCHITECTURE.md`.

This module only mints and parses IDs. Document segmentation itself is M2.

Malformed values raise `ValueError` and wrong types raise `TypeError`;
service-layer callers wrap either in `app.core.errors.SegmentationError` or
`TraceabilityError` as appropriate. `is_valid_segment_id` swallows both and
returns a bool.
"""

import re
import uuid
from typing import NamedTuple

SEGMENT_ID_PREFIX = "seg"

#: Default number of hex characters taken from the document UUID.
DOC_SHORT_ID_LENGTH = 6
MIN_DOC_SHORT_ID_LENGTH = 6
MAX_DOC_SHORT_ID_LENGTH = 32

#: Ordinals are zero-padded to this width, then widen naturally.
ORDINAL_DIGITS = 4

#: Matches `source_segments.segment_id` (VARCHAR(64)) and the `Identifier`
#: type used by the Pydantic contracts in `app.schemas`.
MAX_SEGMENT_ID_LENGTH = 64

_SEGMENT_ID_RE = re.compile(
    rf"^{SEGMENT_ID_PREFIX}_"
    rf"(?P<doc_short_id>[0-9a-f]{{{MIN_DOC_SHORT_ID_LENGTH},{MAX_DOC_SHORT_ID_LENGTH}}})_"
    rf"(?P<ordinal>\d{{{ORDINAL_DIGITS},}})$"
)


class ParsedSegmentId(NamedTuple):
    """The parts of a canonical segment ID."""

    doc_short_id: str
    ordinal: int


def doc_short_id(document_id: uuid.UUID | str, *, length: int = DOC_SHORT_ID_LENGTH) -> str:
    """Derive the short document ID from a document UUID.

    Deterministic: the same UUID and length always produce the same value.
    """
    if not MIN_DOC_SHORT_ID_LENGTH <= length <= MAX_DOC_SHORT_ID_LENGTH:
        raise ValueError(
            f"length must be between {MIN_DOC_SHORT_ID_LENGTH} and "
            f"{MAX_DOC_SHORT_ID_LENGTH}, got {length}"
        )
    if isinstance(document_id, uuid.UUID):
        return document_id.hex[:length]
    if not isinstance(document_id, str):
        raise TypeError(f"document_id must be a UUID or str, got {document_id!r}")
    try:
        return uuid.UUID(document_id).hex[:length]
    except ValueError as exc:
        raise ValueError(f"document_id {document_id!r} is not a valid UUID") from exc


def make_segment_id(
    document_id: uuid.UUID | str,
    ordinal: int,
    *,
    length: int = DOC_SHORT_ID_LENGTH,
) -> str:
    """Build the canonical segment ID for `ordinal` within `document_id`."""
    if isinstance(ordinal, bool) or not isinstance(ordinal, int):
        raise TypeError(f"ordinal must be an int, got {ordinal!r}")
    if ordinal < 0:
        raise ValueError(f"ordinal must be non-negative, got {ordinal}")

    segment_id = (
        f"{SEGMENT_ID_PREFIX}_{doc_short_id(document_id, length=length)}"
        f"_{ordinal:0{ORDINAL_DIGITS}d}"
    )
    if len(segment_id) > MAX_SEGMENT_ID_LENGTH:
        raise ValueError(f"segment id {segment_id!r} exceeds {MAX_SEGMENT_ID_LENGTH} characters")
    return segment_id


def parse_segment_id(segment_id: str) -> ParsedSegmentId:
    """Split a canonical segment ID into its parts.

    Raises `ValueError` for anything not in canonical form, including
    non-canonical ordinal padding such as `seg_7f3a91_4`, and `TypeError` if
    `segment_id` is not a string.
    """
    if not isinstance(segment_id, str):
        raise TypeError(f"segment id must be a string, got {segment_id!r}")
    if len(segment_id) > MAX_SEGMENT_ID_LENGTH:
        raise ValueError(f"segment id {segment_id!r} exceeds {MAX_SEGMENT_ID_LENGTH} characters")

    match = _SEGMENT_ID_RE.match(segment_id)
    if match is None:
        raise ValueError(
            f"segment id {segment_id!r} is not in canonical "
            f"{SEGMENT_ID_PREFIX}_<doc-short-id>_<ordinal> form"
        )

    ordinal_text = match.group("ordinal")
    ordinal = int(ordinal_text)
    if ordinal_text != f"{ordinal:0{ORDINAL_DIGITS}d}":
        raise ValueError(
            f"segment id {segment_id!r} has non-canonical ordinal padding {ordinal_text!r}"
        )
    return ParsedSegmentId(doc_short_id=match.group("doc_short_id"), ordinal=ordinal)


def is_valid_segment_id(segment_id: object) -> bool:
    """Whether `segment_id` is a canonical segment ID."""
    try:
        parse_segment_id(segment_id)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    return True
