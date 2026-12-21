"""Normalization helpers shared by the adapters.

Normalization makes text from different sources comparable without destroying
it: consistent Unicode form, consistent newlines, no trailing whitespace. The
words themselves are never rewritten.
"""

import re
import unicodedata

from app.core.errors import AdapterError

#: Tried in order when decoding bytes.
TEXT_ENCODINGS = ("utf-8", "utf-8-sig", "cp1252")

# Invisible characters that survive copy-paste and PDF extraction. Written as
# chr() so the source carries neither an invisible character nor an escape.
NO_BREAK_SPACE = chr(0x00A0)
ZERO_WIDTH_SPACE = chr(0x200B)

#: NUL. Not text in any encoding, and the one character PostgreSQL refuses in a
#: `text` column — an insert carrying it fails the whole transaction with
#: `psycopg.DataError`, which is how a real ingestion returned HTTP 500 on a
#: segment reading `'checkout page-\x00\x00\x00\x00 ...'`.
#:
#: `decode_text` already refuses *bytes* that look binary, but the PDF adapter
#: never reaches it: it takes a `str` straight from the extractor, so a glyph
#: the page's font cannot map arrives as NUL inside otherwise valid prose. No
#: other step removed it either — NUL is not whitespace, so `rstrip` and `strip`
#: leave it in place.
NUL = chr(0x00)

_BLANK_LINES = re.compile(r"\n{3,}")
_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")
_LINE_BREAK = re.compile(r"\s*\n\s*")


def decode_text(data: bytes | str) -> tuple[str, str]:
    """Decode `data`, returning `(text, encoding)`.

    Raises `AdapterError` for binary content, so a PDF handed to a text
    adapter fails loudly instead of decoding into mojibake.
    """
    if isinstance(data, str):
        return data, "unicode"
    if b"\x00" in data[:4096]:
        raise AdapterError(
            "input looks like binary data, not text",
            details={"byte_count": len(data)},
        )
    for encoding in TEXT_ENCODINGS:
        try:
            return data.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    # cp1252 maps almost every byte, so reaching here means something exotic.
    raise AdapterError(
        "input bytes could not be decoded as text",
        details={"byte_count": len(data), "tried": list(TEXT_ENCODINGS)},
    )


def normalize_text(text: str) -> str:
    """Canonical Unicode form, consistent newlines, no trailing whitespace.

    NUL is dropped first, before anything else reasons about the text: it is not
    a character any source legitimately carries, and PostgreSQL rejects it in a
    `text` column, so leaving it in means a whole ingestion fails at the insert.

    Deliberately only NUL. Every other control character is valid in PostgreSQL
    and may be meaningful — a form feed is a real page break in extracted PDF
    text — so widening this would change what valid documents normalize to. For
    text that contains no NUL, which is every document that has ever persisted,
    this step returns the string unchanged.
    """
    text = text.replace(NUL, "")
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace(NO_BREAK_SPACE, " ").replace(ZERO_WIDTH_SPACE, "")
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return _BLANK_LINES.sub("\n\n", text).strip()


def split_paragraphs(text: str) -> list[str]:
    """Split normalized text on blank lines, dropping empty paragraphs."""
    return [p.strip() for p in _PARAGRAPH_BREAK.split(text) if p.strip()]


def collapse_lines(text: str) -> str:
    """Join wrapped lines within a paragraph into one line.

    Source formats wrap prose at arbitrary widths; sentences must not inherit
    those line breaks.
    """
    return _LINE_BREAK.sub(" ", text.strip())
