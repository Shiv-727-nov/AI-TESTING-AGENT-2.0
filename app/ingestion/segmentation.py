"""Deterministic text segmentation.

Turns a `NormalizedDocument` into ordered `SegmentDraft`s: roughly 1-3
sentences and 50-300 characters each, split on sentence boundaries wherever
possible. The same input always yields the same segments — no randomness, no
model calls.

Blocks are segmented independently, so a segment never spans two pages or two
transcript utterances, and each segment inherits its block's page, timings and
metadata.
"""

import re
from dataclasses import dataclass, field
from typing import Any

from app.core.errors import SegmentationError
from app.ingestion.base import NormalizedDocument, TextBlock
from app.schemas.enums import SourceType

MIN_SEGMENT_CHARS = 50
MAX_SEGMENT_CHARS = 300
MAX_SEGMENT_SENTENCES = 3
#: Atomic blocks (code, table rows) are kept whole up to this size.
MAX_ATOMIC_CHARS = 1000

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?…])[\"'”’)\]]*\s+")
_LAST_TOKEN = re.compile(r"([A-Za-z][A-Za-z.]*)\.$")
_ABBREVIATIONS = frozenset(
    [
        "mr",
        "mrs",
        "ms",
        "dr",
        "prof",
        "sr",
        "jr",
        "st",
        "vs",
        "etc",
        "e.g",
        "i.e",
        "fig",
        "no",
        "inc",
        "ltd",
        "co",
        "dept",
        "est",
        "approx",
        "min",
        "max",
        "sec",
        "al",
        "cf",
        "resp",
        "vol",
        "pp",
        "ed",
        "eds",
    ]
)


@dataclass(frozen=True)
class SegmentDraft:
    """A segment before it is given an ID or persisted."""

    text: str
    source_type: SourceType
    ordinal: int
    page: int | None = None
    start_time: float | None = None
    end_time: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def _ends_with_abbreviation(text: str) -> bool:
    match = _LAST_TOKEN.search(text)
    if match is None:
        return False
    token = match.group(1).lower().rstrip(".")
    # A single letter is an initial ("J. Smith"), not a sentence end.
    return token in _ABBREVIATIONS or len(token) == 1


def split_sentences(text: str) -> list[str]:
    """Split prose into sentences, keeping abbreviations and initials intact."""
    text = text.strip()
    if not text:
        return []

    sentences: list[str] = []
    for piece in _SENTENCE_BOUNDARY.split(text):
        piece = piece.strip()
        if not piece:
            continue
        if sentences and _ends_with_abbreviation(sentences[-1]):
            sentences[-1] = f"{sentences[-1]} {piece}"
        else:
            sentences.append(piece)
    return sentences


def _split_long_unit(text: str, max_chars: int) -> list[str]:
    """Break an over-long sentence on word boundaries, never mid-word.

    A single word longer than `max_chars` is cut, because nothing else can be
    done with it.
    """
    if len(text) <= max_chars:
        return [text]

    chunks: list[str] = []
    current = ""
    for word in text.split(" "):
        while len(word) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            chunks.append(word[:max_chars])
            word = word[max_chars:]
        candidate = f"{current} {word}".strip()
        if current and len(candidate) > max_chars:
            chunks.append(current)
            current = word
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks


def _group_sentences(
    sentences: list[str], *, min_chars: int, max_chars: int, max_sentences: int
) -> list[list[str]]:
    """Greedily pack sentences into segment-sized groups."""
    groups: list[list[str]] = []
    current: list[str] = []
    current_len = 0

    for sentence in sentences:
        candidate_len = current_len + (1 if current else 0) + len(sentence)
        if current and (candidate_len > max_chars or len(current) >= max_sentences):
            groups.append(current)
            current, current_len = [sentence], len(sentence)
        else:
            current.append(sentence)
            current_len = candidate_len
    if current:
        groups.append(current)

    # A stray short tail reads better attached to the previous segment.
    if len(groups) >= 2:
        tail = " ".join(groups[-1])
        previous = " ".join(groups[-2])
        merged_len = len(previous) + 1 + len(tail)
        merged_sentences = len(groups[-2]) + len(groups[-1])
        if len(tail) < min_chars and merged_len <= max_chars and merged_sentences <= max_sentences:
            groups[-2:] = [groups[-2] + groups[-1]]
    return groups


def _block_texts(
    block: TextBlock, *, min_chars: int, max_chars: int, max_sentences: int
) -> list[str]:
    text = block.text.strip()
    if not text:
        return []

    if block.atomic:
        if len(text) <= MAX_ATOMIC_CHARS:
            return [text]
        # Too big to keep whole: fall back to line-preserving chunks.
        chunks, current = [], ""
        for line in text.split("\n"):
            candidate = f"{current}\n{line}" if current else line
            if current and len(candidate) > max_chars:
                chunks.append(current)
                current = line
            else:
                current = candidate
        if current:
            chunks.append(current)
        return chunks

    units: list[str] = []
    for sentence in split_sentences(text):
        units.extend(_split_long_unit(sentence, max_chars))
    groups = _group_sentences(
        units, min_chars=min_chars, max_chars=max_chars, max_sentences=max_sentences
    )
    return [" ".join(group) for group in groups]


def segment_document(
    document: NormalizedDocument,
    *,
    min_chars: int = MIN_SEGMENT_CHARS,
    max_chars: int = MAX_SEGMENT_CHARS,
    max_sentences: int = MAX_SEGMENT_SENTENCES,
) -> list[SegmentDraft]:
    """Segment every block in order, numbering segments from 0.

    Raises `SegmentationError` if the document yields no usable text.
    """
    if min_chars < 0 or max_chars <= 0 or min_chars > max_chars:
        raise ValueError(f"invalid segment bounds: min_chars={min_chars}, max_chars={max_chars}")
    if max_sentences < 1:
        raise ValueError(f"max_sentences must be >= 1, got {max_sentences}")

    drafts: list[SegmentDraft] = []
    for block_index, block in enumerate(document.blocks):
        texts = _block_texts(
            block, min_chars=min_chars, max_chars=max_chars, max_sentences=max_sentences
        )
        for position, text in enumerate(texts):
            metadata = dict(block.metadata)
            metadata.update(
                block_index=block_index,
                block_position=position,
                char_count=len(text),
            )
            drafts.append(
                SegmentDraft(
                    text=text,
                    source_type=block.source_type or document.source_type,
                    ordinal=len(drafts),
                    page=block.page,
                    start_time=block.start_time,
                    end_time=block.end_time,
                    metadata=metadata,
                )
            )

    if not drafts:
        raise SegmentationError(
            "input produced no usable text segments",
            details={"filename": document.filename, "block_count": len(document.blocks)},
        )
    return drafts
