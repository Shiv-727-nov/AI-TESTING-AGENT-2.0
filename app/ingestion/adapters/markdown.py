"""Markdown adapter.

Keeps the Markdown text as written — it is source material, not something to
re-render — but records the heading each paragraph sits under, so a citation
can say which section it came from.

**Blocks produced:** one per heading, one per paragraph, one per *list item*,
and one per fenced code block. Headings, list items and code fences are
`atomic`, so segmentation keeps each whole; paragraphs are segmented into
sentences as usual.

**Why list items are atomic.** A list item is one claim, and its marker is
part of it. Collapsed into prose and handed to the generic sentence splitter,
an ordered item breaks apart: `"1. Open the screen 2. Enter the email 3."`
ends on a bare numeral while item 3's text starts the next segment, because
`"3. "` looks exactly like a sentence boundary. One atomic block per item
fixes that structurally rather than by teaching the splitter about numbers,
and it is the same mechanism fenced code already uses. An item's own wrapped
continuation lines are joined, so the marker and its text read as one line.
"""

import re

from app.core.errors import AdapterError
from app.ingestion.base import NormalizedDocument, RawInput, TextBlock
from app.ingestion.normalize import collapse_lines, decode_text, normalize_text
from app.schemas.enums import SourceType

MARKDOWN_SUFFIXES = frozenset({".md", ".markdown", ".mdown", ".mkd"})

_HEADING = re.compile(r"^(?P<level>#{1,6})\s+(?P<title>.+?)\s*#*$")
_FENCE = re.compile(r"^\s*(```|~~~)")
#: A list item: `-`, `*`, `+`, or `1.` / `1)`, then whitespace, then content.
#: Requiring whitespace *and* content keeps `---` (a horizontal rule) and
#: `5.5 million` (a decimal) from reading as markers.
_LIST_ITEM = re.compile(r"^(?P<indent>[ \t]*)(?P<marker>[-*+]|\d{1,9}[.)])[ \t]+(?=\S)")


class MarkdownAdapter:
    """One block per heading, paragraph, list item, or fenced code block."""

    name = "markdown"
    source_type = SourceType.MARKDOWN

    def can_handle(self, raw: RawInput) -> bool:
        if raw.suffix in MARKDOWN_SUFFIXES:
            return True
        if raw.media_type in {"text/markdown", "text/x-markdown"}:
            return True
        return raw.declared_type is SourceType.MARKDOWN

    def normalize(self, raw: RawInput) -> NormalizedDocument:
        text, encoding = decode_text(raw.content)
        normalized = normalize_text(text)

        blocks: list[TextBlock] = []
        heading: str | None = None
        heading_level = 0
        buffer: list[str] = []
        in_code = False
        fence = ""
        #: Set while `buffer` holds a list item, carrying that item's metadata.
        pending_item: dict[str, object] | None = None
        #: Position within the current run of items; reset by any other block.
        item_index = 0

        def flush(*, atomic: bool = False, block_type: str = "paragraph") -> None:
            nonlocal pending_item, item_index
            item = pending_item
            pending_item = None
            if not buffer:
                return
            raw_text = "\n".join(buffer).strip()
            buffer.clear()
            if not raw_text:
                return

            metadata: dict[str, object] = {"block_type": block_type}
            if item is not None:
                # A list item is one claim: atomic so segmentation keeps it
                # whole, and collapsed so its marker and text read as one line.
                atomic = True
                metadata["block_type"] = "list_item"
                metadata.update(item)
            else:
                # Any other block ends the current list run.
                item_index = 0

            if heading is not None:
                metadata["heading"] = heading
                metadata["heading_level"] = heading_level

            blocks.append(
                TextBlock(
                    # Code fences keep their newlines; everything else is
                    # joined into one line, list items included.
                    text=raw_text if (atomic and item is None) else collapse_lines(raw_text),
                    atomic=atomic,
                    metadata=metadata,
                )
            )

        for line in normalized.split("\n"):
            fence_match = _FENCE.match(line)
            if fence_match:
                if in_code and line.strip().startswith(fence):
                    buffer.append(line)
                    flush(atomic=True, block_type="code")
                    in_code = False
                    fence = ""
                elif not in_code:
                    flush()
                    in_code = True
                    fence = fence_match.group(1)
                    buffer.append(line)
                else:
                    buffer.append(line)
                continue

            if in_code:
                buffer.append(line)
                continue

            heading_match = _HEADING.match(line)
            if heading_match:
                flush()
                item_index = 0
                heading = heading_match.group("title").strip()
                heading_level = len(heading_match.group("level"))
                blocks.append(
                    TextBlock(
                        text=heading,
                        atomic=True,
                        metadata={
                            "block_type": "heading",
                            "heading": heading,
                            "heading_level": heading_level,
                        },
                    )
                )
                continue

            list_match = _LIST_ITEM.match(line)
            if list_match:
                # Ends whatever came before — a paragraph, or the previous item.
                flush()
                marker = list_match.group("marker")
                pending_item = {
                    "list_type": "ordered" if marker[-1] in ".)" else "unordered",
                    "marker": marker,
                    "item_index": item_index,
                    "indent": len(list_match.group("indent")),
                }
                item_index += 1
                buffer.append(line)
                continue

            if pending_item is not None:
                # A non-blank line under an item is that item's continuation;
                # a blank line ends it. A blank line between items does not end
                # the *list*, so `item_index` keeps counting.
                if line.strip():
                    buffer.append(line)
                else:
                    flush()
                continue

            if line.strip():
                buffer.append(line)
            else:
                flush()

        flush(atomic=in_code, block_type="code" if in_code else "paragraph")

        if not blocks:
            raise AdapterError(
                "the Markdown file contains no text",
                details={"filename": raw.name, "adapter": self.name},
            )

        return NormalizedDocument(
            source_type=self.source_type,
            filename=raw.name,
            blocks=blocks,
            metadata={
                "adapter": self.name,
                "encoding": encoding,
                "character_count": len(normalized),
                **raw.metadata,
            },
        )
