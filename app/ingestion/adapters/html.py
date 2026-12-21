"""HTML adapter.

HTML arrives here as a *specification* — an exported requirements page, a saved
screen, a design document — not as a page to render. What matters is the
structure that carries meaning and the attributes a test can act on, and what
does not is the markup that carries presentation.

**Built on `html.parser` from the standard library**, not on an HTML5 tree
builder. The project's own rule is that adding a format means adding one
adapter and nothing else changes; `lxml` is present only because python-docx
depends on it, and building on a transitive dependency is how a dependency
becomes load-bearing by accident. The parser is lenient about malformed markup,
which is what a real exported page needs.

**Blocks produced**, each carrying the heading it sits under so a citation can
say which section it came from:

| Block | Why it is its own block |
|---|---|
| `title` | The document's own name |
| `heading` (h1-h6) | Section structure, with its level |
| `paragraph` | Prose, segmented into sentences as usual |
| `list_item` | One claim, atomic — the same reasoning as the Markdown adapter |
| `table_header` / `table_row` | Atomic and self-describing, as in the CSV adapter |
| `form_field` | **The reason this adapter is worth having** |

**Form fields are the point.** A requirements page's `<input name="email"
type="email" required maxlength="254">` states a field, its type, that it is
mandatory and its bound — four testable facts that prose about the same screen
usually leaves implicit. Each control becomes one atomic block naming its label,
type, name, placeholder and validation attributes, so flow reconstruction sees
the field rather than inferring it.

**What is discarded, and why that is safe.** `<script>`, `<style>`,
`<noscript>`, `<template>`, `<svg>` and comments never become text: a minified
bundle inside a requirements page is not a requirement, and letting it through
would hand a model thousands of tokens of JavaScript to reason about as though
it were a specification. Everything dropped is dropped by *element*, never by
heuristics over the text, so what survives is predictable.

**Traceability.** Every block records `line_number` from the parser's own
position, and form fields additionally record the element and its identifying
attributes, so evidence resolves to a position and a control a reader can find
in the source.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser
from typing import Any

from app.core.errors import AdapterError
from app.ingestion.base import NormalizedDocument, RawInput, TextBlock
from app.ingestion.limits import check_html_element_count, check_html_size
from app.ingestion.normalize import collapse_lines, decode_text, normalize_text
from app.schemas.enums import SourceType

HTML_SUFFIXES = frozenset({".html", ".htm", ".xhtml"})
HTML_MEDIA_TYPES = frozenset({"text/html", "application/xhtml+xml"})

#: Elements whose *content* is never text. Dropped wholesale, children included.
SKIPPED_ELEMENTS = frozenset(
    {"script", "style", "noscript", "template", "svg", "math", "head", "iframe", "object"}
)
#: Inside `<head>` these still matter, so they are read before the skip applies.
_HEAD_TEXT_ELEMENTS = frozenset({"title"})

HEADINGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
#: Elements that end the current text run without producing a block of their own.
_BLOCK_BOUNDARIES = frozenset(
    {"div", "section", "article", "main", "header", "footer", "nav", "aside", "br", "hr"}
)
_LIST_ITEMS = frozenset({"li", "dt", "dd"})
_PARAGRAPHS = frozenset({"p", "blockquote", "figcaption", "pre", "address"})

#: Form controls, and the attributes worth keeping from each. `value` is kept
#: for a button (it is the label) and for an option (it is the choice), and
#: deliberately not for a text input, where it would be sample data.
_FORM_ELEMENTS = frozenset({"input", "select", "textarea", "button", "option"})
_FORM_ATTRIBUTES = (
    "name",
    "id",
    "type",
    "placeholder",
    "required",
    "readonly",
    "disabled",
    "checked",
    "multiple",
    "minlength",
    "maxlength",
    "min",
    "max",
    "step",
    "pattern",
    "autocomplete",
    "aria-label",
    "aria-labelledby",
    "aria-describedby",
    "aria-required",
    "role",
    "data-testid",
)
#: Attributes present with no value (`required`) rather than `required="true"`.
_BOOLEAN_ATTRIBUTES = frozenset(
    {"required", "readonly", "disabled", "checked", "multiple", "autofocus"}
)

_WHITESPACE = re.compile(r"[ \t\f\v]+")


def _clean(text: str) -> str:
    """Collapse runs of whitespace without touching line structure yet."""
    return _WHITESPACE.sub(" ", text)


class _Collector(HTMLParser):
    """Walks the document once, emitting one block per meaningful element.

    `convert_charrefs=True` (the default) turns entities into characters as they
    are read, so `&amp;` never reaches a segment as markup.
    """

    def __init__(self, *, filename: str) -> None:
        super().__init__(convert_charrefs=True)
        self.filename = filename
        self.blocks: list[TextBlock] = []
        self.element_count = 0
        self.title: str | None = None

        self._skip_depth = 0
        self._skip_tag: str | None = None
        self._text: list[str] = []
        self._text_line = 1
        self._context: str | None = None
        self._context_line = 1
        self._heading: str | None = None
        self._heading_level = 0
        self._item_index = 0

        # Tables: the first row of a table becomes its header, and every later
        # row is rendered against it.
        self._table_depth = 0
        self._headers: list[list[str]] = []
        self._row: list[str] = []
        self._row_line = 1
        self._row_index = 0
        self._in_cell = False
        self._cell_is_header = False

        # `<label for=...>` and `<label>…<input></label>` both name a control.
        self._label_for: str | None = None
        self._label_text: list[str] = []
        self._in_label = False
        self._labels: dict[str, str] = {}
        self._pending_fields: list[dict[str, Any]] = []
        #: How many fields existed when the open `<label>` started, so the ones
        #: it wraps can be given its text when it closes.
        self._label_field_start = 0
        #: The pending field for the `<button>` currently open; its own text is
        #: its label, and that text only exists once the element closes.
        self._button_field: int | None = None

    # --- helpers ----------------------------------------------------------

    def _metadata(self, block_type: str, line: int, **extra: Any) -> dict[str, Any]:
        data: dict[str, Any] = {"block_type": block_type, "line_number": line}
        if self._heading is not None:
            data["heading"] = self._heading
            data["heading_level"] = self._heading_level
        data.update(extra)
        return data

    def _emit(self, text: str, *, block_type: str, line: int, atomic: bool, **extra: Any) -> None:
        cleaned = collapse_lines(_clean(text)).strip()
        if not cleaned:
            return
        self.blocks.append(
            TextBlock(
                text=cleaned,
                atomic=atomic,
                metadata=self._metadata(block_type, line, **extra),
            )
        )

    def _flush_text(self) -> None:
        """End the current text run, emitting it as whatever opened it."""
        text = "".join(self._text)
        self._text = []
        context = self._context
        line = self._text_line
        self._context = None
        if not text.strip():
            return

        if context in HEADINGS:
            self._heading = collapse_lines(_clean(text)).strip()
            self._heading_level = int(context[1])
            self._item_index = 0
            # Emitted with the heading it *is*, not the one above it.
            self.blocks.append(
                TextBlock(
                    text=self._heading,
                    atomic=True,
                    metadata={
                        "block_type": "heading",
                        "line_number": line,
                        "heading": self._heading,
                        "heading_level": self._heading_level,
                    },
                )
            )
            return

        if context in _LIST_ITEMS:
            self._emit(
                text,
                block_type="list_item",
                line=line,
                atomic=True,
                item_index=self._item_index,
                element=context,
            )
            self._item_index += 1
            return

        self._item_index = 0
        self._emit(text, block_type="paragraph", line=line, atomic=False, element=context or "text")

    def _open_text(self, tag: str) -> None:
        self._flush_text()
        self._context = tag
        self._text_line = self.getpos()[0]

    # --- form controls ----------------------------------------------------

    def _record_field(self, tag: str, attrs: dict[str, str | None]) -> None:
        """One control, held until labels are known, then emitted in order."""
        kept: dict[str, str] = {}
        for key in _FORM_ATTRIBUTES:
            if key not in attrs:
                continue
            value = attrs[key]
            if key in _BOOLEAN_ATTRIBUTES:
                # `required` and `required=""` both mean required;
                # `required="false"` is the one spelling that does not.
                kept[key] = "false" if (value or "").strip().lower() == "false" else "true"
            elif value is not None and value.strip():
                kept[key] = _clean(value).strip()
        self._pending_fields.append(
            {
                "element": tag,
                "attributes": kept,
                "line": self.getpos()[0],
                "heading": self._heading,
                "heading_level": self._heading_level,
                "position": len(self.blocks),
                "inline_label": collapse_lines(_clean("".join(self._label_text))).strip()
                if self._in_label
                else "",
            }
        )

    def _field_text(self, field: dict[str, Any]) -> str:
        """A control rendered as the facts it states, in a fixed order."""
        attributes: dict[str, str] = field["attributes"]
        label = field["inline_label"] or self._labels.get(attributes.get("id", ""), "")
        parts = [f"Form field ({field['element']})"]
        if label:
            parts.append(f"label: {label}")
        elif attributes.get("aria-label"):
            parts.append(f"label: {attributes['aria-label']}")
        for key in ("name", "type", "placeholder"):
            if attributes.get(key):
                parts.append(f"{key}: {attributes[key]}")
        constraints = [
            f"{key}: {attributes[key]}"
            for key in (
                "required",
                "readonly",
                "disabled",
                "multiple",
                "minlength",
                "maxlength",
                "min",
                "max",
                "step",
                "pattern",
            )
            if attributes.get(key) and attributes[key] != "false"
        ]
        if constraints:
            parts.append("constraints: " + ", ".join(constraints))
        return " | ".join(parts)

    def finish(self) -> None:
        """Emit held form fields now that every `<label for=...>` is known."""
        self._flush_text()
        if not self._pending_fields:
            return
        # Inserted at the position each field held, so document order survives.
        for field in reversed(self._pending_fields):
            text = self._field_text(field)
            if not text:
                continue
            metadata: dict[str, Any] = {
                "block_type": "form_field",
                "line_number": field["line"],
                "element": field["element"],
                "attributes": field["attributes"],
            }
            if field["heading"] is not None:
                metadata["heading"] = field["heading"]
                metadata["heading_level"] = field["heading_level"]
            self.blocks.insert(
                field["position"],
                TextBlock(text=text, atomic=True, metadata=metadata),
            )
        self._pending_fields = []

    # --- HTMLParser hooks --------------------------------------------------

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.element_count += 1
        if self.element_count % 4096 == 0:
            check_html_element_count(self.element_count, filename=self.filename)

        if self._skip_depth:
            if tag == self._skip_tag:
                self._skip_depth += 1
            return

        attributes = dict(attrs)

        if tag in SKIPPED_ELEMENTS and tag not in _HEAD_TEXT_ELEMENTS:
            # `<head>` is skipped for its content but `<title>` inside it is not,
            # so head is entered rather than skipped and title handled below.
            if tag == "head":
                return
            self._flush_text()
            self._skip_depth = 1
            self._skip_tag = tag
            return

        if tag == "title":
            self._open_text("title")
            return

        if tag == "table":
            self._flush_text()
            self._table_depth += 1
            self._headers.append([])
            self._row_index = 0
            return

        if tag == "tr" and self._table_depth:
            self._flush_text()
            self._row = []
            self._row_line = self.getpos()[0]
            return

        if tag in {"td", "th"} and self._table_depth:
            self._flush_text()
            self._in_cell = True
            self._cell_is_header = tag == "th"
            self._text_line = self.getpos()[0]
            return

        if tag == "label":
            self._flush_text()
            self._in_label = True
            self._label_text = []
            self._label_for = attributes.get("for")
            self._label_field_start = len(self._pending_fields)
            return

        if tag in _FORM_ELEMENTS:
            if tag == "option":
                # An option's text is its label; captured as text and attached
                # by `handle_endtag`.
                self._open_text("option")
                return
            self._record_field(tag, attributes)
            if tag == "button":
                # A button's label is its own content, which does not exist
                # until `</button>`. Captured as text so it becomes the
                # button's label rather than a stray paragraph beside it.
                self._button_field = len(self._pending_fields) - 1
                self._open_text("button")
            return

        if tag in HEADINGS or tag in _PARAGRAPHS or tag in _LIST_ITEMS:
            self._open_text(tag)
            return

        if tag in _BLOCK_BOUNDARIES:
            self._flush_text()
            return

    def handle_endtag(self, tag: str) -> None:
        if self._skip_depth:
            if tag == self._skip_tag:
                self._skip_depth -= 1
                if self._skip_depth == 0:
                    self._skip_tag = None
            return

        if tag == "title":
            self.title = collapse_lines(_clean("".join(self._text))).strip()
            self._text = []
            self._context = None
            if self.title:
                self.blocks.append(
                    TextBlock(
                        text=self.title,
                        atomic=True,
                        metadata={
                            "block_type": "title",
                            "line_number": self._text_line,
                        },
                    )
                )
            return

        if tag in {"td", "th"} and self._table_depth:
            cell = collapse_lines(_clean("".join(self._text))).strip()
            self._text = []
            self._context = None
            self._row.append(cell)
            if self._cell_is_header and self._headers:
                self._headers[-1].append(cell)
            self._in_cell = False
            return

        if tag == "tr" and self._table_depth:
            self._emit_row()
            return

        if tag == "table" and self._table_depth:
            self._table_depth -= 1
            if self._headers:
                self._headers.pop()
            return

        if tag == "label":
            label = collapse_lines(_clean("".join(self._label_text))).strip()
            if self._label_for and label:
                self._labels[self._label_for] = label
            if label:
                # `<label><input> This is a gift</label>`: the control sits
                # inside the label, so its text is only known now. Applied to
                # every field the label wrapped that has no label of its own.
                for field in self._pending_fields[self._label_field_start :]:
                    if not field["inline_label"]:
                        field["inline_label"] = label
            self._in_label = False
            self._label_text = []
            self._label_for = None
            self._label_field_start = len(self._pending_fields)
            self._text = []
            self._context = None
            return

        if tag == "button":
            caption = collapse_lines(_clean("".join(self._text))).strip()
            self._text = []
            self._context = None
            if caption and self._button_field is not None:
                field = self._pending_fields[self._button_field]
                if not field["inline_label"]:
                    field["inline_label"] = caption
            self._button_field = None
            return

        if tag == "option":
            choice = collapse_lines(_clean("".join(self._text))).strip()
            self._text = []
            self._context = None
            if choice:
                self._emit(
                    f"Option: {choice}",
                    block_type="form_option",
                    line=self._text_line,
                    atomic=True,
                    element="option",
                )
            return

        if tag in HEADINGS or tag in _PARAGRAPHS or tag in _LIST_ITEMS:
            self._flush_text()
            return

        if tag in {"ul", "ol", "dl", "form"} | _BLOCK_BOUNDARIES:
            self._flush_text()
            self._item_index = 0

    def _emit_row(self) -> None:
        """One table row, rendered against its table's header row."""
        values = [v for v in self._row]
        self._row = []
        if not any(v.strip() for v in values):
            return
        headers = self._headers[-1] if self._headers else []
        is_header_row = bool(headers) and values == headers

        if is_header_row:
            self._emit(
                "Columns: " + " | ".join(v for v in values if v.strip()),
                block_type="table_header",
                line=self._row_line,
                atomic=True,
                columns=values,
                column_count=len(values),
            )
            return

        self._row_index += 1
        if headers:
            parts = [
                f"{headers[i] if i < len(headers) and headers[i] else f'column_{i + 1}'}: {value}"
                for i, value in enumerate(values)
                if value.strip()
            ]
        else:
            parts = [value for value in values if value.strip()]
        self._emit(
            " | ".join(parts),
            block_type="table_row",
            line=self._row_line,
            atomic=True,
            row_number=self._row_index,
            columns=headers or None,
        )

    def handle_data(self, data: str) -> None:
        if self._skip_depth or not data:
            return
        if self._in_label:
            self._label_text.append(data)
            if not self._in_cell and self._context is None:
                return
        if self._context is None and not self._in_cell:
            if not data.strip():
                return
            # Loose text directly inside a container, e.g. `<div>Rule: …</div>`.
            self._context = "text"
            self._text_line = self.getpos()[0]
        self._text.append(data)

    def handle_comment(self, data: str) -> None:
        """Markup, never content: a comment is not a requirement."""
        return

    def error(self, message: str) -> None:  # pragma: no cover - Python 3.9 API
        return


class HTMLAdapter:
    """Structure-preserving extraction: headings, lists, tables and form fields."""

    name = "html"
    source_type = SourceType.HTML

    def can_handle(self, raw: RawInput) -> bool:
        if raw.suffix in HTML_SUFFIXES:
            return True
        if raw.media_type in HTML_MEDIA_TYPES:
            return True
        return raw.declared_type is SourceType.HTML

    def normalize(self, raw: RawInput) -> NormalizedDocument:
        check_html_size(raw.content, filename=raw.name)
        text, encoding = decode_text(raw.content)
        normalized = normalize_text(text)
        if not normalized.strip():
            raise AdapterError(
                "the HTML document is empty",
                details={"filename": raw.name, "adapter": self.name},
            )

        collector = _Collector(filename=raw.name)
        try:
            collector.feed(normalized)
            collector.close()
        except AdapterError:
            raise
        except Exception as exc:
            raise AdapterError(
                "the HTML document could not be parsed",
                details={
                    "filename": raw.name,
                    "adapter": self.name,
                    "reason": type(exc).__name__,
                },
            ) from exc
        collector.finish()
        check_html_element_count(collector.element_count, filename=raw.name)

        if not collector.blocks:
            raise AdapterError(
                "the HTML document contains no readable content outside scripts and styles",
                details={
                    "filename": raw.name,
                    "adapter": self.name,
                    "element_count": collector.element_count,
                },
            )

        counts: dict[str, int] = {}
        for block in collector.blocks:
            key = str(block.metadata.get("block_type", "unknown"))
            counts[key] = counts.get(key, 0) + 1

        metadata: dict[str, Any] = {
            "adapter": self.name,
            "encoding": encoding,
            "character_count": len(normalized),
            "element_count": collector.element_count,
            "block_counts": counts,
            **raw.metadata,
        }
        if collector.title:
            metadata["title"] = collector.title

        return NormalizedDocument(
            source_type=self.source_type,
            filename=raw.name,
            blocks=collector.blocks,
            metadata=metadata,
        )
