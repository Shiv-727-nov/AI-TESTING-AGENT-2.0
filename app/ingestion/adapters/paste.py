"""Pasted-text adapter.

The fallback for text typed or pasted into the product: no file, no
extension. Produces `SourceType.TEXT`, tagged `origin: paste` so the segments
can still be traced to how they arrived.
"""

from app.core.errors import AdapterError
from app.ingestion.base import NormalizedDocument, RawInput, TextBlock
from app.ingestion.normalize import collapse_lines, decode_text, normalize_text, split_paragraphs
from app.schemas.enums import SourceType

DEFAULT_PASTE_NAME = "pasted-text.txt"


class PasteAdapter:
    """Last adapter in the registry: accepts any decodable text."""

    name = "paste"
    source_type = SourceType.TEXT

    def can_handle(self, raw: RawInput) -> bool:
        if raw.declared_type is not None and raw.declared_type is not SourceType.TEXT:
            return False
        return raw.is_text or raw.suffix == ""

    def normalize(self, raw: RawInput) -> NormalizedDocument:
        text, encoding = decode_text(raw.content)
        normalized = normalize_text(text)
        blocks = [
            TextBlock(text=collapse_lines(paragraph), metadata={"paragraph_index": index})
            for index, paragraph in enumerate(split_paragraphs(normalized))
        ]
        if not blocks:
            # The fallback adapter, so this is what an empty paste reaches. It
            # is the one case a person is most likely to cause by accident, and
            # it deserves to say so plainly.
            raise AdapterError(
                "there is no text to ingest",
                details={"filename": raw.name or DEFAULT_PASTE_NAME, "adapter": self.name},
            )
        return NormalizedDocument(
            source_type=self.source_type,
            filename=raw.name or DEFAULT_PASTE_NAME,
            blocks=blocks,
            metadata={
                "adapter": self.name,
                "origin": "paste",
                "encoding": encoding,
                "character_count": len(normalized),
                **raw.metadata,
            },
        )
