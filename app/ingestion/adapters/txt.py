"""Plain text (.txt) adapter."""

from app.core.errors import AdapterError
from app.ingestion.base import NormalizedDocument, RawInput, TextBlock
from app.ingestion.normalize import collapse_lines, decode_text, normalize_text, split_paragraphs
from app.schemas.enums import SourceType

TEXT_SUFFIXES = frozenset({".txt", ".text", ".log"})


class TxtAdapter:
    """One block per paragraph, wrapped lines joined back together."""

    name = "txt"
    source_type = SourceType.TEXT

    def can_handle(self, raw: RawInput) -> bool:
        if raw.suffix in TEXT_SUFFIXES:
            return True
        if raw.media_type == "text/plain":
            return True
        return raw.declared_type is SourceType.TEXT and raw.suffix == ""

    def normalize(self, raw: RawInput) -> NormalizedDocument:
        text, encoding = decode_text(raw.content)
        normalized = normalize_text(text)
        blocks = [
            TextBlock(text=collapse_lines(paragraph), metadata={"paragraph_index": index})
            for index, paragraph in enumerate(split_paragraphs(normalized))
        ]
        if not blocks:
            # Refused here, as every document adapter refuses its own empty
            # input, rather than one layer later as a segmentation failure.
            raise AdapterError(
                "the text file contains no text",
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
