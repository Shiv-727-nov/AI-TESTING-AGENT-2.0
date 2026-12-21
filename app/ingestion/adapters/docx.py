"""DOCX adapter (python-docx).

One block per paragraph, plus one per table row. Paragraph style names are
kept in metadata so headings remain identifiable downstream.
"""

from io import BytesIO

from app.core.errors import AdapterError
from app.ingestion.base import NormalizedDocument, RawInput, TextBlock
from app.ingestion.limits import check_docx_unpacked_size
from app.ingestion.normalize import collapse_lines, normalize_text
from app.schemas.enums import SourceType

DOCX_MEDIA_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
ZIP_MAGIC = b"PK\x03\x04"


class DocxAdapter:
    name = "docx"
    source_type = SourceType.DOCX

    def can_handle(self, raw: RawInput) -> bool:
        if raw.suffix == ".docx" or raw.media_type == DOCX_MEDIA_TYPE:
            return True
        return raw.declared_type is SourceType.DOCX

    def normalize(self, raw: RawInput) -> NormalizedDocument:
        if not isinstance(raw.content, bytes):
            raise AdapterError(
                "DOCX input must be bytes", details={"filename": raw.name, "adapter": self.name}
            )
        if raw.content[:4] != ZIP_MAGIC:
            raise AdapterError(
                "file is not a DOCX document",
                details={"filename": raw.name, "adapter": self.name},
            )

        # R-06: refuse a zip bomb before python-docx inflates anything.
        check_docx_unpacked_size(raw.content, filename=raw.name)

        try:
            import docx
        except ImportError as exc:  # pragma: no cover - dependency is declared
            raise AdapterError(
                "python-docx is required to read DOCX files", details={"adapter": self.name}
            ) from exc

        try:
            document = docx.Document(BytesIO(raw.content))
            paragraphs = list(document.paragraphs)
            tables = list(document.tables)
        except Exception as exc:
            raise AdapterError(
                "could not read the DOCX file",
                details={"filename": raw.name, "reason": type(exc).__name__},
            ) from exc

        blocks: list[TextBlock] = []
        for index, paragraph in enumerate(paragraphs):
            text = normalize_text(paragraph.text)
            if not text:
                continue
            style = getattr(paragraph.style, "name", None)
            is_heading = bool(style and style.lower().startswith("heading"))
            blocks.append(
                TextBlock(
                    text=collapse_lines(text),
                    atomic=is_heading,
                    metadata={
                        "paragraph_index": index,
                        "style": style,
                        "block_type": "heading" if is_heading else "paragraph",
                    },
                )
            )

        for table_index, table in enumerate(tables):
            for row_index, row in enumerate(table.rows):
                cells = [normalize_text(cell.text) for cell in row.cells]
                text = " | ".join(cell for cell in cells if cell)
                if not text:
                    continue
                blocks.append(
                    TextBlock(
                        text=text,
                        atomic=True,
                        metadata={
                            "block_type": "table_row",
                            "table_index": table_index,
                            "row_index": row_index,
                        },
                    )
                )

        if not blocks:
            raise AdapterError(
                "the DOCX file contains no text",
                details={"filename": raw.name},
            )

        return NormalizedDocument(
            source_type=self.source_type,
            filename=raw.name,
            blocks=blocks,
            metadata={
                "adapter": self.name,
                "paragraph_count": len(paragraphs),
                "table_count": len(tables),
                **raw.metadata,
            },
        )
