"""PDF adapter (pypdf).

One block per paragraph, tagged with its 1-based page number so every segment
can cite the page it came from.
"""

from io import BytesIO

from app.core.errors import AdapterError
from app.ingestion.base import NormalizedDocument, RawInput, TextBlock
from app.ingestion.limits import check_pdf_pages
from app.ingestion.normalize import collapse_lines, normalize_text, split_paragraphs
from app.schemas.enums import SourceType

PDF_MAGIC = b"%PDF-"


class PDFAdapter:
    name = "pdf"
    source_type = SourceType.PDF

    def can_handle(self, raw: RawInput) -> bool:
        if raw.suffix == ".pdf" or raw.media_type == "application/pdf":
            return True
        if raw.declared_type is SourceType.PDF:
            return True
        return isinstance(raw.content, bytes) and raw.content[:5] == PDF_MAGIC

    def normalize(self, raw: RawInput) -> NormalizedDocument:
        if not isinstance(raw.content, bytes):
            raise AdapterError(
                "PDF input must be bytes", details={"filename": raw.name, "adapter": self.name}
            )

        try:
            from pypdf import PdfReader
        except ImportError as exc:  # pragma: no cover - dependency is declared
            raise AdapterError(
                "pypdf is required to read PDF files", details={"adapter": self.name}
            ) from exc

        try:
            reader = PdfReader(BytesIO(raw.content), strict=False)
            if reader.is_encrypted:
                # An empty user password is common for "protected" documents.
                try:
                    reader.decrypt("")
                except Exception as exc:
                    raise AdapterError(
                        "PDF is encrypted and cannot be read",
                        details={"filename": raw.name},
                    ) from exc
            # R-06: count before extracting any page's text, so a huge PDF is refused early.
            check_pdf_pages(len(reader.pages), filename=raw.name)
            pages = list(reader.pages)
        except AdapterError:
            raise
        except Exception as exc:
            raise AdapterError(
                "could not read the PDF file",
                details={"filename": raw.name, "reason": type(exc).__name__},
            ) from exc

        blocks: list[TextBlock] = []
        empty_pages: list[int] = []
        for page_number, page in enumerate(pages, start=1):
            try:
                raw_text = page.extract_text() or ""
            except Exception as exc:
                raise AdapterError(
                    "could not extract text from the PDF",
                    details={
                        "filename": raw.name,
                        "page": page_number,
                        "reason": type(exc).__name__,
                    },
                ) from exc

            normalized = normalize_text(raw_text)
            if not normalized:
                empty_pages.append(page_number)
                continue
            for index, paragraph in enumerate(split_paragraphs(normalized)):
                blocks.append(
                    TextBlock(
                        text=collapse_lines(paragraph),
                        page=page_number,
                        metadata={"page": page_number, "paragraph_index": index},
                    )
                )

        if not blocks:
            raise AdapterError(
                "no extractable text in the PDF — it may be a scan and need OCR",
                details={"filename": raw.name, "page_count": len(pages)},
            )

        return NormalizedDocument(
            source_type=self.source_type,
            filename=raw.name,
            blocks=blocks,
            metadata={
                "adapter": self.name,
                "page_count": len(pages),
                "pages_without_text": empty_pages,
                **raw.metadata,
            },
        )
