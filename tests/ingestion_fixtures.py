"""Builders for real PDF and DOCX bytes, so ingestion tests parse real files."""

from collections.abc import Sequence
from io import BytesIO


def _escape_pdf_text(text: str) -> str:
    return text.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")


def make_pdf_bytes(pages: Sequence[str]) -> bytes:
    """Build a minimal, valid single-font PDF with one text block per page.

    Written by hand (with a correct xref table) rather than with a PDF
    authoring library, so the tests need no extra dependency.
    """
    if not pages:
        raise ValueError("a PDF needs at least one page")

    page_count = len(pages)
    page_object_numbers = [3 + 2 * i for i in range(page_count)]
    content_object_numbers = [4 + 2 * i for i in range(page_count)]
    font_object_number = 3 + 2 * page_count

    kids = " ".join(f"{number} 0 R" for number in page_object_numbers)
    objects: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {page_count} >>".encode(),
    ]

    for index, page_text in enumerate(pages):
        parts = ["BT", "/F1 12 Tf", "14 TL", "72 720 Td"]
        for line in page_text.split("\n"):
            parts.append(f"({_escape_pdf_text(line)}) Tj")
            parts.append("T*")
        parts.append("ET")
        stream = "\n".join(parts).encode("latin-1", "replace")

        objects.append(
            (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Contents {content_object_numbers[index]} 0 R "
                f"/Resources << /Font << /F1 {font_object_number} 0 R >> >> >>"
            ).encode()
        )
        objects.append(
            b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream"
        )

    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"

    xref_offset = len(out)
    size = len(objects) + 1
    out += f"xref\n0 {size}\n".encode()
    out += b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n".encode()
    return bytes(out)


def make_docx_bytes(
    paragraphs: Sequence[str | tuple[str, str | None]] = (),
    *,
    table_rows: Sequence[Sequence[str]] = (),
) -> bytes:
    """Build a real .docx. Paragraphs may be plain strings or (text, style)."""
    import docx

    document = docx.Document()
    for item in paragraphs:
        text, style = item if isinstance(item, tuple) else (item, None)
        document.add_paragraph(text, style=style)

    if table_rows:
        table = document.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for row_index, row in enumerate(table_rows):
            for cell_index, value in enumerate(row):
                table.rows[row_index].cells[cell_index].text = value

    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()
