"""Input adapters.

Each adapter turns one kind of input into normalized text blocks. None of
them import SQLAlchemy or touch a database session.
"""

from app.ingestion.adapters.csv import CSVAdapter
from app.ingestion.adapters.docx import DocxAdapter
from app.ingestion.adapters.html import HTMLAdapter
from app.ingestion.adapters.json import JSONAdapter
from app.ingestion.adapters.markdown import MarkdownAdapter
from app.ingestion.adapters.paste import PasteAdapter
from app.ingestion.adapters.pdf import PDFAdapter
from app.ingestion.adapters.transcript import TranscriptAdapter
from app.ingestion.adapters.txt import TxtAdapter
from app.ingestion.adapters.walkthrough import WalkthroughAdapter
from app.ingestion.adapters.xlsx import XLSXAdapter

__all__ = [
    "CSVAdapter",
    "DocxAdapter",
    "HTMLAdapter",
    "JSONAdapter",
    "MarkdownAdapter",
    "PDFAdapter",
    "PasteAdapter",
    "TranscriptAdapter",
    "TxtAdapter",
    "WalkthroughAdapter",
    "XLSXAdapter",
]
