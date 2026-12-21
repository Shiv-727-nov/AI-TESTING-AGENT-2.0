"""Input ingestion (M2).

    RawInput -> InputAdapter -> NormalizedDocument -> segmentation -> SourceSegment rows

Adapters (`app.ingestion.adapters`) are pure text processing; only
`app.ingestion.service` touches the database.

`IngestionService` and `IngestionResult` are imported lazily so that importing
an adapter — or the segmenter — does not pull in SQLAlchemy and the ORM.
"""

from typing import TYPE_CHECKING, Any

from app.ingestion.base import InputAdapter, NormalizedDocument, RawInput, TextBlock
from app.ingestion.registry import AdapterRegistry, default_registry
from app.ingestion.segmentation import SegmentDraft, segment_document, split_sentences

if TYPE_CHECKING:
    from app.ingestion.service import IngestionResult, IngestionService

_DB_AWARE = frozenset({"IngestionResult", "IngestionService"})

__all__ = [
    "AdapterRegistry",
    "IngestionResult",
    "IngestionService",
    "InputAdapter",
    "NormalizedDocument",
    "RawInput",
    "SegmentDraft",
    "TextBlock",
    "default_registry",
    "segment_document",
    "split_sentences",
]


def __getattr__(name: str) -> Any:
    """Load the DB-aware service on first use (PEP 562)."""
    if name in _DB_AWARE:
        from app.ingestion import service

        return getattr(service, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
