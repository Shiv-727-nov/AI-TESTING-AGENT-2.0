"""Cross-cutting foundations shared by every pipeline stage.

Holds no business logic: the error hierarchy and the canonical segment-ID
rules that ingestion (M2), flow reconstruction (M3) and test generation (M5)
all depend on.
"""

from app.core.errors import (
    AdapterError,
    AppError,
    LLMError,
    SegmentationError,
    TraceabilityError,
)
from app.core.ids import (
    MAX_SEGMENT_ID_LENGTH,
    ParsedSegmentId,
    doc_short_id,
    is_valid_segment_id,
    make_segment_id,
    parse_segment_id,
)

__all__ = [
    "MAX_SEGMENT_ID_LENGTH",
    "AdapterError",
    "AppError",
    "LLMError",
    "ParsedSegmentId",
    "SegmentationError",
    "TraceabilityError",
    "doc_short_id",
    "is_valid_segment_id",
    "make_segment_id",
    "parse_segment_id",
]
