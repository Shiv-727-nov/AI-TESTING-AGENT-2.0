"""Ingestion interfaces shared by every adapter.

The ingestion pipeline is::

    RawInput -> InputAdapter -> NormalizedDocument -> segmentation -> SourceSegment rows

Adapters deal only with bytes and text: they never import SQLAlchemy and never
touch a session. Persistence lives in `app.ingestion.service`.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from app.schemas.enums import SourceType


@dataclass(frozen=True)
class RawInput:
    """One thing to ingest, before any adapter has looked at it."""

    name: str
    content: bytes | str
    #: Caller's declaration of what this is; takes precedence over sniffing.
    declared_type: SourceType | None = None
    media_type: str | None = None
    #: Caller context (upload id, speaker map, ...) merged into document metadata.
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def suffix(self) -> str:
        """Lowercased file extension including the dot, or "" if there is none."""
        return Path(self.name).suffix.lower()

    @property
    def is_text(self) -> bool:
        return isinstance(self.content, str)

    @classmethod
    def from_text(
        cls,
        text: str,
        *,
        name: str = "pasted-text.txt",
        declared_type: SourceType | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> "RawInput":
        return cls(
            name=name,
            content=text,
            declared_type=declared_type,
            metadata=dict(metadata or {}),
        )

    @classmethod
    def from_path(
        cls,
        path: str | Path,
        *,
        declared_type: SourceType | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> "RawInput":
        p = Path(path)
        return cls(
            name=p.name,
            content=p.read_bytes(),
            declared_type=declared_type,
            metadata=dict(metadata or {}),
        )


@dataclass(frozen=True)
class TextBlock:
    """A pre-segmentation unit of normalized text: a paragraph, page or utterance.

    Blocks are never merged with each other, so page numbers, timings and
    per-block metadata survive segmentation intact.
    """

    text: str
    page: int | None = None
    start_time: float | None = None
    end_time: float | None = None
    #: Overrides the document's source type (used by structured JSON input).
    source_type: SourceType | None = None
    #: Keep whole where possible — code blocks, table rows, short utterances.
    atomic: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class NormalizedDocument:
    """What an adapter produces from a `RawInput`."""

    source_type: SourceType
    filename: str
    blocks: list[TextBlock]
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class InputAdapter(Protocol):
    """Turns one kind of input into normalized text blocks."""

    #: Stable adapter name, recorded in document metadata.
    name: str
    #: The source type this adapter produces.
    source_type: SourceType

    def can_handle(self, raw: RawInput) -> bool:
        """Whether this adapter should handle `raw`."""
        ...

    def normalize(self, raw: RawInput) -> NormalizedDocument:
        """Extract and normalize `raw`, raising `AdapterError` if it cannot."""
        ...
