"""Audio transcription (M2 input layer).

    audio bytes -> AudioTranscriber -> TranscriptionResult -> utterance blocks
      -> segmentation -> SourceSegment rows

A separate capability from flow reconstruction, and deliberately *not* built on
`app.llm.base.LLMProvider`: that seam takes a prompt and returns a Pydantic
model constrained by a JSON schema, which is the wrong contract for "here are
some bytes, tell me what was said and when". It does reuse the same Gemini
client construction, so there is exactly one API-key mechanism in the project.

The concrete provider is imported lazily, so importing this package pulls in no
vendor SDK.
"""

from typing import TYPE_CHECKING, Any

from app.transcription.base import AudioTranscriber, TranscriptionError
from app.transcription.models import (
    LanguageHint,
    TranscriptionResult,
    Utterance,
)

if TYPE_CHECKING:
    from app.transcription.gemini import GeminiTranscriber

_VENDOR = frozenset({"GeminiTranscriber"})

__all__ = [
    "AudioTranscriber",
    "GeminiTranscriber",
    "LanguageHint",
    "TranscriptionError",
    "TranscriptionResult",
    "Utterance",
]


def __getattr__(name: str) -> Any:
    """Load the vendor-backed transcriber on first use (PEP 562)."""
    if name in _VENDOR:
        from app.transcription import gemini

        return getattr(gemini, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
