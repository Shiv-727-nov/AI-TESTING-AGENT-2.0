"""The transcription seam.

Types and a Protocol only — no vendor SDK, no network, no credential handling.
A concrete transcriber must:

* accept audio bytes plus a media type and return a `TranscriptionResult`,
* raise `TranscriptionError` rather than a vendor exception,
* preserve the spoken wording verbatim, in its original language,
* leave `speaker`, `language` and `end_time` unset rather than guessing.

Kept separate from `app.llm.base.LLMProvider` on purpose. That seam's contract
is "prompt in, schema-constrained Pydantic model out", which says nothing about
bytes, media types or timestamps; bending it around audio would make both
callers worse. The *client* is shared, so there is still one API-key mechanism.
"""

from typing import Protocol, runtime_checkable

from app.core.errors import AppError
from app.transcription.models import LanguageHint, TranscriptionResult


class TranscriptionError(AppError):
    """Audio could not be transcribed.

    Raised by `app.transcription` implementations so callers never catch a
    vendor exception. As with `LLMError`, `details` carries codes, counts and
    setting names — never a credential, and never the audio itself.
    """

    code = "transcription_error"


@runtime_checkable
class AudioTranscriber(Protocol):
    """What every transcription provider must offer the ingestion layer."""

    #: Stable provider name, recorded in document metadata, e.g. "gemini".
    name: str

    def transcribe(
        self,
        *,
        audio: bytes,
        media_type: str,
        language_hint: LanguageHint = LanguageHint.AUTO,
        filename: str | None = None,
    ) -> TranscriptionResult:
        """Transcribe `audio`, preserving the original spoken language.

        `media_type` is the audio MIME type, e.g. `audio/mpeg`. `filename` is
        contextual only — it must never change what is transcribed.

        Raises `TranscriptionError` on any failure, including audio that
        produced no speech at all.
        """
        ...
