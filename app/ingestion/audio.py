"""Audio input: recognition and transcript-to-blocks conversion.

Pure Python — no vendor SDK, no network, no database. Transcription itself is a
network call, so it cannot live in an adapter: adapters are pure functions of
bytes. Audio is therefore split exactly the way the live walkthrough is, and
this module is the pure half:

    audio bytes -> (AudioTranscriber, elsewhere) -> TranscriptionResult
      -> normalized_document_from_transcription()  [here]
      -> segmentation -> SourceSegment rows

`source_type` is `AUDIO`, which the enum already has, so no migration.

**One block per utterance, atomic.** An utterance is one thing somebody said —
one citable claim — so segmentation keeps it whole rather than splitting it into
sentences. That is the same treatment DOCX table rows, Markdown list items and
walkthrough observations get, and it matters more here: splitting an utterance
would leave half of it carrying the timestamp and speaker of the whole.

**Nothing is translated.** The utterance text is persisted exactly as the
provider reported it, in its original language and script, because a
`source_ref` must point at words that were actually spoken.
"""

from pathlib import Path
from typing import Any

from app.core.errors import AdapterError
from app.ingestion.base import NormalizedDocument, RawInput, TextBlock
from app.schemas.enums import SourceType
from app.transcription.models import TranscriptionResult

#: Audio containers the Gemini API accepts as inline data. No transcoding and
#: no FFmpeg: the bytes are passed through with their media type.
AUDIO_MEDIA_TYPES: dict[str, str] = {
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
    ".mp4": "audio/mp4",
    ".aac": "audio/aac",
    ".ogg": "audio/ogg",
    ".opus": "audio/ogg",
    ".flac": "audio/flac",
    ".aiff": "audio/aiff",
    ".aif": "audio/aiff",
}

#: Media types accepted when the caller supplies one, mapped to what the API
#: expects. Browsers report several spellings for the same container.
_MEDIA_TYPE_ALIASES: dict[str, str] = {
    "audio/mp3": "audio/mpeg",
    "audio/mpeg": "audio/mpeg",
    "audio/mpeg3": "audio/mpeg",
    "audio/x-mpeg-3": "audio/mpeg",
    "audio/wav": "audio/wav",
    "audio/wave": "audio/wav",
    "audio/x-wav": "audio/wav",
    "audio/vnd.wave": "audio/wav",
    "audio/mp4": "audio/mp4",
    "audio/x-m4a": "audio/mp4",
    "audio/aac": "audio/aac",
    "audio/ogg": "audio/ogg",
    "audio/opus": "audio/ogg",
    "audio/flac": "audio/flac",
    "audio/x-flac": "audio/flac",
    "audio/aiff": "audio/aiff",
    "audio/x-aiff": "audio/aiff",
}


def audio_media_type(raw: RawInput) -> str | None:
    """The media type to transcribe `raw` as, or None if it is not audio.

    The caller's declared media type wins when it is one we recognise, because
    a browser knows more about the upload than its filename does; otherwise the
    extension decides.
    """
    declared = (raw.media_type or "").strip().lower()
    if declared in _MEDIA_TYPE_ALIASES:
        return _MEDIA_TYPE_ALIASES[declared]
    return AUDIO_MEDIA_TYPES.get(Path(raw.name).suffix.lower())


def is_audio_input(raw: RawInput) -> bool:
    """Whether this upload should go down the transcription path.

    Checked by the caller *before* adapter selection: audio has no adapter,
    because transcribing is not pure.
    """
    if raw.declared_type is SourceType.AUDIO:
        return True
    return audio_media_type(raw) is not None


def require_audio_media_type(raw: RawInput) -> str:
    """`audio_media_type`, or a readable failure naming what is supported."""
    media_type = audio_media_type(raw)
    if media_type is None:
        raise AdapterError(
            "unsupported audio format",
            details={
                "filename": raw.name,
                "media_type": raw.media_type,
                "supported_extensions": sorted(AUDIO_MEDIA_TYPES),
            },
        )
    return media_type


def _utterance_metadata(result: TranscriptionResult, index: int) -> dict[str, Any]:
    utterance = result.utterances[index]
    metadata: dict[str, Any] = {
        "input_format": "audio",
        "utterance_index": utterance.index,
        "transcription_provider": result.provider,
        "transcription_model": result.model,
        "language_hint": result.language_hint.value,
    }
    # Only what the provider actually reported — a null speaker or language is
    # left out rather than filled with a guess.
    if utterance.speaker is not None:
        metadata["speaker"] = utterance.speaker
    if utterance.language is not None:
        metadata["language"] = utterance.language
    elif result.language is not None:
        # Fall back to the dominant language, marked so the distinction between
        # "detected here" and "detected overall" is not lost.
        metadata["language"] = result.language
        metadata["language_scope"] = "document"
    return metadata


def normalized_document_from_transcription(
    result: TranscriptionResult,
    *,
    filename: str,
    metadata: dict[str, Any] | None = None,
) -> NormalizedDocument:
    """One atomic block per utterance, in the order they were spoken.

    Raises `AdapterError` when the transcription carries no usable text, so an
    empty result fails before anything is written — the same contract every
    adapter has.
    """
    blocks = [
        TextBlock(
            # Verbatim: never re-wrapped, never translated, never tidied.
            text=utterance.text,
            start_time=utterance.start_time,
            end_time=utterance.end_time,
            atomic=True,
            metadata=_utterance_metadata(result, index),
        )
        for index, utterance in enumerate(result.utterances)
        if utterance.text.strip()
    ]
    if not blocks:
        raise AdapterError(
            "the transcription contains no usable text",
            details={"filename": filename, "utterance_count": len(result.utterances)},
        )

    document_metadata: dict[str, Any] = {
        "adapter": "audio",
        "input_format": "audio",
        "transcription_provider": result.provider,
        "transcription_model": result.model,
        "language_hint": result.language_hint.value,
        "utterance_count": len(result.utterances),
        "timed_utterance_count": result.timed_count(),
        "speakers": result.speakers(),
        "languages": result.languages(),
        **result.metadata,
        **(metadata or {}),
    }
    if result.language is not None:
        document_metadata["language"] = result.language

    return NormalizedDocument(
        source_type=SourceType.AUDIO,
        filename=filename,
        blocks=blocks,
        metadata=document_metadata,
    )
