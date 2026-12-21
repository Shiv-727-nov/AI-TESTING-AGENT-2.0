"""Transcription contracts.

Pure Pydantic — no vendor SDK, no network, no database. A `TranscriptionResult`
is what any provider must produce, and it is the only thing the ingestion layer
knows about.

**The transcript is the source material.** Whatever the speaker said, in
whatever language, is what gets persisted as `SourceSegment.text`. Nothing here
translates: a Tamil utterance stays Tamil, and code-switched Hindi/English stays
mixed. Translating would make a citation point at words nobody spoke, which the
traceability contract in `docs/ARCHITECTURE.md` cannot tolerate.
"""

from enum import StrEnum
from typing import Any, Self

from pydantic import Field, model_validator

from app.schemas.common import ContractModel, NonEmptyStr


class LanguageHint(StrEnum):
    """What the operator expects to hear, as an *application-level* hint.

    Deliberately not a provider language code. `HINGLISH` in particular is not
    a formal language identifier anywhere — it is conversational Hindi/English
    code-switching, and a provider that was told "hi-IN" would be liable to
    normalise the English away. The hint therefore steers the transcription
    prompt; it never claims to be a standard code.

    `AUTO` sends no hint at all and lets the provider detect.
    """

    AUTO = "auto"
    ENGLISH = "english"
    HINGLISH = "hinglish"
    TAMIL = "tamil"


class Utterance(ContractModel):
    """One spoken stretch, as the provider reported it.

    Times are seconds from the start of the audio. `end_time` is optional
    because a provider may not supply one for the final utterance — an end
    time is never invented, since a fabricated timestamp would be cited as
    evidence.
    """

    index: int = Field(ge=0, description="Position in the audio, from 0.")
    text: NonEmptyStr = Field(
        description="Exactly what was said, in the language it was said in. Never translated."
    )
    start_time: float | None = Field(default=None, ge=0, description="Seconds.")
    end_time: float | None = Field(default=None, ge=0, description="Seconds.")
    speaker: NonEmptyStr | None = Field(
        default=None,
        description="Provider-reported speaker label. Null when unavailable — never invented.",
    )
    language: NonEmptyStr | None = Field(
        default=None,
        description="Provider-detected language for this utterance, when reported.",
    )

    @model_validator(mode="after")
    def _end_not_before_start(self) -> Self:
        if (
            self.start_time is not None
            and self.end_time is not None
            and self.end_time < self.start_time
        ):
            raise ValueError("end_time must be greater than or equal to start_time")
        return self


class TranscriptionResult(ContractModel):
    """A complete transcription of one audio input."""

    utterances: list[Utterance] = Field(min_length=1)
    language: NonEmptyStr | None = Field(
        default=None, description="Dominant language detected across the audio, when reported."
    )
    language_hint: LanguageHint = Field(
        default=LanguageHint.AUTO, description="What the caller asked for."
    )
    provider: NonEmptyStr
    model: NonEmptyStr
    #: Non-sensitive provider echo — token counts, a response id. Never audio,
    #: never a credential.
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_ordering(self) -> Self:
        expected = list(range(len(self.utterances)))
        actual = [u.index for u in self.utterances]
        if actual != expected:
            raise ValueError(f"utterance indexes must be {expected}, got {actual}")
        return self

    def languages(self) -> list[str]:
        """Distinct per-utterance languages, in first-seen order."""
        seen: dict[str, None] = {}
        for utterance in self.utterances:
            if utterance.language:
                seen[utterance.language] = None
        return list(seen)

    def speakers(self) -> list[str]:
        """Distinct speakers, in first-seen order. Empty when none were reported."""
        seen: dict[str, None] = {}
        for utterance in self.utterances:
            if utterance.speaker:
                seen[utterance.speaker] = None
        return list(seen)

    def timed_count(self) -> int:
        return sum(1 for utterance in self.utterances if utterance.start_time is not None)
