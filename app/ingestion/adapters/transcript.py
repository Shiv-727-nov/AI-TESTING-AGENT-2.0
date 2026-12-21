"""Transcript adapter.

Handles plain-text transcripts, with or without timestamps and speakers::

    [00:01:23] Alice: Then I click Sign in.
    00:01:23.500 Alice: Then I click Sign in.
    Alice: Then I click Sign in.
    Then I click Sign in.

Each utterance becomes one block. `start_time` is the parsed timestamp in
seconds, and `end_time` is filled in from the next utterance's start when one
is known, so timings survive into the segments.
"""

import re

from app.ingestion.base import NormalizedDocument, RawInput, TextBlock
from app.ingestion.normalize import decode_text, normalize_text
from app.schemas.enums import SourceType

TRANSCRIPT_SUFFIXES = frozenset({".transcript", ".vtt", ".srt"})

_TIMESTAMP = re.compile(
    r"^\[?\s*(?:(?P<hours>\d{1,2}):)?(?P<minutes>\d{1,2}):(?P<seconds>\d{2})"
    r"(?:[.,](?P<fraction>\d{1,3}))?\s*\]?\s*[-–]?\s*"
)
_SPEAKER = re.compile(r"^(?P<speaker>[A-Za-z0-9][\w .'\-]{0,63}?)\s*:\s+")
#: WebVTT's own speaker form, `<v Ravi>text`. The same provenance the
#: `Speaker:` prefix carries, written the way the format specifies it, so it
#: reaches `source_type`'s catalogue attributes by the same route.
_VOICE_TAG = re.compile(r"^<v\s+(?P<speaker>[^>]{1,64})>\s*", re.IGNORECASE)
_CUE_RANGE = re.compile(r"-->")


class TranscriptAdapter:
    """One block per utterance."""

    name = "transcript"
    source_type = SourceType.TRANSCRIPT

    def can_handle(self, raw: RawInput) -> bool:
        if raw.suffix in TRANSCRIPT_SUFFIXES:
            return True
        return raw.declared_type is SourceType.TRANSCRIPT

    def normalize(self, raw: RawInput) -> NormalizedDocument:
        text, encoding = decode_text(raw.content)
        normalized = normalize_text(text)

        blocks: list[TextBlock] = []
        timed_count = 0
        speakers: list[str] = []

        # A WebVTT/SRT cue puts its timing on its own line and the words on the
        # next, so the range is read and held for the utterance it introduces.
        # It used to be discarded with the rest of the cue furniture, which
        # silently dropped the timing provenance of every `.vtt` and `.srt`
        # file — the one thing those formats carry that a plain transcript does
        # not. An inline timestamp on the text line still wins, because that is
        # the utterance's own stamp rather than the cue's.
        pending_start: float | None = None

        for line in normalized.split("\n"):
            line = line.strip()
            if not line or line.upper() == "WEBVTT" or line.isdigit():
                continue
            if _CUE_RANGE.search(line):
                pending_start, _ = self._take_timestamp(line)
                continue

            start_time, remainder = self._take_timestamp(line)
            if start_time is None:
                start_time, pending_start = pending_start, None
            speaker, body = self._take_speaker(remainder)
            if not body:
                continue

            if start_time is not None:
                timed_count += 1
            if speaker and speaker not in speakers:
                speakers.append(speaker)

            metadata: dict[str, object] = {"utterance_index": len(blocks)}
            if speaker:
                metadata["speaker"] = speaker
            blocks.append(
                TextBlock(text=body, start_time=start_time, atomic=False, metadata=metadata)
            )

        blocks = self._fill_end_times(blocks)

        return NormalizedDocument(
            source_type=self.source_type,
            filename=raw.name,
            blocks=blocks,
            metadata={
                "adapter": self.name,
                # The content-kind marker `app.flow.service` routes on.
                # Stated here so a native transcript and a conversation
                # circulated as a PDF, which the caller marks at
                # ingestion, look identical to that decision.
                "input_format": "transcript",
                "encoding": encoding,
                "utterance_count": len(blocks),
                "timed_utterance_count": timed_count,
                "speakers": speakers,
                **raw.metadata,
            },
        )

    @staticmethod
    def _take_timestamp(line: str) -> tuple[float | None, str]:
        match = _TIMESTAMP.match(line)
        if match is None:
            return None, line
        hours = int(match.group("hours") or 0)
        minutes = int(match.group("minutes"))
        seconds = int(match.group("seconds"))
        fraction = match.group("fraction")
        total = hours * 3600 + minutes * 60 + seconds
        if fraction:
            total += int(fraction) / (10 ** len(fraction))
        return float(total), line[match.end() :].strip()

    @staticmethod
    def _take_speaker(line: str) -> tuple[str | None, str]:
        if voice := _VOICE_TAG.match(line):
            return voice.group("speaker").strip(), line[voice.end() :].strip()
        match = _SPEAKER.match(line)
        if match is None:
            return None, line.strip()
        return match.group("speaker").strip(), line[match.end() :].strip()

    @staticmethod
    def _fill_end_times(blocks: list[TextBlock]) -> list[TextBlock]:
        """An utterance ends where the next timed one begins."""
        filled: list[TextBlock] = []
        for index, block in enumerate(blocks):
            end_time = None
            if block.start_time is not None:
                next_start = next(
                    (
                        later.start_time
                        for later in blocks[index + 1 :]
                        if later.start_time is not None
                    ),
                    None,
                )
                if next_start is not None and next_start >= block.start_time:
                    end_time = next_start
            filled.append(
                TextBlock(
                    text=block.text,
                    page=block.page,
                    start_time=block.start_time,
                    end_time=end_time,
                    source_type=block.source_type,
                    atomic=block.atomic,
                    metadata=block.metadata,
                )
            )
        return filled
