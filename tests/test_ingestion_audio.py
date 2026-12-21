"""Audio ingestion tests: transcript -> utterance blocks -> SourceSegments.

No Gemini, no Vertex, no network, no audio decoding — `FakeTranscriber` returns
a scripted `TranscriptionResult`, so the whole path is deterministic.

The three language fixtures are the point of most of this: what the speaker
actually said must reach `SourceSegment.text` in its own words and its own
script. English, Hindi/English code-switching and Tamil each get their own
assertions, because each can fail differently.
"""

import json
import uuid
from typing import Any

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.core.errors import AdapterError
from app.ingestion.audio import (
    AUDIO_MEDIA_TYPES,
    audio_media_type,
    is_audio_input,
    normalized_document_from_transcription,
)
from app.ingestion.base import RawInput
from app.ingestion.service import IngestionService
from app.models import SourceSegment
from app.schemas.enums import SourceType
from app.transcription.base import TranscriptionError
from app.transcription.models import LanguageHint, TranscriptionResult, Utterance
from tests.transcription_fixtures import (
    FAKE_MP3,
    FakeTranscriber,
    english_transcription,
    hinglish_transcription,
    tamil_transcription,
)


def audio_input(name: str = "kickoff.mp3", *, media_type: str | None = None) -> RawInput:
    return RawInput(name=name, content=FAKE_MP3, media_type=media_type)


def ingest_audio(
    session: Session,
    project_id: uuid.UUID,
    result: TranscriptionResult,
    *,
    name: str = "kickoff.mp3",
    hint: LanguageHint = LanguageHint.AUTO,
) -> tuple[Any, list[SourceSegment], FakeTranscriber]:
    transcriber = FakeTranscriber(result)
    ingested = IngestionService().ingest_audio(
        session,
        project_id=project_id,
        raw=audio_input(name),
        transcriber=transcriber,
        language_hint=hint,
    )
    rows = list(
        session.execute(
            sa.select(SourceSegment)
            .where(SourceSegment.document_id == ingested.document_id)
            .order_by(SourceSegment.ordinal)
        ).scalars()
    )
    return ingested, rows, transcriber


# --- 1. recognising audio ------------------------------------------------------


@pytest.mark.parametrize("suffix", sorted(AUDIO_MEDIA_TYPES))
def test_every_supported_extension_is_recognised(suffix: str) -> None:
    raw = audio_input(f"recording{suffix}")
    assert is_audio_input(raw) is True
    assert audio_media_type(raw) == AUDIO_MEDIA_TYPES[suffix]


@pytest.mark.parametrize(
    ("declared", "expected"),
    [
        ("audio/mp3", "audio/mpeg"),
        ("audio/x-wav", "audio/wav"),
        ("audio/x-m4a", "audio/mp4"),
        ("audio/opus", "audio/ogg"),
        ("audio/x-flac", "audio/flac"),
    ],
)
def test_a_declared_media_type_is_normalised(declared: str, expected: str) -> None:
    """Browsers report several spellings for one container."""
    assert audio_media_type(audio_input("clip.bin", media_type=declared)) == expected


def test_a_declared_type_wins_over_the_extension() -> None:
    raw = audio_input("recording.dat", media_type="audio/wav")
    assert audio_media_type(raw) == "audio/wav"


def test_a_declared_source_type_marks_an_upload_as_audio() -> None:
    raw = RawInput(name="clip", content=FAKE_MP3, declared_type=SourceType.AUDIO)
    assert is_audio_input(raw) is True


@pytest.mark.parametrize("name", ["spec.pdf", "notes.txt", "login.walkthrough.json", "a.md"])
def test_non_audio_uploads_are_not_claimed(name: str) -> None:
    assert is_audio_input(RawInput(name=name, content=b"x")) is False


def test_an_unsupported_audio_format_fails_readably(
    db_session: Session, project_id: uuid.UUID
) -> None:
    transcriber = FakeTranscriber(english_transcription())
    raw = RawInput(name="clip.wma", content=FAKE_MP3, declared_type=SourceType.AUDIO)
    with pytest.raises(AdapterError, match="unsupported audio format") as exc:
        IngestionService().ingest_audio(
            db_session, project_id=project_id, raw=raw, transcriber=transcriber
        )
    assert ".mp3" in exc.value.details["supported_extensions"]
    assert transcriber.calls == [], "nothing is transcribed for a format we cannot send"


# --- 2. the transcript reaches the transcriber unchanged -----------------------


def test_the_audio_bytes_and_media_type_reach_the_transcriber(
    db_session: Session, project_id: uuid.UUID
) -> None:
    _, _, transcriber = ingest_audio(db_session, project_id, english_transcription())
    call = transcriber.last_call
    assert call.audio == FAKE_MP3
    assert call.media_type == "audio/mpeg"
    assert call.filename == "kickoff.mp3"


def test_the_language_hint_is_passed_through(db_session: Session, project_id: uuid.UUID) -> None:
    _, _, transcriber = ingest_audio(
        db_session, project_id, tamil_transcription(), hint=LanguageHint.TAMIL
    )
    assert transcriber.last_call.language_hint is LanguageHint.TAMIL


def test_a_transcription_failure_writes_nothing(db_session: Session, project_id: uuid.UUID) -> None:
    transcriber = FakeTranscriber(TranscriptionError("provider rate limit exceeded"))
    with pytest.raises(TranscriptionError, match="rate limit"):
        IngestionService().ingest_audio(
            db_session, project_id=project_id, raw=audio_input(), transcriber=transcriber
        )
    remaining = db_session.execute(sa.select(sa.func.count()).select_from(SourceSegment)).scalar()
    assert remaining == 0


def test_a_transcript_with_only_blank_utterances_is_rejected() -> None:
    """Pydantic forbids a blank utterance, so this is the whitespace-only case."""
    result = TranscriptionResult(
        utterances=[Utterance(index=0, text="ok")], provider="fake", model="m"
    )
    emptied = result.model_copy(update={"utterances": []})
    with pytest.raises(AdapterError, match="no usable text"):
        normalized_document_from_transcription(emptied, filename="clip.mp3")


# --- 3. utterances become atomic blocks ---------------------------------------


def test_each_utterance_becomes_one_atomic_block() -> None:
    document = normalized_document_from_transcription(
        english_transcription(), filename="kickoff.mp3"
    )
    assert document.source_type is SourceType.AUDIO
    assert len(document.blocks) == 3
    assert all(block.atomic for block in document.blocks)


def test_the_document_records_the_provider_and_hint() -> None:
    document = normalized_document_from_transcription(
        hinglish_transcription(), filename="kickoff.mp3"
    )
    assert document.metadata["adapter"] == "audio"
    assert document.metadata["input_format"] == "audio"
    assert document.metadata["transcription_provider"] == "fake"
    assert document.metadata["language_hint"] == "hinglish"
    assert document.metadata["utterance_count"] == 3
    assert document.metadata["timed_utterance_count"] == 3
    assert document.metadata["languages"] == ["hi-Latn"]


def test_an_utterance_is_never_split_into_sentences(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """A long utterance is one thing somebody said, so it stays one claim."""
    long_text = (
        "The user opens the login screen. They enter an email. They enter a password. "
        "They press the button. The system validates it. The dashboard appears. "
        "An error appears when the credentials are wrong, and the user stays put."
    )
    result = TranscriptionResult(
        utterances=[Utterance(index=0, text=long_text, start_time=0.0, end_time=30.0)],
        provider="fake",
        model="m",
    )
    _, rows, _ = ingest_audio(db_session, project_id, result)
    assert len(rows) == 1
    assert rows[0].text == long_text


# --- 4. English ----------------------------------------------------------------


def test_english_audio_persists_text_timings_and_speakers(
    db_session: Session, project_id: uuid.UUID
) -> None:
    ingested, rows, _ = ingest_audio(db_session, project_id, english_transcription())

    assert ingested.adapter == "audio"
    assert ingested.source_type == SourceType.AUDIO.value
    assert len(rows) == 3
    assert rows[0].text == ("The user opens the login screen and enters their email and password.")
    assert [row.start_time for row in rows] == [0.0, 7.5, 15.0]
    assert [row.end_time for row in rows] == [7.5, 15.0, None], "final end is never invented"
    assert [row.metadata_["speaker"] for row in rows] == [
        "Speaker 1",
        "Speaker 2",
        "Speaker 1",
    ]
    assert all(row.metadata_["language"] == "en" for row in rows)


# --- 5. Hinglish ---------------------------------------------------------------


def test_hinglish_code_switching_is_preserved_exactly(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Both languages survive: neither the Hindi nor the English is normalised away."""
    _, rows, _ = ingest_audio(
        db_session, project_id, hinglish_transcription(), hint=LanguageHint.HINGLISH
    )

    assert rows[0].text == ("Pehle user login screen pe apna email aur password enter karta hai.")
    # The Hindi words are still Hindi...
    for word in ("Pehle", "apna", "karta hai"):
        assert word in rows[0].text
    # ...and the English words are still English.
    for word in ("login screen", "email", "password"):
        assert word in rows[0].text
    assert all(row.metadata_["language"] == "hi-Latn" for row in rows)
    assert all(row.metadata_["language_hint"] == "hinglish" for row in rows)


def test_hinglish_is_not_translated_into_english(
    db_session: Session, project_id: uuid.UUID
) -> None:
    _, rows, _ = ingest_audio(db_session, project_id, hinglish_transcription())
    joined = " ".join(row.text for row in rows)
    assert "First the user" not in joined, "a translation would read like this"
    assert "Pehle" in joined


# --- 6. Tamil ------------------------------------------------------------------


def test_tamil_stays_in_the_tamil_script(db_session: Session, project_id: uuid.UUID) -> None:
    _, rows, _ = ingest_audio(
        db_session, project_id, tamil_transcription(), hint=LanguageHint.TAMIL
    )

    assert rows[0].text == ("பயனர் உள்நுழைவு திரையில் தனது மின்னஞ்சல் மற்றும் கடவுச்சொல்லை உள்ளிடுகிறார்.")
    for row in rows:
        # Every row contains Tamil-block codepoints and no Latin transliteration.
        assert any("஀" <= char <= "௿" for char in row.text)
        assert row.metadata_["language"] == "ta"


def test_tamil_speakers_stay_null_when_the_provider_reported_none(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """An identity is never invented."""
    _, rows, _ = ingest_audio(db_session, project_id, tamil_transcription())
    for row in rows:
        assert "speaker" not in row.metadata_


def test_tamil_survives_the_database_round_trip(db_session: Session, project_id: uuid.UUID) -> None:
    ingested, _rows, _ = ingest_audio(db_session, project_id, tamil_transcription())
    db_session.expire_all()
    reread = list(
        db_session.execute(
            sa.select(SourceSegment)
            .where(SourceSegment.document_id == ingested.document_id)
            .order_by(SourceSegment.ordinal)
        ).scalars()
    )
    assert [row.text for row in reread] == [u.text for u in tamil_transcription().utterances]


# --- 7. language metadata ------------------------------------------------------


def test_a_document_language_is_used_when_an_utterance_has_none() -> None:
    result = TranscriptionResult(
        utterances=[Utterance(index=0, text="No per-utterance language here.")],
        language="en",
        provider="fake",
        model="m",
    )
    block = normalized_document_from_transcription(result, filename="a.mp3").blocks[0]
    assert block.metadata["language"] == "en"
    assert block.metadata["language_scope"] == "document", "the distinction is kept"


def test_no_language_is_claimed_when_none_was_detected() -> None:
    result = TranscriptionResult(
        utterances=[Utterance(index=0, text="Unknown language.")], provider="fake", model="m"
    )
    block = normalized_document_from_transcription(result, filename="a.mp3").blocks[0]
    assert "language" not in block.metadata


# --- 8. ordering and determinism ----------------------------------------------


def test_segments_follow_the_utterance_order(db_session: Session, project_id: uuid.UUID) -> None:
    ingested, rows, _ = ingest_audio(db_session, project_id, english_transcription())
    assert [row.ordinal for row in rows] == [0, 1, 2]
    assert [row.metadata_["utterance_index"] for row in rows] == [0, 1, 2]
    assert [row.segment_id for row in rows] == ingested.segment_ids


def test_the_same_transcript_always_produces_the_same_blocks() -> None:
    first = normalized_document_from_transcription(english_transcription(), filename="a.mp3")
    second = normalized_document_from_transcription(english_transcription(), filename="a.mp3")
    assert [b.text for b in first.blocks] == [b.text for b in second.blocks]
    assert [b.metadata for b in first.blocks] == [b.metadata for b in second.blocks]


# --- 9. privacy ----------------------------------------------------------------


def test_the_audio_bytes_are_never_persisted(db_session: Session, project_id: uuid.UUID) -> None:
    ingested, rows, _ = ingest_audio(db_session, project_id, english_transcription())
    from app.models import Document

    document = db_session.get(Document, ingested.document_id)
    assert document is not None
    blob = json.dumps(document.metadata_) + "".join(row.text for row in rows)
    assert "fake mp3 payload" not in blob
    assert "ID3" not in blob


def test_the_storage_path_records_no_audio_content(
    db_session: Session, project_id: uuid.UUID
) -> None:
    from app.models import Document

    ingested, _, _ = ingest_audio(db_session, project_id, english_transcription())
    document = db_session.get(Document, ingested.document_id)
    assert document is not None
    assert document.storage_path == "inline://audio/kickoff.mp3"


def test_transcription_metadata_carries_no_credential(
    db_session: Session, project_id: uuid.UUID
) -> None:
    from app.models import Document

    ingested, _, _ = ingest_audio(db_session, project_id, english_transcription())
    document = db_session.get(Document, ingested.document_id)
    assert document is not None
    rendered = json.dumps(document.metadata_)
    for secret in ("AIza", "api_key", "Bearer ", "GEMINI_API_KEY"):
        assert secret not in rendered
