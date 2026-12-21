"""R-06: a small file may not expand into an unbounded amount of work."""

from __future__ import annotations

import io
import struct
import wave
import zipfile

import pytest

from app.core.errors import AdapterError
from app.ingestion.limits import (
    audio_seconds_lower_bound,
    check_audio_duration,
    check_docx_unpacked_size,
    check_pdf_pages,
)


def _wav(seconds: float, rate: int = 8000) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(1)
        writer.setframerate(rate)
        writer.writeframes(b"\x80" * int(seconds * rate))
    return buffer.getvalue()


def _flac_header(rate: int, total_samples: int) -> bytes:
    packed = (rate << 44) | (0 << 41) | (15 << 36) | total_samples
    streaminfo = b"\x00" * 10 + struct.pack(">Q", packed) + b"\x00" * 16
    return b"fLaC" + b"\x80\x00\x00\x22" + streaminfo


def test_wav_duration_is_read_exactly() -> None:
    assert audio_seconds_lower_bound(_wav(3), "audio/wav") == pytest.approx(3)


def test_flac_duration_is_read_from_streaminfo() -> None:
    header = _flac_header(44_100, 44_100 * 7200)
    assert audio_seconds_lower_bound(header, "audio/flac") == pytest.approx(7200)
    with pytest.raises(AdapterError, match="at most 3600"):
        check_audio_duration(header, "audio/flac", filename="a.flac", limit=3600)


def test_a_long_wav_is_refused_and_a_short_one_is_not() -> None:
    check_audio_duration(_wav(2), "audio/wav", filename="a.wav", limit=5)
    with pytest.raises(AdapterError):
        check_audio_duration(_wav(6), "audio/wav", filename="a.wav", limit=5)


def test_a_compressed_file_is_bounded_by_its_size() -> None:
    # 40 kB at the highest compressed rate is at least 1 s of audio.
    mp3 = b"\xff\xfb" + b"\x00" * 40_000
    assert audio_seconds_lower_bound(mp3, "audio/mpeg") >= 1
    with pytest.raises(AdapterError):
        check_audio_duration(mp3, "audio/mpeg", filename="a.mp3", limit=0)
    check_audio_duration(mp3, "audio/mpeg", filename="a.mp3", limit=60)


def test_too_many_pdf_pages_are_refused() -> None:
    check_pdf_pages(10, filename="a.pdf", limit=10)
    with pytest.raises(AdapterError, match="11 pages"):
        check_pdf_pages(11, filename="a.pdf", limit=10)


def _zip(member_bytes: int) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", b"0" * member_bytes)
    return buffer.getvalue()


def test_a_docx_that_inflates_too_far_is_refused_without_inflating() -> None:
    bomb = _zip(5_000_000)
    assert len(bomb) < 50_000, "a highly compressible member"
    check_docx_unpacked_size(bomb, filename="a.docx", limit=5_000_000)
    with pytest.raises(AdapterError, match="unpacks"):
        check_docx_unpacked_size(bomb, filename="a.docx", limit=1_000_000)


def test_the_docx_adapter_applies_the_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.config import get_settings
    from app.ingestion.adapters.docx import DocxAdapter
    from app.ingestion.base import RawInput

    monkeypatch.setenv("MAX_DOCX_UNPACKED_BYTES", "1000")
    get_settings.cache_clear()
    try:
        with pytest.raises(AdapterError, match="unpacks"):
            DocxAdapter().normalize(RawInput(name="a.docx", content=_zip(10_000)))
    finally:
        get_settings.cache_clear()


def test_the_audio_ingest_refuses_before_transcribing(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.config import get_settings
    from app.ingestion.base import RawInput
    from app.ingestion.service import IngestionService

    class _Transcriber:
        called = False

        def transcribe(self, **_: object) -> None:
            self.called = True
            raise AssertionError("must not be called")

    monkeypatch.setenv("MAX_AUDIO_SECONDS", "1")
    get_settings.cache_clear()
    transcriber = _Transcriber()
    try:
        with pytest.raises(AdapterError):
            IngestionService().ingest_audio(
                None,  # type: ignore[arg-type] - refused before the session is used
                project_id=None,  # type: ignore[arg-type]
                raw=RawInput(name="a.wav", content=_wav(3)),
                transcriber=transcriber,  # type: ignore[arg-type]
            )
    finally:
        get_settings.cache_clear()
    assert transcriber.called is False
