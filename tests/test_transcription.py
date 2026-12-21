"""Transcription contract and Gemini-provider tests.

No real Gemini or Vertex call is made anywhere: the SDK boundary is injected as
a fake client, so these need neither a key nor a network.

**This module never imports `google.genai` in-process**, for the same reason
`tests/test_llm_gemini.py` does not: `sys.modules` is shared across the pytest
session, and `import app.transcription` is promised to load no vendor SDK.
Anything needing the real SDK runs in a subprocess.
"""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from app.config import Settings
from app.transcription.base import AudioTranscriber, TranscriptionError
from app.transcription.gemini import GeminiTranscriber
from app.transcription.models import LanguageHint, TranscriptionResult, Utterance
from tests.transcription_fixtures import (
    FAKE_MP3,
    FakeTranscriber,
    english_transcription,
    tamil_transcription,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SECRET = "AIza-transcription-super-secret"


def settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "gemini_api_key": SECRET,
        "gemini_model_transcription": "gemini-3-flash-preview",
        "llm_max_output_tokens": 4321,
    }
    return Settings(_env_file=None, **(base | overrides))  # type: ignore[arg-type]


# --- fake SDK boundary ---------------------------------------------------------


class FakeEnum:
    def __init__(self, name: str) -> None:
        self.name = name


class FakeCandidate:
    def __init__(self, finish_reason: str | None) -> None:
        self.finish_reason = FakeEnum(finish_reason) if finish_reason else None


class FakeFeedback:
    def __init__(self, block_reason: str | None) -> None:
        self.block_reason = FakeEnum(block_reason) if block_reason else None


class FakeUsage:
    prompt_token_count = 900
    candidates_token_count = 450


class FakeResponse:
    def __init__(
        self,
        text: str | None,
        *,
        finish_reason: str | None = "STOP",
        block_reason: str | None = None,
        model_version: str | None = "gemini-3-flash-preview",
    ) -> None:
        self.text = text
        self.candidates = [FakeCandidate(finish_reason)] if finish_reason else []
        self.prompt_feedback = FakeFeedback(block_reason) if block_reason else None
        self.model_version = model_version
        self.response_id = "resp_transcribe_1"
        self.usage_metadata = FakeUsage()


class FakeModels:
    def __init__(self, result: Any) -> None:
        self.result = result
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class FakeClient:
    def __init__(self, result: Any) -> None:
        self.models = FakeModels(result)


def payload(utterances: list[dict[str, Any]], language: str | None = "en") -> str:
    return json.dumps({"utterances": utterances, "language": language})


def transcriber_for(result: Any, **overrides: Any) -> GeminiTranscriber:
    return GeminiTranscriber(settings=settings(**overrides), client=FakeClient(result))


def transcribe(
    provider: GeminiTranscriber,
    *,
    hint: LanguageHint = LanguageHint.AUTO,
    audio: bytes = FAKE_MP3,
) -> TranscriptionResult:
    return provider.transcribe(audio=audio, media_type="audio/mpeg", language_hint=hint)


def sent(provider: GeminiTranscriber) -> dict[str, Any]:
    return provider.client.models.calls[-1]  # type: ignore[attr-defined]


# --- 1. the contracts ----------------------------------------------------------


def test_the_fake_transcriber_satisfies_the_protocol() -> None:
    assert isinstance(FakeTranscriber(english_transcription()), AudioTranscriber)


def test_the_gemini_transcriber_satisfies_the_protocol() -> None:
    assert isinstance(GeminiTranscriber(settings=settings()), AudioTranscriber)


def test_utterance_indexes_must_be_contiguous() -> None:
    with pytest.raises(ValidationError, match="utterance indexes must be"):
        TranscriptionResult(
            utterances=[Utterance(index=3, text="Out of order.")],
            provider="fake",
            model="m",
        )


def test_a_result_needs_at_least_one_utterance() -> None:
    with pytest.raises(ValidationError):
        TranscriptionResult(utterances=[], provider="fake", model="m")


def test_an_end_time_before_its_start_is_rejected() -> None:
    with pytest.raises(ValidationError, match="end_time must be"):
        Utterance(index=0, text="Backwards.", start_time=10.0, end_time=2.0)


def test_a_blank_utterance_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Utterance(index=0, text="   ")


def test_speakers_and_languages_are_reported_in_first_seen_order() -> None:
    result = english_transcription()
    assert result.speakers() == ["Speaker 1", "Speaker 2"]
    assert result.languages() == ["en"]
    assert result.timed_count() == 3


def test_a_result_with_no_speakers_reports_none() -> None:
    """Tamil fixture: the provider could not distinguish voices."""
    assert tamil_transcription().speakers() == []


# --- 2. language hints ---------------------------------------------------------


def test_auto_adds_no_language_instruction() -> None:
    base = GeminiTranscriber.instruction_for(LanguageHint.AUTO)
    assert "NEVER translate" in base
    assert "expected to be speaking" not in base


@pytest.mark.parametrize(
    ("hint", "phrase"),
    [
        (LanguageHint.ENGLISH, "expected to be speaking English"),
        (LanguageHint.HINGLISH, "code-switching between Hindi and English"),
        (LanguageHint.TAMIL, "Transcribe Tamil in the Tamil script"),
    ],
)
def test_each_hint_adds_its_own_instruction(hint: LanguageHint, phrase: str) -> None:
    assert phrase in GeminiTranscriber.instruction_for(hint)


def test_hinglish_is_treated_as_an_application_hint_not_a_language_code() -> None:
    """It is not a formal code anywhere, and the prompt must not pretend it is."""
    instruction = GeminiTranscriber.instruction_for(LanguageHint.HINGLISH)
    assert "not a single formal language" in instruction
    assert "keep the mixture exactly as spoken" in instruction
    assert "hi-IN" not in instruction


@pytest.mark.parametrize("hint", list(LanguageHint))
def test_every_hint_forbids_translation(hint: LanguageHint) -> None:
    assert "NEVER translate" in GeminiTranscriber.instruction_for(hint)


def test_the_hint_reaches_the_request_and_the_result() -> None:
    provider = transcriber_for(
        FakeResponse(payload([{"index": 0, "text": "வணக்கம் உலகம்.", "language": "ta"}], "ta"))
    )
    result = transcribe(provider, hint=LanguageHint.TAMIL)
    assert "Tamil script" in sent(provider)["config"]["system_instruction"]
    assert result.language_hint is LanguageHint.TAMIL


# --- 3. the request -----------------------------------------------------------


def test_the_audio_is_sent_as_one_part_with_its_media_type() -> None:
    provider = transcriber_for(FakeResponse(payload([{"index": 0, "text": "Hello."}])))
    transcribe(provider)
    contents = sent(provider)["contents"]
    assert len(contents) == 1
    assert contents[0] == {"inline_data": {"data": FAKE_MP3, "mime_type": "audio/mpeg"}}


def test_structured_output_and_audio_timestamps_are_requested() -> None:
    provider = transcriber_for(FakeResponse(payload([{"index": 0, "text": "Hello."}])))
    transcribe(provider)
    config = sent(provider)["config"]
    assert config["response_mime_type"] == "application/json"
    assert config["audio_timestamp"] is True
    assert "utterances" in config["response_json_schema"]["properties"]


def test_the_model_is_configurable() -> None:
    provider = transcriber_for(
        FakeResponse(payload([{"index": 0, "text": "Hello."}])),
        gemini_model_transcription="gemini-custom-audio",
    )
    transcribe(provider)
    assert sent(provider)["model"] == "gemini-custom-audio"


def test_empty_audio_never_reaches_the_provider() -> None:
    provider = transcriber_for(FakeResponse(payload([{"index": 0, "text": "Hello."}])))
    with pytest.raises(TranscriptionError, match="no audio content"):
        transcribe(provider, audio=b"")
    assert provider.client.models.calls == []  # type: ignore[attr-defined]


def test_a_missing_key_is_a_transcription_error_not_an_llm_error() -> None:
    provider = GeminiTranscriber(settings=settings(gemini_api_key=None))
    with pytest.raises(TranscriptionError, match="no API key is configured") as exc:
        transcribe(provider)
    assert exc.value.details["setting"] == "GEMINI_API_KEY"


def test_vertex_without_a_project_is_a_transcription_error() -> None:
    provider = GeminiTranscriber(settings=settings(gemini_use_vertex=True, gemini_project=None))
    with pytest.raises(TranscriptionError, match="no project is set"):
        transcribe(provider)


# --- 4. reading the transcript ------------------------------------------------


def test_a_transcript_becomes_utterances_in_order() -> None:
    provider = transcriber_for(
        FakeResponse(
            payload(
                [
                    {"index": 0, "text": "First.", "start_time": 0.0, "end_time": 2.0},
                    {"index": 1, "text": "Second.", "start_time": 2.0},
                ]
            )
        )
    )
    result = transcribe(provider)
    assert [u.text for u in result.utterances] == ["First.", "Second."]
    assert [u.index for u in result.utterances] == [0, 1]
    assert result.utterances[1].end_time is None, "never invented"


def test_utterances_are_renumbered_to_the_emitted_order() -> None:
    """A model that mis-counts its own indexes still produces a usable result."""
    provider = transcriber_for(
        FakeResponse(payload([{"index": 7, "text": "First."}, {"index": 9, "text": "Second."}]))
    )
    assert [u.index for u in transcribe(provider).utterances] == [0, 1]


def test_an_end_before_its_start_is_dropped_not_swapped() -> None:
    provider = transcriber_for(
        FakeResponse(
            payload([{"index": 0, "text": "Backwards.", "start_time": 9.0, "end_time": 3.0}])
        )
    )
    utterance = transcribe(provider).utterances[0]
    assert utterance.start_time == 9.0
    assert utterance.end_time is None


def test_blank_speaker_and_language_become_null() -> None:
    """A provider that answers with whitespace has not identified anything."""
    provider = transcriber_for(
        FakeResponse(payload([{"index": 0, "text": "Hello.", "speaker": "  ", "language": ""}]))
    )
    utterance = transcribe(provider).utterances[0]
    assert utterance.speaker is None
    assert utterance.language is None


def test_the_reported_model_version_wins_over_the_requested_id() -> None:
    provider = transcriber_for(
        FakeResponse(payload([{"index": 0, "text": "Hello."}]), model_version="gemini-3-flash-002")
    )
    assert transcribe(provider).model == "gemini-3-flash-002"


def test_usage_and_latency_are_recorded_without_content() -> None:
    provider = transcriber_for(FakeResponse(payload([{"index": 0, "text": "Secret words."}])))
    metadata = transcribe(provider).metadata
    assert metadata["input_tokens"] == 900
    assert metadata["output_tokens"] == 450
    assert metadata["response_id"] == "resp_transcribe_1"
    assert isinstance(metadata["latency_ms"], int)
    assert "Secret words." not in json.dumps(metadata)


# --- 5. failures ---------------------------------------------------------------


def test_no_speech_is_a_readable_failure() -> None:
    provider = transcriber_for(FakeResponse(payload([])))
    with pytest.raises(TranscriptionError, match="no intelligible speech") as exc:
        transcribe(provider)
    assert exc.value.details["utterance_count"] == 0


def test_an_empty_response_is_a_failure() -> None:
    with pytest.raises(TranscriptionError, match="no transcript"):
        transcribe(transcriber_for(FakeResponse("")))


def test_malformed_json_is_a_failure() -> None:
    with pytest.raises(TranscriptionError, match="did not match the requested shape"):
        transcribe(transcriber_for(FakeResponse('{"utterances": ')))


def test_a_wrongly_shaped_transcript_reports_locations_only() -> None:
    provider = transcriber_for(FakeResponse(json.dumps({"utterances": [{"text": 12345}]})))
    with pytest.raises(TranscriptionError) as exc:
        transcribe(provider)
    problems = exc.value.details["problems"]
    assert problems and all(set(p) == {"path", "type"} for p in problems)
    assert "12345" not in json.dumps(exc.value.details)


def test_truncation_is_a_readable_failure() -> None:
    provider = transcriber_for(
        FakeResponse(payload([{"index": 0, "text": "Cut off"}]), finish_reason="MAX_TOKENS")
    )
    with pytest.raises(TranscriptionError, match="hit max_tokens"):
        transcribe(provider)


@pytest.mark.parametrize("reason", ["SAFETY", "PROHIBITED_CONTENT", "RECITATION"])
def test_a_declined_transcription_is_readable(reason: str) -> None:
    provider = transcriber_for(FakeResponse(None, finish_reason=reason))
    with pytest.raises(TranscriptionError, match="declined to transcribe"):
        transcribe(provider)


def test_a_blocked_request_is_readable() -> None:
    provider = transcriber_for(FakeResponse(None, finish_reason=None, block_reason="SAFETY"))
    with pytest.raises(TranscriptionError, match="declined to transcribe"):
        transcribe(provider)


def sdk_error(name: str, *, code: int | None = None, status: str | None = None) -> Exception:
    exc = type(name, (Exception,), {})(f"{code} {status}. leaked-server-text")
    if code is not None:
        exc.code = code  # type: ignore[attr-defined]
    if status is not None:
        exc.status = status  # type: ignore[attr-defined]
    return exc


@pytest.mark.parametrize(
    ("exc", "message"),
    [
        (sdk_error("ClientError", code=401, status="UNAUTHENTICATED"), "rejected the credentials"),
        (sdk_error("ClientError", code=429, status="RESOURCE_EXHAUSTED"), "rate limit exceeded"),
        (sdk_error("ServerError", code=503, status="UNAVAILABLE"), "server error"),
        (sdk_error("ServerError", code=504, status="DEADLINE_EXCEEDED"), "timed out"),
        (sdk_error("ClientError", code=400, status="INVALID_ARGUMENT"), r"rejected the request"),
        (TimeoutError("slow"), "timed out"),
        (RuntimeError("anything else"), "transcription call failed"),
    ],
)
def test_sdk_failures_map_to_readable_messages(exc: Exception, message: str) -> None:
    with pytest.raises(TranscriptionError, match=message):
        transcribe(transcriber_for(exc))


def test_a_failure_never_echoes_the_sdk_message_or_the_key() -> None:
    provider = transcriber_for(sdk_error("ClientError", code=400, status="INVALID_ARGUMENT"))
    with pytest.raises(TranscriptionError) as exc:
        transcribe(provider)
    rendered = json.dumps(exc.value.to_dict()) + str(exc.value)
    assert SECRET not in rendered
    assert "leaked-server-text" not in rendered


def test_no_failure_detail_carries_the_audio() -> None:
    provider = transcriber_for(sdk_error("ServerError", code=500))
    with pytest.raises(TranscriptionError) as exc:
        provider.transcribe(audio=b"SECRET-AUDIO-BYTES", media_type="audio/mpeg")
    assert "SECRET-AUDIO-BYTES" not in json.dumps(exc.value.to_dict())


# --- 6. the package loads no vendor SDK ----------------------------------------


def run_python(code: str) -> str:
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=PROJECT_ROOT, capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


@pytest.mark.parametrize(
    "module", ["app.transcription", "app.transcription.models", "app.transcription.base"]
)
def test_importing_does_not_pull_in_the_gemini_sdk(module: str) -> None:
    assert run_python(f"import sys, {module}; print('google.genai' in sys.modules)") == "False"


def test_reaching_the_transcriber_class_still_loads_no_sdk() -> None:
    """Only building a client needs the vendor package."""
    code = (
        "import sys, app.transcription as t;"
        "t.GeminiTranscriber;"
        "print('google.genai' in sys.modules)"
    )
    assert run_python(code) == "False"


def test_building_a_client_is_what_loads_the_sdk() -> None:
    code = (
        "import sys;"
        "from app.config import Settings;"
        "from app.transcription import GeminiTranscriber;"
        "before = 'google.genai' in sys.modules;"
        "GeminiTranscriber(settings=Settings(_env_file=None, gemini_api_key='k')).client;"
        "print(before, 'google.genai' in sys.modules)"
    )
    assert run_python(code) == "False True"


def test_this_session_has_not_loaded_the_gemini_sdk() -> None:
    """Transcribing in-process must not import the vendor package."""
    assert "google.genai" not in sys.modules


def test_the_real_sdk_accepts_the_audio_request_shape() -> None:
    """The dict forms this module sends really do validate, checked out of process."""
    code = """
from google.genai import types
part = types.Part.model_validate(
    {"inline_data": {"data": b"audio-bytes", "mime_type": "audio/mpeg"}}
)
config = types.GenerateContentConfig.model_validate(
    {
        "max_output_tokens": 4321,
        "response_mime_type": "application/json",
        "audio_timestamp": True,
        "system_instruction": "transcribe",
    }
)
print(part.inline_data.mime_type, config.audio_timestamp)
"""
    assert run_python(code) == "audio/mpeg True"
