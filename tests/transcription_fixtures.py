"""A scripted `AudioTranscriber` and multilingual transcript fixtures.

No Gemini, no Vertex, no network, no audio decoding. `FakeTranscriber` records
what it was asked and returns whatever the test scripted, so the audio
ingestion path is exercised end to end without a provider.

The three transcripts describe the same login flow in English, in Hinglish
(Hindi/English code-switching, Latin script) and in Tamil, so tests can prove
the original wording and script survive into `SourceSegment.text` rather than
being normalised or translated.
"""

from dataclasses import dataclass, field
from typing import Any

from app.transcription.models import LanguageHint, TranscriptionResult, Utterance


@dataclass(frozen=True)
class RecordedTranscription:
    """Everything the ingestion path passed to the transcriber."""

    audio: bytes
    media_type: str
    language_hint: LanguageHint
    filename: str | None


@dataclass
class FakeTranscriber:
    """Returns a scripted result, or raises a scripted exception.

    FakeTranscriber(english_transcription())
    FakeTranscriber(TranscriptionError("boom"))
    """

    response: TranscriptionResult | Exception
    name: str = "fake"
    calls: list[RecordedTranscription] = field(default_factory=list, init=False)

    def __init__(self, response: TranscriptionResult | Exception, *, name: str = "fake") -> None:
        self.response = response
        self.name = name
        self.calls = []

    def transcribe(
        self,
        *,
        audio: bytes,
        media_type: str,
        language_hint: LanguageHint = LanguageHint.AUTO,
        filename: str | None = None,
    ) -> TranscriptionResult:
        self.calls.append(
            RecordedTranscription(
                audio=audio,
                media_type=media_type,
                language_hint=language_hint,
                filename=filename,
            )
        )
        if isinstance(self.response, Exception):
            raise self.response
        return self.response

    @property
    def last_call(self) -> RecordedTranscription:
        if not self.calls:
            raise AssertionError("the transcriber was never called")
        return self.calls[-1]


def _result(
    utterances: list[dict[str, Any]],
    *,
    language: str | None,
    language_hint: LanguageHint,
    model: str = "fake-transcribe-1",
) -> TranscriptionResult:
    return TranscriptionResult(
        utterances=[Utterance(index=index, **data) for index, data in enumerate(utterances)],
        language=language,
        language_hint=language_hint,
        provider="fake",
        model=model,
        metadata={"input_tokens": 120, "output_tokens": 80},
    )


def english_transcription() -> TranscriptionResult:
    """Two speakers, full timings, per-utterance language."""
    return _result(
        [
            {
                "text": "The user opens the login screen and enters their email and password.",
                "start_time": 0.0,
                "end_time": 7.5,
                "speaker": "Speaker 1",
                "language": "en",
            },
            {
                "text": "Then they click the Login button and the system validates the credentials.",
                "start_time": 7.5,
                "end_time": 15.0,
                "speaker": "Speaker 2",
                "language": "en",
            },
            {
                "text": "If the credentials are valid the dashboard is shown, otherwise an error appears.",
                "start_time": 15.0,
                # The provider gave no end for the final utterance. Never invented.
                "end_time": None,
                "speaker": "Speaker 1",
                "language": "en",
            },
        ],
        language="en",
        language_hint=LanguageHint.ENGLISH,
    )


def hinglish_transcription() -> TranscriptionResult:
    """Hindi/English code-switching in Latin script, kept mixed.

    The English words stay English and the Hindi words stay Hindi — a
    transcriber that "helpfully" normalised either way would lose what was
    actually said.
    """
    return _result(
        [
            {
                "text": "Pehle user login screen pe apna email aur password enter karta hai.",
                "start_time": 0.0,
                "end_time": 6.0,
                "speaker": "Speaker 1",
                "language": "hi-Latn",
            },
            {
                "text": "Uske baad Login button pe click karo, phir system credentials validate karta hai.",
                "start_time": 6.0,
                "end_time": 13.0,
                "speaker": "Speaker 1",
                "language": "hi-Latn",
            },
            {
                "text": "Agar credentials valid hain to dashboard khul jaata hai, warna error dikhta hai.",
                "start_time": 13.0,
                "end_time": 20.0,
                "speaker": "Speaker 2",
                "language": "hi-Latn",
            },
        ],
        language="hi-Latn",
        language_hint=LanguageHint.HINGLISH,
    )


def tamil_transcription() -> TranscriptionResult:
    """Tamil script, with no speaker labels reported.

    `speaker` is null throughout: the provider could not distinguish voices,
    and an identity is never invented.
    """
    return _result(
        [
            {
                "text": "பயனர் உள்நுழைவு திரையில் தனது மின்னஞ்சல் மற்றும் கடவுச்சொல்லை உள்ளிடுகிறார்.",
                "start_time": 0.0,
                "end_time": 8.0,
                "speaker": None,
                "language": "ta",
            },
            {
                "text": "பிறகு உள்நுழைவு பொத்தானை அழுத்துகிறார், அமைப்பு சான்றுகளை சரிபார்க்கிறது.",
                "start_time": 8.0,
                "end_time": 16.0,
                "speaker": None,
                "language": "ta",
            },
            {
                "text": "சான்றுகள் சரியாக இருந்தால் டாஷ்போர்டு காட்டப்படும், இல்லையெனில் பிழை செய்தி தோன்றும்.",
                "start_time": 16.0,
                "end_time": 25.0,
                "speaker": None,
                "language": "ta",
            },
        ],
        language="ta",
        language_hint=LanguageHint.TAMIL,
    )


#: Not real audio — nothing in the test suite decodes it. The bytes only have
#: to reach the transcriber unchanged.
FAKE_MP3 = b"ID3\x04\x00\x00\x00\x00\x00\x00fake mp3 payload for tests"
