"""Gemini implementation of the transcription seam.

Everything specific to the Google GenAI SDK stops here. The SDK is imported
inside `build_gemini_client`, not at module scope, so importing
`app.transcription` stays free of the vendor package.

**Credentials are not configured here.** The client comes from
`app.llm.gemini.build_gemini_client`, the same function the flow provider uses,
so Vertex-vs-AI-Studio, the project, the location and the key are read from one
place and there is no second key mechanism to keep in step.

**Structured output, not free text.** The response is constrained to
`_TranscriptPayload` by `response_json_schema`, so utterances, timestamps,
speakers and languages arrive as fields rather than something to parse out of
prose. That is the same mechanism `app.llm.gemini` uses for `Flow`.

**The audio never leaves this module.** Bytes go into one request part and are
never logged, never echoed into an error, and never persisted; only the
transcript is. The part is a plain dict, which the SDK accepts in place of
`types.Part`, so importing this module still loads no vendor package.
"""

import time
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field, ValidationError

from app.config import Settings, get_settings
from app.core.errors import LLMError
from app.llm.gemini import build_gemini_client, gemini_response_schema
from app.llm.pricing import InputModality
from app.transcription.base import TranscriptionError
from app.transcription.models import LanguageHint, TranscriptionResult, Utterance

if TYPE_CHECKING:  # pragma: no cover - typing only
    from google.genai import Client

    from app.llm.ledger import ProjectBudgetLedger

#: Recorded in document metadata.
PROVIDER_NAME = "gemini"

#: Purpose label for an audio call's project-budget reservation, so audio spend
#: separates from flow spend in telemetry while sharing the one ceiling.
TRANSCRIPTION_PURPOSE = "audio_transcription"

#: Finish reasons meaning the model declined. None is worth re-asking about.
_DECLINED = frozenset(
    {"SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "LANGUAGE"}
)
_TRUNCATED = "MAX_TOKENS"

_BASE_INSTRUCTION = """\
You transcribe an audio recording of people discussing or demonstrating a \
software application. Return the transcript as structured output.

RULES

1. Transcribe what is actually said, word for word. Do not summarise, correct, \
paraphrase, tidy up grammar, or fill in words you did not hear.
2. NEVER translate. Write every utterance in the language it was spoken in, in \
that language's own script. If a speaker mixes two languages in one sentence, \
keep both exactly as spoken — do not normalise the sentence into one language.
3. Split the transcript into utterances: one per continuous stretch by one \
speaker. Number them from 0, in the order they occur.
4. Give each utterance the `start_time` in seconds from the beginning of the \
audio, and the `end_time` when you can determine it. Leave `end_time` null \
rather than estimating one.
5. Set `speaker` only when you can genuinely distinguish voices, using a \
stable label such as "Speaker 1". Leave it null otherwise. Never guess a \
person's name.
6. Set `language` per utterance to the BCP-47 code of the language actually \
spoken in it, e.g. "en", "ta", or "hi-Latn" for Hindi written in Latin script. \
Leave it null if you are unsure.
7. If the audio contains no intelligible speech, return an empty `utterances` \
list.\
"""

#: Appended per hint. `AUTO` adds nothing, so detection is left to the model.
_HINT_INSTRUCTIONS: dict[LanguageHint, str] = {
    LanguageHint.AUTO: "",
    LanguageHint.ENGLISH: (
        "\n\nThe speakers are expected to be speaking English. Transcribe in English. "
        "If you hear another language anyway, transcribe it in that language rather "
        "than translating it."
    ),
    LanguageHint.HINGLISH: (
        "\n\nThe speakers are expected to be code-switching between Hindi and English "
        "(commonly called Hinglish). This is not a single formal language: keep the "
        "mixture exactly as spoken. Write Hindi words in the script the speaker would "
        "naturally be written in for this context — Latin script if they are speaking "
        "casually in Roman Hindi, Devanagari if the speech is formal Hindi. Do not "
        "translate the Hindi into English, and do not drop the English words."
    ),
    LanguageHint.TAMIL: (
        "\n\nThe speakers are expected to be speaking Tamil. Transcribe Tamil in the "
        "Tamil script. Do not transliterate it into Latin script and do not translate "
        "it into English. If English words appear in the speech, keep them as spoken."
    ),
}


class _Utterance(BaseModel):
    """The shape asked of the model. Mapped onto `Utterance` after validation."""

    index: int = Field(ge=0)
    text: str
    start_time: float | None = None
    end_time: float | None = None
    speaker: str | None = None
    language: str | None = None


class _TranscriptPayload(BaseModel):
    utterances: list[_Utterance] = Field(default_factory=list)
    language: str | None = Field(
        default=None, description="Dominant language across the audio, as BCP-47."
    )


class GeminiTranscriber:
    """`AudioTranscriber` backed by Gemini.

    The client is built on first use, so the transcriber can be constructed and
    injected in an environment with no API key. `client` is injectable so tests
    drive the SDK boundary without a network, a key, or monkeypatching.
    """

    name = PROVIDER_NAME

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        client: "Client | None" = None,
        ledger: "ProjectBudgetLedger | None" = None,
    ) -> None:
        self._settings = settings if settings is not None else get_settings()
        self._client = client
        self._injected_ledger = ledger

    @property
    def _ledger(self) -> "ProjectBudgetLedger":
        """The project-wide budget this transcription draws on.

        Resolved lazily and injectable, for the same reason `client` is: a
        transcriber must be constructible without a database or a key. Audio
        shares the *same* ledger scope as every other modality, so a long
        transcription reduces what flow reconstruction and test generation have
        left — which is the point of one project budget.
        """
        if self._injected_ledger is None:
            from app.llm.ledger import get_project_ledger

            self._injected_ledger = get_project_ledger(self._settings)
        return self._injected_ledger

    @property
    def client(self) -> "Client":
        if self._client is None:
            try:
                self._client = build_gemini_client(self._settings, caller=self.name)
            except LLMError as exc:
                # Same misconfiguration, but this caller's error type.
                raise TranscriptionError(exc.message, details=dict(exc.details)) from exc
        return self._client

    @staticmethod
    def instruction_for(language_hint: LanguageHint) -> str:
        """The transcription instruction for a hint. Pure, so it is testable."""
        return _BASE_INSTRUCTION + _HINT_INSTRUCTIONS[language_hint]

    def transcribe(
        self,
        *,
        audio: bytes,
        media_type: str,
        language_hint: LanguageHint = LanguageHint.AUTO,
        filename: str | None = None,
    ) -> TranscriptionResult:
        """Transcribe `audio`, preserving the spoken language verbatim."""
        if not audio:
            raise TranscriptionError(
                "no audio content to transcribe",
                details={"provider": self.name, "filename": filename},
            )

        model_id = self._settings.gemini_model_transcription
        context: dict[str, Any] = {
            "provider": self.name,
            "model": model_id,
            "language_hint": language_hint.value,
        }

        config: dict[str, Any] = {
            "max_output_tokens": self._settings.llm_max_output_tokens,
            "response_mime_type": "application/json",
            "response_json_schema": gemini_response_schema(_TranscriptPayload),
            "system_instruction": self.instruction_for(language_hint),
            # Ask the model to reason over real audio offsets rather than
            # inventing plausible-looking ones.
            "audio_timestamp": True,
        }

        # Audio draws on the SAME cumulative project budget as transcript
        # reconstruction and test generation, so voice cannot quietly consume a
        # budget the other modalities are counting on. This path does its own
        # reservation because it does not go through `LLMProvider` — it calls the
        # SDK directly for the audio part shape — so `app.llm.factory`'s wrapper
        # never sees it. Reserved before the call, reconciled after, and on a
        # failure the reservation stands unless the response reported usage.
        reservation = self._ledger.reserve(
            purpose=TRANSCRIPTION_PURPOSE,
            max_output_tokens=config["max_output_tokens"],
            # Audio input is priced higher than text, so the reservation must say
            # which rate applies or voice would be under-charged against a budget
            # it shares with everything else.
            modality=InputModality.AUDIO,
            estimated_input_tokens=_audio_input_estimate(
                audio, media_type, floor=self._ledger.audio_estimated_input_tokens
            ),
            model=model_id,
        )
        started = time.perf_counter()
        try:
            response = self.client.models.generate_content(
                model=model_id,
                # A plain dict rather than `types.Part`, for the reason
                # `app.llm.gemini` passes plain dicts: the SDK accepts them in
                # place of its own types, so nothing but client construction
                # needs the vendor package imported.
                contents=[{"inline_data": {"data": audio, "mime_type": media_type}}],
                config=config,
            )
        except TranscriptionError:
            self._ledger.record(reservation, usage_known=False)
            raise
        except BaseException as exc:
            if isinstance(exc, Exception):
                mapped = self._as_error(exc, context)
                status_code = mapped.details.get("status_code")
                # Google does not charge for a request it answers with a 4xx or a
                # 5xx: nothing was generated. Anything else — a timeout, a dropped
                # connection — leaves no status and no usage, and may have been
                # served and charged before the answer was lost, so its
                # reservation stands.
                unbilled = (
                    isinstance(status_code, int)
                    and not isinstance(status_code, bool)
                    and 400 <= status_code < 600
                )
                self._ledger.record(reservation, usage_known=False, billable=not unbilled)
                raise mapped from exc
            self._ledger.record(reservation, usage_known=False)
            raise
        latency_ms = int((time.perf_counter() - started) * 1000)
        # Charged before the response is validated: the call completed and was
        # billed whatever the payload turns out to say.
        self._ledger.record(reservation, **self._spend(response))

        payload = self._parsed(response, context)
        if not payload.utterances:
            raise TranscriptionError(
                "the audio produced no intelligible speech",
                details={**context, "utterance_count": 0},
            )

        return TranscriptionResult(
            utterances=[self._utterance(u, index) for index, u in enumerate(payload.utterances)],
            language=_clean(payload.language),
            language_hint=language_hint,
            provider=self.name,
            model=getattr(response, "model_version", None) or model_id,
            metadata=self._metadata(response, latency_ms),
        )

    # --- response reading ------------------------------------------------------

    @staticmethod
    def _utterance(raw: _Utterance, index: int) -> Utterance:
        """Renumber to the emitted order, so a model that mis-counts is still usable.

        Text is taken verbatim apart from surrounding whitespace: it is the
        source material a `source_ref` will point at.
        """
        return Utterance(
            index=index,
            text=raw.text.strip(),
            start_time=raw.start_time,
            # Never invent an end: a fabricated timestamp would be cited as
            # evidence. An end before its start is dropped rather than swapped.
            end_time=(
                raw.end_time
                if raw.end_time is not None
                and (raw.start_time is None or raw.end_time >= raw.start_time)
                else None
            ),
            speaker=_clean(raw.speaker),
            language=_clean(raw.language),
        )

    def _parsed(self, response: object, context: dict[str, Any]) -> _TranscriptPayload:
        stop_reason = self._enum_name(self._finish_reason(response))
        block_reason = self._enum_name(
            getattr(getattr(response, "prompt_feedback", None), "block_reason", None)
        )
        if block_reason is not None or stop_reason in _DECLINED:
            raise TranscriptionError(
                "provider declined to transcribe the audio",
                details={**context, "stop_reason": stop_reason, "block_reason": block_reason},
            )
        if stop_reason == _TRUNCATED:
            raise TranscriptionError(
                "the transcript hit max_tokens before completing",
                details={**context, "stop_reason": stop_reason},
            )

        text = getattr(response, "text", None)
        if not isinstance(text, str) or not text.strip():
            raise TranscriptionError(
                "provider returned no transcript",
                details={**context, "stop_reason": stop_reason},
            )

        try:
            return _TranscriptPayload.model_validate_json(text)
        except ValidationError as exc:
            raise TranscriptionError(
                "provider transcript did not match the requested shape",
                details={
                    **context,
                    "error_type": type(exc).__name__,
                    # Locations and reasons only — never the transcript text,
                    # which is content and does not belong in a stored error.
                    "problems": [
                        {
                            "path": ".".join(str(part) for part in error["loc"]),
                            "type": error["type"],
                        }
                        for error in exc.errors()[:20]
                    ],
                },
            ) from exc

    @staticmethod
    def _finish_reason(response: object) -> object | None:
        candidates = getattr(response, "candidates", None) or []
        return getattr(candidates[0], "finish_reason", None) if candidates else None

    @staticmethod
    def _enum_name(value: object) -> str | None:
        if value is None:
            return None
        name = getattr(value, "name", None)
        return name if isinstance(name, str) else str(value)

    @staticmethod
    def _spend(response: object) -> dict[str, int]:
        """What one transcription cost, for the project ledger.

        Thinking is counted inside `output_tokens` because it bills as output,
        matching `app.llm.gemini._usage` so both paths charge the ledger in the
        same units.
        """
        usage = getattr(response, "usage_metadata", None)

        def count(field: str) -> int:
            value = getattr(usage, field, None)
            return value if isinstance(value, int) and not isinstance(value, bool) else 0

        thinking = count("thoughts_token_count")
        return {
            "input_tokens": count("prompt_token_count"),
            "output_tokens": count("candidates_token_count") + thinking,
            "thinking_tokens": thinking,
        }

    @staticmethod
    def _metadata(response: object, latency_ms: int) -> dict[str, Any]:
        """Non-sensitive provider echo. Never audio, never a credential."""
        metadata: dict[str, Any] = {"latency_ms": latency_ms}
        response_id = getattr(response, "response_id", None)
        if isinstance(response_id, str):
            metadata["response_id"] = response_id
        usage = getattr(response, "usage_metadata", None)
        for field, key in (
            ("prompt_token_count", "input_tokens"),
            ("candidates_token_count", "output_tokens"),
        ):
            value = getattr(usage, field, None)
            if isinstance(value, int):
                metadata[key] = value
        return metadata

    # --- failure mapping -------------------------------------------------------

    @classmethod
    def _as_error(cls, exc: Exception, context: dict[str, Any]) -> TranscriptionError:
        """Any SDK failure as `TranscriptionError`, without leaking a secret.

        The exception's own message is never copied: it can echo the request,
        and the request carries the audio.
        """
        details: dict[str, Any] = {**context, "error_type": type(exc).__name__}
        status_code = getattr(exc, "code", None)
        if isinstance(status_code, int) and not isinstance(status_code, bool):
            details["status_code"] = status_code
        else:
            status_code = None
        status = getattr(exc, "status", None)
        if isinstance(status, str):
            details["status"] = status

        names = {klass.__name__ for klass in type(exc).__mro__}
        if names & {"TimeoutException", "TimeoutError"} or status_code == 504:
            message = "transcription request timed out"
        elif names & {"NetworkError", "ProtocolError", "ConnectionError"}:
            message = "could not connect to the transcription provider"
        elif status_code in (401, 403) or status in ("UNAUTHENTICATED", "PERMISSION_DENIED"):
            message = "transcription provider rejected the credentials"
        elif status_code == 429 or status == "RESOURCE_EXHAUSTED":
            message = "transcription provider rate limit exceeded"
        elif isinstance(status_code, int) and status_code >= 500:
            message = "transcription provider returned a server error"
        elif isinstance(status_code, int):
            message = f"transcription provider rejected the request ({status_code})"
        else:
            message = "transcription call failed"
        return TranscriptionError(message, details=details)


def _clean(value: str | None) -> str | None:
    """A provider string, or None when it is absent or blank."""
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


#: Gemini bills audio input at 32 tokens per second of recording.
AUDIO_TOKENS_PER_SECOND = 32


def _audio_input_estimate(audio: bytes, media_type: str, *, floor: int) -> int:
    """The reservation's audio input tokens (R-11).

    The configured worst case, raised to what the recording's duration implies
    where that is longer - read exactly for WAV and FLAC, an *upper* bound from
    the size otherwise - so a long recording is never reserved as if it were
    short. A reservation must not understate; the actual usage settles it.
    """
    import math

    from app.ingestion.limits import audio_seconds_upper_bound

    seconds = audio_seconds_upper_bound(audio, media_type)
    return max(floor, math.ceil(seconds * AUDIO_TOKENS_PER_SECOND))
