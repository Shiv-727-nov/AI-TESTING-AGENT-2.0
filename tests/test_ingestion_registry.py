import json

import pytest

from app.core.errors import AdapterError
from app.ingestion import AdapterRegistry, RawInput, default_registry
from app.ingestion.adapters import PasteAdapter, TxtAdapter
from app.ingestion.base import InputAdapter, NormalizedDocument
from app.schemas.enums import SourceType
from tests.ingestion_fixtures import make_docx_bytes, make_pdf_bytes


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (RawInput(name="spec.pdf", content=b"%PDF-1.4 ..."), "pdf"),
        (RawInput(name="spec.docx", content=b"PK\x03\x04 ..."), "docx"),
        (RawInput(name="export.json", content="[]"), "json"),
        (RawInput(name="spec.md", content="# Title"), "markdown"),
        (RawInput(name="call.transcript", content="Alice: hi"), "transcript"),
        (RawInput(name="notes.txt", content="hello"), "txt"),
        (RawInput(name="", content="pasted words"), "paste"),
        (RawInput(name="notes", content="pasted words"), "paste"),
    ],
)
def test_adapter_selected_by_filename(raw: RawInput, expected: str) -> None:
    assert default_registry().select(raw).name == expected


@pytest.mark.parametrize(
    ("media_type", "expected"),
    [
        ("application/pdf", "pdf"),
        (
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "docx",
        ),
        ("application/json", "json"),
        ("text/markdown", "markdown"),
        ("text/plain", "txt"),
    ],
)
def test_adapter_selected_by_media_type(media_type: str, expected: str) -> None:
    raw = RawInput(name="upload", content=b"data", media_type=media_type)
    assert default_registry().select(raw).name == expected


@pytest.mark.parametrize(
    ("declared", "expected"),
    [
        (SourceType.PDF, "pdf"),
        (SourceType.DOCX, "docx"),
        (SourceType.MARKDOWN, "markdown"),
        (SourceType.TRANSCRIPT, "transcript"),
        (SourceType.TEXT, "txt"),
    ],
)
def test_adapter_selected_by_declared_type(declared: SourceType, expected: str) -> None:
    raw = RawInput(name="upload", content="some text", declared_type=declared)
    assert default_registry().select(raw).name == expected


def test_pdf_detected_by_magic_bytes_without_a_filename() -> None:
    raw = RawInput(name="upload", content=make_pdf_bytes(["Hello."]))
    assert default_registry().select(raw).name == "pdf"


def test_filename_beats_a_conflicting_declared_type() -> None:
    raw = RawInput(name="spec.pdf", content=b"%PDF-1.4", declared_type=SourceType.TEXT)
    assert default_registry().select(raw).name == "pdf"


def test_unsupported_input_raises_adapter_error() -> None:
    """A format no adapter claims is refused, naming what the registry does have.

    The example used to be `.xlsx`, which is now supported. Video is the format
    still deliberately deferred — the enum carries `SourceType.VIDEO` and
    nothing handles it — so it is what this asserts on, and the day an adapter
    claims it this test says so by name.

    Matroska and not `.mp4`: `app.ingestion.audio.AUDIO_MEDIA_TYPES` maps `.mp4`
    to `audio/mp4`, so an `.mp4` upload is routed to the *transcription* path
    rather than refused — right for an audio-only MP4, a surprise for a video
    one. Nothing claims `.mkv`.
    """
    raw = RawInput(name="walkthrough.mkv", content=b"\x1a\x45\xdf\xa3matroska")
    with pytest.raises(AdapterError) as exc:
        default_registry().select(raw)
    assert exc.value.details["suffix"] == ".mkv"
    assert "paste" in exc.value.details["known_adapters"]


def test_registry_normalize_delegates_to_the_selected_adapter() -> None:
    doc = default_registry().normalize(RawInput(name="a.txt", content="One sentence here."))
    assert doc.metadata["adapter"] == "txt"


def test_empty_registry_handles_nothing() -> None:
    with pytest.raises(AdapterError, match="no input adapter"):
        AdapterRegistry().select(RawInput.from_text("hello"))


def test_custom_adapter_can_take_precedence() -> None:
    class UpperAdapter:
        name = "upper"
        source_type = SourceType.TEXT

        def can_handle(self, raw: RawInput) -> bool:
            return raw.suffix == ".txt"

        def normalize(self, raw: RawInput) -> NormalizedDocument:
            return NormalizedDocument(
                source_type=self.source_type, filename=raw.name, blocks=[], metadata={}
            )

    registry = AdapterRegistry([TxtAdapter(), PasteAdapter()])
    registry.register(UpperAdapter(), first=True)

    assert isinstance(UpperAdapter(), InputAdapter)
    assert registry.select(RawInput(name="a.txt", content="x")).name == "upper"
    assert [a.name for a in registry.adapters][:1] == ["upper"]


def test_default_registry_order_is_specific_first() -> None:
    assert [a.name for a in default_registry().adapters] == [
        "pdf",
        "docx",
        "xlsx",
        # `walkthrough` precedes `json`: a capture is a .json file too.
        "walkthrough",
        "json",
        # `csv` and `html` precede the generic text adapters for the same
        # reason: every adapter from here down reads text, and `txt` matches on
        # media type while `paste` matches unconditionally, so the narrower
        # signal has to be asked first.
        "csv",
        "html",
        "markdown",
        "transcript",
        "txt",
        "paste",
    ]


def test_every_default_adapter_satisfies_the_protocol() -> None:
    assert all(isinstance(adapter, InputAdapter) for adapter in default_registry().adapters)


def test_docx_bytes_route_to_the_docx_adapter() -> None:
    raw = RawInput(name="spec.docx", content=make_docx_bytes(["Hello."]))
    doc = default_registry().normalize(raw)
    assert doc.source_type is SourceType.DOCX


def test_json_bytes_route_to_the_json_adapter() -> None:
    raw = RawInput(name="x.json", content=json.dumps(["Only one requirement."]).encode())
    doc = default_registry().normalize(raw)
    assert doc.metadata["input_format"] == "json"
