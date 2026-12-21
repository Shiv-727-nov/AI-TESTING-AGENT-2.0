"""Which reconstruction a project gets, and why.

The ShopSphere transcript arrived as a PDF. Its document row is
indistinguishable from an ordinary requirements PDF in every field M2 records —
same `source_type`, same `adapter`, both without `input_format`, down to the same
segment-metadata shape — and differs only in the words. So the content kind has
to be *stated*: `input_format == "transcript"`, supplied at ingestion, alongside
the `SourceType.TRANSCRIPT` a native `.vtt` already carries.

These tests are built from the **real stored metadata** of three documents — the
ShopSphere PDF, an ordinary requirements PDF, and the 219-observation
walkthrough — so the routing decision is pinned against production data rather
than against an invented shape. The point of most of them is that nothing
changes: an unmarked input keeps exactly the path it has today.

No provider is called and no key is read.
"""

import uuid
from typing import Any

import pytest
from sqlalchemy.orm import Session

from app.config import Settings
from app.flow.service import (
    INPUT_FORMAT_KEY,
    PURPOSE,
    STAGE1_PURPOSE,
    STAGE1B_PURPOSE,
    STAGE2_PURPOSE,
    TRANSCRIPT_EXTRACT_PURPOSE,
    TRANSCRIPT_INPUT_FORMAT,
    FlowReconstructionService,
    _is_transcript_document,
)
from app.models import Document
from app.schemas.enums import SourceType
from tests.fakes import FakeProvider
from tests.transcript_flow_fixtures import english_segments

# --- the real rows, copied verbatim from the database ---------------------------
#
# Reduced to the fields routing can see. `input_format` is absent from both PDFs,
# which is the whole problem: no predicate over this data can separate them.

SHOPSPHERE_PDF: dict[str, Any] = {
    "id": uuid.UUID("a8915866-f6e2-44fe-97ab-319f87ccba4e"),
    "filename": "shopsphere_qa_transcript_english.pdf",
    "source_type": "pdf",
    "metadata_": {
        "origin": "demo_api",
        "adapter": "pdf",
        "page_count": 18,
        "block_count": 18,
        "segment_count": 150,
        "upload_filename": "shopsphere_qa_transcript_english.pdf",
        "pages_without_text": [],
    },
}

ORDINARY_PDF: dict[str, Any] = {
    "id": uuid.UUID("2a5502f2-a642-4866-baa4-bdb87cfdf9bb"),
    "filename": "sample_m2_test_requirements (1).pdf",
    "source_type": "pdf",
    "metadata_": {
        "origin": "demo_api",
        "adapter": "pdf",
        "page_count": 2,
        "block_count": 2,
        "segment_count": 8,
        "upload_filename": "sample_m2_test_requirements (1).pdf",
        "pages_without_text": [],
    },
}

WALKTHROUGH_CAPTURE: dict[str, Any] = {
    "id": uuid.UUID("12944f70-2b0b-4aef-b229-12d2aa6db5b2"),
    "filename": "long_10page_walkthrough.walkthrough.json",
    "source_type": "html",
    "metadata_": {
        "origin": "demo_api",
        "adapter": "walkthrough",
        "input_format": "walkthrough",
        "screen_count": 40,
        "action_count": 140,
        "segment_count": 219,
        "capture_version": 1,
    },
}

NATIVE_TRANSCRIPT: dict[str, Any] = {
    "id": uuid.UUID("d3e4f5a6-b7c8-4d9e-8f0a-1b2c3d4e5f6a"),
    "filename": "kickoff.vtt",
    "source_type": "transcript",
    # As rows ingested before the marker existed look: no `input_format`.
    "metadata_": {"adapter": "transcript", "encoding": "utf-8", "speakers": ["Alice"]},
}

#: One per remaining adapter, all unmarked, for the "nothing else moves" case.
OTHER_FORMATS: list[dict[str, Any]] = [
    {"filename": "spec.docx", "source_type": "docx", "metadata_": {"adapter": "docx"}},
    {"filename": "notes.txt", "source_type": "text", "metadata_": {"adapter": "txt"}},
    {"filename": "readme.md", "source_type": "markdown", "metadata_": {"adapter": "markdown"}},
    {
        "filename": "payload.json",
        "source_type": "text",
        "metadata_": {"adapter": "json", "input_format": "json"},
    },
    {
        "filename": "call.mp3",
        "source_type": "audio",
        "metadata_": {"adapter": "audio", "input_format": "audio"},
    },
]


def document(spec: dict[str, Any], *, marked: bool = False) -> Document:
    """A `Document` with the given stored shape, optionally content-marked.

    Not added to a session: `_is_transcript_document` reads two attributes, and
    constructing the row is enough to exercise exactly what routing sees.
    """
    metadata = dict(spec.get("metadata_") or {})
    if marked:
        metadata[INPUT_FORMAT_KEY] = TRANSCRIPT_INPUT_FORMAT
    return Document(
        id=spec.get("id", uuid.uuid4()),
        project_id=uuid.uuid4(),
        filename=spec["filename"],
        source_type=spec["source_type"],
        storage_path=f"inline://test/{spec['filename']}",
        metadata_=metadata,
    )


# --- 1-3. the marker is the only difference -------------------------------------


def test_an_unmarked_pdf_is_not_a_transcript() -> None:
    """The ordinary requirements PDF, exactly as stored."""
    assert _is_transcript_document(document(ORDINARY_PDF)) is False


def test_a_marked_pdf_is_a_transcript() -> None:
    """Same adapter, same source_type, same everything but the stated kind."""
    assert _is_transcript_document(document(ORDINARY_PDF, marked=True)) is True


def test_the_marker_is_the_only_field_that_differs() -> None:
    """Pins the mechanism: one key decides, and nothing else is consulted."""
    plain = document(ORDINARY_PDF)
    marked = document(ORDINARY_PDF, marked=True)

    assert plain.source_type == marked.source_type == "pdf"
    assert plain.filename == marked.filename
    added = set(marked.metadata_) - set(plain.metadata_)
    assert added == {INPUT_FORMAT_KEY}
    assert marked.metadata_[INPUT_FORMAT_KEY] == TRANSCRIPT_INPUT_FORMAT
    shared = set(plain.metadata_)
    assert all(plain.metadata_[k] == marked.metadata_[k] for k in shared), "nothing else moves"


def test_the_shopsphere_document_routes_once_marked() -> None:
    """The document this change exists for, in its real stored shape.

    False as it sits in the database today — which is why it must be re-ingested
    with the marker or backfilled — and True once the kind is stated.
    """
    stored = document(SHOPSPHERE_PDF)
    assert _is_transcript_document(stored) is False, "unmarked, as stored today"
    assert stored.metadata_.get(INPUT_FORMAT_KEY) is None
    assert _is_transcript_document(document(SHOPSPHERE_PDF, marked=True)) is True


def test_the_two_pdfs_are_indistinguishable_without_the_marker() -> None:
    """The reason a new mechanism was needed at all.

    If this ever fails, some other field has started separating them and the
    marker may no longer be the only way to tell.
    """
    shopsphere = document(SHOPSPHERE_PDF).metadata_
    ordinary = document(ORDINARY_PDF).metadata_

    assert set(shopsphere) == set(ordinary), "the same keys, differing only in values"
    assert shopsphere.get("adapter") == ordinary.get("adapter") == "pdf"
    assert INPUT_FORMAT_KEY not in shopsphere
    assert INPUT_FORMAT_KEY not in ordinary


# --- 4. walkthrough, untouched --------------------------------------------------


def test_a_walkthrough_capture_never_matches_the_transcript_marker() -> None:
    """Its `input_format` is already "walkthrough", so it cannot contend."""
    capture = document(WALKTHROUGH_CAPTURE)

    assert capture.metadata_[INPUT_FORMAT_KEY] == "walkthrough"
    assert _is_transcript_document(capture) is False


def test_the_219_observation_walkthrough_still_takes_the_walkthrough_path(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """End to end, on the real capture: Stage1 -> Stage1b -> Stage2, unchanged."""
    from tests.completeness_fixtures import (
        long_walkthrough_segments,
        merged_actions_draft_data,
        merged_actions_navigation_data,
    )
    from tests.test_flow_staged import seed_capture, with_actions

    segments = long_walkthrough_segments()
    seed_capture(db_session, project_id, segments)
    draft = merged_actions_draft_data(segments)
    service = FlowReconstructionService(
        provider=FakeProvider(
            draft, *with_actions(draft, segments), merged_actions_navigation_data(segments)
        ),
        settings=Settings(_env_file=None, flow_staged_generation=True, flow_repair_attempts=0),
    )
    result = service.reconstruct(db_session, project_id=project_id)

    purposes = [call.purpose for call in service.provider.calls]  # type: ignore[attr-defined]
    assert purposes[0] == STAGE1_PURPOSE
    assert STAGE1B_PURPOSE in purposes
    assert purposes[-1] == STAGE2_PURPOSE
    assert not any(p.startswith("flow_transcript") for p in purposes)
    assert result.traceability.ok is True


# --- 5. every other format, unchanged -------------------------------------------


@pytest.mark.parametrize("spec", OTHER_FORMATS, ids=lambda s: s["filename"])
def test_other_formats_are_unaffected(spec: dict[str, Any]) -> None:
    """DOCX, TXT, Markdown, JSON and audio all keep their existing routing.

    Audio deliberately included: it carries `input_format == "audio"` and is a
    conversation in substance, but routing it here would change behaviour that
    works today. That is a separate decision, not a side effect of this one.
    """
    assert _is_transcript_document(document(spec)) is False


def test_audio_is_not_silently_promoted_to_the_transcript_path() -> None:
    """Stated as its own guarantee, because it is the tempting mistake."""
    audio = document(OTHER_FORMATS[-1])

    assert audio.metadata_[INPUT_FORMAT_KEY] == "audio"
    assert _is_transcript_document(audio) is False


# --- 6. native transcripts, backward compatible ---------------------------------


def test_a_native_transcript_still_routes_without_the_marker() -> None:
    """Rows ingested before the marker existed keep working."""
    assert _is_transcript_document(document(NATIVE_TRANSCRIPT)) is True


def test_the_transcript_adapter_now_states_the_kind_as_well() -> None:
    """So a native `.vtt` and a marked PDF look identical to the decision."""
    from app.ingestion.adapters.transcript import TranscriptAdapter
    from app.ingestion.base import RawInput

    normalized = TranscriptAdapter().normalize(
        RawInput(name="kickoff.vtt", content=b"Alice: we start with the login screen\n")
    )

    assert normalized.source_type is SourceType.TRANSCRIPT
    assert normalized.metadata[INPUT_FORMAT_KEY] == TRANSCRIPT_INPUT_FORMAT


# --- 7-8. scope-level unanimity -------------------------------------------------


def scope_is_transcript(*documents: Document) -> bool:
    """`_LoadedScope.is_transcript` over a hand-built document list."""
    from app.flow.service import _LoadedScope

    return _LoadedScope(
        project=None,  # type: ignore[arg-type]
        documents=list(documents),
        segments=[],
    ).is_transcript


def test_a_marked_only_project_selects_the_transcript_path() -> None:
    assert scope_is_transcript(document(SHOPSPHERE_PDF, marked=True)) is True


def test_a_mixed_project_keeps_the_existing_path() -> None:
    """One `Flow` per run, so a project cannot be reconstructed two ways."""
    assert (
        scope_is_transcript(document(SHOPSPHERE_PDF, marked=True), document(ORDINARY_PDF)) is False
    )


def test_a_project_with_no_documents_is_not_a_transcript() -> None:
    """`all()` over nothing is vacuously true, which would be the wrong answer."""
    assert scope_is_transcript() is False


def test_a_transcript_and_a_walkthrough_together_keep_the_existing_path() -> None:
    assert scope_is_transcript(document(NATIVE_TRANSCRIPT), document(WALKTHROUGH_CAPTURE)) is False


# --- 9. metadata propagation, and the no-op default -----------------------------


def test_omitting_the_marker_adds_nothing_to_request_metadata() -> None:
    """The opt-in guarantee: absent means byte-identical to before."""
    from app.demo.router import _content_kind

    assert _content_kind(None) == {}


def test_supplying_the_marker_adds_exactly_one_key() -> None:
    from app.demo.router import _content_kind
    from app.demo.schemas import InputFormat

    assert _content_kind(InputFormat.TRANSCRIPT) == {INPUT_FORMAT_KEY: TRANSCRIPT_INPUT_FORMAT}


def test_the_marker_reaches_the_document_through_any_adapter() -> None:
    """`raw.metadata` is merged by every adapter, so a PDF carries it too.

    Asserted on the PDF adapter specifically, because that is the path the real
    ShopSphere document takes and the one that must not change parser.
    """
    from app.ingestion.adapters.pdf import PDFAdapter
    from app.ingestion.base import RawInput
    from tests.ingestion_fixtures import make_pdf_bytes

    raw = RawInput(
        name="conversation.pdf",
        content=make_pdf_bytes(["Priya: we start with the login screen."]),
        metadata={"origin": "demo_api", INPUT_FORMAT_KEY: TRANSCRIPT_INPUT_FORMAT},
    )
    normalized = PDFAdapter().normalize(raw)

    assert normalized.source_type is SourceType.PDF, "still parsed as a PDF"
    assert normalized.metadata["adapter"] == "pdf"
    assert normalized.metadata[INPUT_FORMAT_KEY] == TRANSCRIPT_INPUT_FORMAT


def test_an_unmarked_pdf_upload_records_no_input_format() -> None:
    """The regression guard for every PDF already in the database."""
    from app.ingestion.adapters.pdf import PDFAdapter
    from app.ingestion.base import RawInput
    from tests.ingestion_fixtures import make_pdf_bytes

    normalized = PDFAdapter().normalize(
        RawInput(
            name="requirements.pdf",
            content=make_pdf_bytes(["The system validates the credentials."]),
            metadata={"origin": "demo_api"},
        )
    )

    assert INPUT_FORMAT_KEY not in normalized.metadata


def test_the_marked_pdf_then_selects_the_transcript_strategy(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """The whole chain, end to end: marked PDF document -> transcript path.

    Seeded as M2 would store a marked PDF — `source_type` still `pdf`, the
    marker in the document metadata — and reconstructed with a scripted
    provider, so the routing decision is proved against the real service rather
    than against the predicate alone.
    """
    from tests.test_flow_transcript import script_for, seed_transcript, transcript_service

    segments = english_segments()
    seed_transcript(
        db_session,
        project_id,
        segments,
        source_type="pdf",
        document_metadata={
            "origin": "demo_api",
            "adapter": "pdf",
            INPUT_FORMAT_KEY: TRANSCRIPT_INPUT_FORMAT,
        },
    )
    script, _ = script_for(segments)
    service = transcript_service(*script)
    result = service.reconstruct(db_session, project_id=project_id)

    purposes = [call.purpose for call in service.provider.calls]  # type: ignore[attr-defined]
    assert purposes[0] == TRANSCRIPT_EXTRACT_PURPOSE
    assert PURPOSE not in purposes, "not the single-pass path"
    assert STAGE1_PURPOSE not in purposes, "not the walkthrough path"
    assert result.traceability.ok is True


def test_a_marked_walkthrough_capture_still_takes_the_walkthrough_path(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Misuse cannot reroute a capture.

    Adapters merge `raw.metadata` last, so a caller passing
    `input_format=transcript` for a `.walkthrough.json` upload overwrites the
    walkthrough adapter's own marker. The observation metadata on the segments
    cannot be overwritten that way, and that is what decides.
    """
    from tests.completeness_fixtures import (
        long_walkthrough_segments,
        merged_actions_draft_data,
        merged_actions_navigation_data,
    )
    from tests.test_flow_staged import seed_capture, with_actions

    segments = long_walkthrough_segments()
    seed_capture(db_session, project_id, segments)
    # The misuse: the document now claims to be a conversation.
    for row in db_session.query(Document).all():
        row.metadata_ = {**row.metadata_, INPUT_FORMAT_KEY: TRANSCRIPT_INPUT_FORMAT}
    db_session.flush()

    draft = merged_actions_draft_data(segments)
    service = FlowReconstructionService(
        provider=FakeProvider(
            draft, *with_actions(draft, segments), merged_actions_navigation_data(segments)
        ),
        settings=Settings(_env_file=None, flow_staged_generation=True, flow_repair_attempts=0),
    )
    service.reconstruct(db_session, project_id=project_id)

    purposes = [call.purpose for call in service.provider.calls]  # type: ignore[attr-defined]
    assert purposes[0] == STAGE1_PURPOSE, "the capture keeps the walkthrough path"
    assert not any(p.startswith("flow_transcript") for p in purposes)
