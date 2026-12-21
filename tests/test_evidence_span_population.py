"""Spans actually reaching a persisted artifact, on both chunked paths.

The contract and the helpers existed before this: `SourceRef.start_char`,
`locate_quotation`, `validate_span`, the resolver's `span_status`. What did not
exist was anything that *populated* them, so every reference was segment-level
in practice. These tests are about the two ends of that gap being joined.

The mechanism has two halves, and both are visible here:

* **localisation** happens where the evidence was produced, because that is the
  only place holding both a candidate quotation and the segment it belongs to;
* **carrying** happens at the end, because the claims that reach the artifact
  are written by a later call that never saw a quotation. Transcript synthesis
  asks for a fresh `FlowDraft`, so a span has to travel by segment id.

The refusals get as much attention as the successes. A quotation that is absent,
repeated, or attributed to a segment the call never saw must leave the reference
segment-level - an unverifiable coordinate is worse than no coordinate, because
a reviewer would trust it.

Offline: the provider is scripted and no browser is involved.
"""

import uuid
from typing import Any

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.config import Settings
from app.flow.document import DOCUMENT_STAGE1_PROMPT_VERSION
from app.flow.prompt import TRANSCRIPT_EXTRACTION_PROMPT_VERSION
from app.flow.service import FlowReconstructionService
from app.models import Document, FlowVersion, Project, SourceSegment, Website
from app.schemas.flow import Flow
from tests.fakes import FakeProvider
from tests.test_flow_transcript import script_for, seed_transcript
from tests.transcript_flow_fixtures import english_segments


def first_cited_segment(segments: list[Any]) -> Any:
    """The segment the first scripted finding cites, which the tests quote from."""
    script, _ = script_for(segments)
    target = script[0]["evidence"][0]["source_refs"][0]["segment_id"]
    return next(s for s in segments if s.segment_id == target)


def transcript_run(
    session: Session,
    project_id: uuid.UUID,
    *,
    quote: str | None = None,
    misattribute_to: str | None = None,
) -> Flow:
    """Seed a transcript, script a run, and return the persisted flow.

    `quote` is offered as `supporting_quote` on the first finding's first
    citation and nothing else changes. `misattribute_to` points that citation at
    a different segment, which is the wrong-segment case.
    """
    segments = english_segments()
    seed_transcript(session, project_id, segments)
    script, _ = script_for(segments)

    reference = script[0]["evidence"][0]["source_refs"][0]
    if quote is not None:
        reference["supporting_quote"] = quote
    if misattribute_to is not None:
        reference["segment_id"] = misattribute_to

    service = FlowReconstructionService(
        provider=FakeProvider(*script),
        settings=Settings(_env_file=None, flow_repair_attempts=0),
    )
    result = service.reconstruct(session, project_id=project_id)
    return Flow.model_validate(session.get(FlowVersion, result.flow_version.id).artifact)


def spans_of(flow: Flow) -> list[tuple[str, int, int]]:
    return [
        (ref.segment_id, ref.start_char, ref.end_char)
        for ref in flow.iter_source_refs()
        if ref.has_span
    ]


# --- transcript: the quotation earns a span ------------------------------------


def test_a_verbatim_quotation_becomes_a_verified_span(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """The headline: a span reaches the persisted flow and selects the quote."""
    source = first_cited_segment(english_segments())
    quote = source.text[10:40]

    flow = transcript_run(db_session, project_id, quote=quote)

    spans = spans_of(flow)
    assert spans, "the quotation produced a span on the persisted artifact"
    for segment_id, start, end in spans:
        assert segment_id == source.segment_id
        assert source.text[start:end] == quote, "the span selects exactly the quote"


def test_the_run_summary_counts_located_quotations(
    db_session: Session, project_id: uuid.UUID
) -> None:
    from app.models import ProcessingRun

    source = first_cited_segment(english_segments())
    transcript_run(db_session, project_id, quote=source.text[5:30])

    run = (
        db_session.execute(
            sa.select(ProcessingRun)
            .where(ProcessingRun.project_id == project_id)
            .order_by(ProcessingRun.created_at.desc())
        )
        .scalars()
        .first()
    )
    extraction = (run.input_summary or {})["transcript_extraction"]
    assert extraction["quotations_located"] == 1
    assert extraction["quotations_unplaceable"] == {}


def test_an_absent_quotation_leaves_the_reference_segment_level(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """No span, and the run still succeeds - a quotation is never required."""
    flow = transcript_run(
        db_session, project_id, quote="a phrase that is nowhere in this conversation"
    )

    assert spans_of(flow) == []
    assert flow.referenced_segment_ids(), "the references themselves are intact"


def test_an_absent_quotation_is_reported_as_unplaceable(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """ "Could not place this" is a fact about the extraction worth surfacing."""
    from app.models import ProcessingRun

    source = first_cited_segment(english_segments())
    transcript_run(db_session, project_id, quote="wording the source never used")

    run = (
        db_session.execute(
            sa.select(ProcessingRun)
            .where(ProcessingRun.project_id == project_id)
            .order_by(ProcessingRun.created_at.desc())
        )
        .scalars()
        .first()
    )
    refusals = (run.input_summary or {})["transcript_extraction"]["quotations_unplaceable"]
    assert refusals.get(source.segment_id) == "not_found"


def test_a_repeated_quotation_is_refused_rather_than_guessed(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Choosing the first occurrence would be a guess dressed as a coordinate."""
    source = first_cited_segment(english_segments())
    repeated = next(character for character in source.text if source.text.count(character) > 1)

    flow = transcript_run(db_session, project_id, quote=repeated)

    assert spans_of(flow) == []


def test_a_quotation_attributed_to_the_wrong_segment_earns_no_span(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """A quotation is only ever checked against the segment it names.

    Here the words come from one segment and the citation names another, which
    is the shape a model confusing two neighbours would produce. The quotation
    is not found in the segment it was attributed to, so there is no span - and
    no coordinate measured against the wrong text.
    """
    segments = english_segments()
    source = first_cited_segment(segments)
    other = next(s for s in segments if s.segment_id != source.segment_id)

    flow = transcript_run(
        db_session,
        project_id,
        quote=source.text[10:40],
        misattribute_to=other.segment_id,
    )

    assert spans_of(flow) == []


def test_a_persisted_span_is_applicable_to_the_stored_text(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Whatever reaches the artifact must be usable, not merely well-formed."""
    from app.evidence.spans import validate_span

    segments = english_segments()
    source = first_cited_segment(segments)
    flow = transcript_run(db_session, project_id, quote=source.text[3:25])

    texts = {segment.segment_id: segment.text for segment in segments}
    located = spans_of(flow)
    assert located
    for segment_id, start, end in located:
        assert validate_span(texts[segment_id], start, end)


def test_the_resolver_reports_a_populated_span_as_verified(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """End to end: extraction verified it, and the read path agrees."""
    from app.evidence.resolver import SourceEvidenceResolver

    source = first_cited_segment(english_segments())
    quote = source.text[8:28]
    flow = transcript_run(db_session, project_id, quote=quote)

    resolved = SourceEvidenceResolver().resolve_references(
        db_session,
        project_id=project_id,
        references=list(flow.iter_source_refs()),
    )
    verified = [item for item in resolved if item.span_status == "verified"]
    assert verified, "the resolver confirms the span against the stored text"
    assert all(item.excerpt == quote for item in verified)


# --- transcript: provenance ------------------------------------------------------


def test_the_second_look_adds_to_the_stage_history_rather_than_replacing_it() -> None:
    """A citation asserted twice records both stages, oldest first.

    `merge_evidence` drops the duplicate reference object, which used to discard
    the later stage's attribution with it. The histories are unioned now; the
    claim provenance is still the first citation's, because that is a statement
    about the evidence rather than about who handled it.
    """
    from app.flow.transcript import (
        EvidenceCategory,
        EvidenceStanding,
        TranscriptEvidence,
        TranscriptEvidenceBatch,
        merge_evidence,
    )
    from app.schemas.enums import SourceConfidence
    from app.schemas.source import SourceRef

    def finding(stage: str, confidence: SourceConfidence, reason: str | None) -> Any:
        return TranscriptEvidence(
            evidence_id="EV-1",
            category=EvidenceCategory.VALIDATION,
            standing=EvidenceStanding.CONFIRMED,
            normalized_statement="The email field must reject a missing domain.",
            inference_reason=reason,
            source_refs=[
                SourceRef(
                    segment_id="seg_aaaaaa_0001",
                    confidence=confidence,
                    inference_reason=reason,
                    asserted_by=[stage],
                )
            ],
        )

    merged = merge_evidence(
        [
            TranscriptEvidenceBatch(
                evidence=[finding("flow_transcript_extract", SourceConfidence.EXPLICIT, None)]
            ),
            TranscriptEvidenceBatch(
                evidence=[
                    finding(
                        "flow_transcript_extract_second_look",
                        SourceConfidence.INFERRED,
                        "implied by the next turn",
                    )
                ]
            ),
        ]
    )

    reference = merged[0].source_refs[0]
    assert reference.asserted_by == [
        "flow_transcript_extract",
        "flow_transcript_extract_second_look",
    ]
    assert reference.confidence is SourceConfidence.EXPLICIT, "never downgraded"
    assert reference.inference_reason is None


def test_every_persisted_citation_names_the_stage_that_asserted_it(
    db_session: Session, project_id: uuid.UUID
) -> None:
    flow = transcript_run(db_session, project_id)

    for reference in flow.iter_source_refs():
        assert reference.asserted_by, "stage provenance is recorded"


# --- checkpoint and prompt-version invalidation -----------------------------------


def test_an_extraction_answer_from_before_quotations_is_not_reused() -> None:
    """The checkpoint contract already pins `prompt_version`; bumping it is the fix.

    A stored extraction from version 6 cannot stand in for a version 7 call,
    which would otherwise look like a run that was asked for quotations and
    returned none.
    """
    from app.flow.checkpoints import Checkpoint, fingerprint_inputs
    from app.models.enums import ChunkStatus

    assert TRANSCRIPT_EXTRACTION_PROMPT_VERSION == 7
    # 5 since `source_refs` became required on every claim the traceability gate
    # blocks on (`app.flow.references`); the same mechanism, for the same reason
    # - a checkpoint written under the older contract answers a different
    # question, and a v4 batch may hold a claim citing nothing.
    assert DOCUMENT_STAGE1_PROMPT_VERSION == 5

    segments = english_segments()[:3]
    digest = fingerprint_inputs(segments)
    stale = Checkpoint(
        purpose="flow_transcript_extract",
        chunk_index=0,
        status=ChunkStatus.COMPLETED,
        segment_ids=tuple(s.segment_id for s in segments),
        input_fingerprint=digest,
        planner_version=1,
        output={"evidence": []},
        prompt_version=TRANSCRIPT_EXTRACTION_PROMPT_VERSION - 1,
    )

    assert not stale.reusable_for(
        fingerprint=digest, prompt_version=TRANSCRIPT_EXTRACTION_PROMPT_VERSION
    )
    assert stale.reusable_for(
        fingerprint=digest, prompt_version=TRANSCRIPT_EXTRACTION_PROMPT_VERSION - 1
    ), "and it is still the right answer to the question it was asked"


def test_the_capture_prompt_versions_did_not_move() -> None:
    """Transcript and document span work must not touch a protected prompt."""
    from app.flow.prompt import (
        PROMPT_VERSION,
        STAGE1_PROMPT_VERSION,
        STAGE1B_PROMPT_VERSION,
        STAGE2_PROMPT_VERSION,
    )

    assert (STAGE1_PROMPT_VERSION, STAGE1B_PROMPT_VERSION, STAGE2_PROMPT_VERSION) == (
        9,
        3,
        6,
    )
    assert PROMPT_VERSION == 6


def test_the_capture_contract_was_never_shown_a_quotation_field() -> None:
    """Structural, not conventional: the field is absent from its schema."""
    from app.flow.staged import FlowDraft
    from app.schemas.flow import Flow as FlowContract

    for model in (FlowDraft, FlowContract):
        schema = model.model_json_schema()
        assert sorted(schema["$defs"]["SourceRef"]["properties"]) == [
            "confidence",
            "inference_reason",
            "segment_id",
        ], model.__name__
        assert "supporting_quotes" not in schema["properties"], model.__name__


# --- document spans ---------------------------------------------------------------

DOC_ID = uuid.UUID("e5e5e5e5-0000-4000-8000-000000000001")
#: Deliberately distinct wordings, so a quotation cannot match two segments by
#: accident and the repeated-phrase case has to be constructed on purpose.
DOC_TEXT = [
    "The cart screen lists each line item with a quantity field.",
    "A quantity below one must be rejected with an inline message.",
    "The Continue button advances to the delivery step.",
]


def seed_pdf(session: Session, project_id: uuid.UUID, count: int) -> list[str]:
    session.add(
        Document(
            id=DOC_ID,
            project_id=project_id,
            filename="spec.pdf",
            source_type="pdf",
            storage_path="inline://test/spec.pdf",
            metadata_={},
        )
    )
    session.flush()
    ids: list[str] = []
    for index in range(count):
        segment_id = f"seg_e5e5e5_{index:04d}"
        session.add(
            SourceSegment(
                document_id=DOC_ID,
                segment_id=segment_id,
                text=DOC_TEXT[index % len(DOC_TEXT)],
                source_type="pdf",
                ordinal=index,
                page=index // 2 + 1,
                metadata_={},
            )
        )
        ids.append(segment_id)
    session.flush()
    return ids


def document_answers(segment_ids: list[str], quote: str | None = None) -> list[dict[str, Any]]:
    cite = [{"segment_id": segment_ids[0], "confidence": "explicit"}]
    draft: dict[str, Any] = {
        "name": "Spec",
        "entry_screen_id": None,
        "screens": [
            {
                "screen_id": "scr_cart",
                "name": "Cart",
                "elements": [
                    {
                        "element_id": "el_qty",
                        "label": "Quantity",
                        "element_type": "field",
                        "source_refs": cite,
                    }
                ],
                "actions": [
                    {
                        "action_id": "act_continue",
                        "description": "Continue",
                        "element_id": "el_qty",
                        "source_refs": cite,
                    }
                ],
                "rules": [],
                "source_refs": cite,
            }
        ],
        "rules": [],
        "source_refs": cite,
        "supporting_quotes": ([{"segment_id": segment_ids[0], "quote": quote}] if quote else []),
    }
    return [draft, {"navigation": []}]


def document_flow(
    session: Session, project_id: uuid.UUID, count: int, quote: str | None = None
) -> tuple[Flow, list[str]]:
    ids = seed_pdf(session, project_id, count)
    service = FlowReconstructionService(
        provider=FakeProvider(*document_answers(ids, quote)),
        settings=Settings(_env_file=None, flow_repair_attempts=0),
    )
    result = service.reconstruct(session, project_id=project_id)
    flow = Flow.model_validate(session.get(FlowVersion, result.flow_version.id).artifact)
    return flow, ids


def test_a_document_quotation_becomes_a_verified_span(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """The same mechanism, asked for a different way."""
    quote = "a quantity field"
    flow, ids = document_flow(db_session, project_id, 3, quote=quote)

    spans = spans_of(flow)
    assert spans, "the document path populates spans too"
    for segment_id, start, end in spans:
        assert segment_id == ids[0]
        assert DOC_TEXT[0][start:end] == quote


def test_a_document_quotation_absent_from_its_segment_earns_no_span(
    db_session: Session, project_id: uuid.UUID
) -> None:
    flow, _ = document_flow(db_session, project_id, 3, quote="a promotional discount code")
    assert spans_of(flow) == []


def test_a_repeated_document_quotation_is_refused(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """ "each" appears once but "e" many times; the ambiguous one earns nothing."""
    flow, _ = document_flow(db_session, project_id, 3, quote="e")
    assert spans_of(flow) == []


def test_a_document_quotation_naming_an_unsupplied_segment_is_ignored(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """It cannot be checked against anything, so it earns no coordinate."""
    ids = seed_pdf(db_session, project_id, 3)
    answers = document_answers(ids)
    answers[0]["supporting_quotes"] = [
        {"segment_id": "seg_elsewhere_0001", "quote": "a quantity field"}
    ]
    service = FlowReconstructionService(
        provider=FakeProvider(*answers),
        settings=Settings(_env_file=None, flow_repair_attempts=0),
    )
    result = service.reconstruct(db_session, project_id=project_id)
    flow = Flow.model_validate(db_session.get(FlowVersion, result.flow_version.id).artifact)
    assert spans_of(flow) == []


def test_document_page_and_ordinal_locators_survive_span_work(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Attaching a character span must not disturb the document's own locators."""
    from app.evidence.resolver import SourceEvidenceResolver

    _flow, ids = document_flow(db_session, project_id, 4, quote="a quantity field")

    resolution = SourceEvidenceResolver().resolve(
        db_session, project_id=project_id, segment_ids=ids
    )
    assert len(resolution.resolved) == len(ids)
    for index, segment in enumerate(resolution.resolved):
        assert segment.location.ordinal == index
        assert segment.location.page == index // 2 + 1
        assert segment.location.available == ["ordinal", "page"]
        assert segment.text == DOC_TEXT[index % len(DOC_TEXT)], "text is untouched"


def test_the_document_quote_field_never_reaches_the_artifact(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """The candidate is an input to localisation, not part of the evidence.

    Keeping it would persist unverified model prose beside the canonical text it
    was meant to point at.
    """
    flow, _ = document_flow(db_session, project_id, 3, quote="a quantity field")

    assert set(flow.model_dump()) == set(Flow.model_fields)
    for reference in flow.iter_source_refs():
        assert reference.supporting_quote is None


# --- backward compatibility --------------------------------------------------------


def test_an_artifact_saved_before_spans_existed_still_loads(
    db_session: Session,
) -> None:
    """Optional fields, so a stored flow written without them is still readable."""
    website = Website(name=f"old {uuid.uuid4().hex[:6]}", base_url="https://e.test")
    old_project = Project(website=website, name="old artifact")
    db_session.add(old_project)
    db_session.flush()

    row = FlowVersion(
        project_id=old_project.id,
        version_no=1,
        origin="ai_generated",
        artifact={
            "schema_version": 1,
            "name": "Legacy",
            "entry_screen_id": None,
            "screens": [
                {
                    "screen_id": "scr_a",
                    "name": "A",
                    "elements": [],
                    "actions": [],
                    "rules": [],
                    # The pre-span shape: no start_char, end_char, asserted_by
                    # or supporting_quote anywhere.
                    "source_refs": [{"segment_id": "seg_legacy_0001", "confidence": "explicit"}],
                }
            ],
            "navigation": [],
            "rules": [],
            "source_refs": [],
        },
        created_by="ai:legacy",
        is_current=True,
    )
    db_session.add(row)
    db_session.flush()

    flow = Flow.model_validate(row.artifact)
    reference = flow.screens[0].source_refs[0]
    assert reference.has_span is False
    assert reference.asserted_by == []
    assert reference.supporting_quote is None


@pytest.mark.parametrize("quote", [None, ""])
def test_omitting_the_quotation_is_always_valid(quote: str | None) -> None:
    """A citation without one is a complete, valid segment-level reference."""
    from app.flow.transcript import ExplicitRef
    from app.schemas.enums import SourceConfidence

    reference = ExplicitRef(
        segment_id="seg_aaaaaa_0001",
        confidence=SourceConfidence.EXPLICIT,
        supporting_quote=quote or None,
    )
    assert reference.has_span is False
