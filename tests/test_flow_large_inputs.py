"""Inputs above the old 400-segment ceiling, end to end.

`flow_max_segments` is the catalogue **one call** may carry, and
`app.flow.prompt.build_flow_prompt` still enforces it for every path that
builds a whole-catalogue prompt. The transcript and document paths were using
it as an **acceptance** threshold as well, which conflated two different
questions: a 600-segment transcript is not one call of 600 segments, it is
thirty-four calls of eighteen. Every stage below it is bounded, checkpointed
and reconciled, so the refusal was rejecting work the architecture can do, and
the reason recorded for it was cost rather than any technical property.

What replaces it is a pair of whole-run limits, both configurable and both
checked before any provider call: `flow_max_total_segments` for the input one
run accepts and `flow_max_planned_chunks` for the units it may plan. They bound
the wall clock and the memory of one synchronous request, which is what is
actually at stake.

These tests therefore assert two different things and keep them apart:

* the boundary is where configuration says it is — 399/400/401 are all
  ordinary now, and the refusal happens at the configured limit instead;
* and a long input really does complete: every chunk planned, called,
  reconciled and persisted, with every segment accounted for. Testing the
  planner alone would not have shown that.

The per-run call ceiling (`flow_max_provider_calls_per_run`) is a separate
control and is deliberately not changed here; where a size needs more calls
than the default allows, the test raises it explicitly so that what is being
measured is the pipeline rather than the ceiling.

Offline: the provider is scripted and no live call is made.
"""

import uuid
from typing import Any

import pytest
from sqlalchemy.orm import Session

from app.config import Settings
from app.core.errors import AppError
from app.core.ids import make_segment_id
from app.flow.document import plan_document_batches
from app.flow.service import (
    DOCUMENT_STAGE1_PURPOSE,
    TRANSCRIPT_EXTRACT_PURPOSE,
    TRANSCRIPT_FLOW_PURPOSE,
    TRANSCRIPT_NAVIGATION_PURPOSE,
    FlowReconstructionService,
)
from app.flow.transcript import chunk_segments
from app.models import FlowVersion
from app.schemas.enums import SourceType
from app.schemas.flow import Flow
from app.schemas.source import SourceSegment
from tests.fakes import FakeProvider
from tests.test_flow_document_batching import doc_segments
from tests.test_flow_transcript import calls_of, script_for, seed_transcript

TRANSCRIPT_DOC = uuid.UUID("5c1d2e3f-0000-4000-8000-000000000001")

#: Enough calls that the size under test is what the run is limited by, not the
#: default ceiling. Raised only in the tests that need it, and never in config.
GENEROUS_CALLS = 400


def long_transcript(count: int) -> list[SourceSegment]:
    """`count` conversational turns, as ingestion would have stored them."""
    speakers = ("Analyst", "Tester", "Developer")
    return [
        SourceSegment(
            segment_id=make_segment_id(TRANSCRIPT_DOC, index),
            text=(
                f"{speakers[index % 3]}: turn {index} about the checkout screen "
                "and what the user is expected to do there."
            ),
            source_type=SourceType.TRANSCRIPT,
            ordinal=index,
        )
        for index in range(count)
    ]


def service(*responses: Any, **overrides: Any) -> FlowReconstructionService:
    return FlowReconstructionService(
        provider=FakeProvider(*responses),
        settings=Settings(_env_file=None, flow_repair_attempts=0, **overrides),
    )


# --- the boundary is where configuration says it is ----------------------------


@pytest.mark.parametrize("count", [399, 400, 401, 600])
def test_a_transcript_around_the_old_ceiling_is_accepted(
    db_session: Session, project_id: uuid.UUID, count: int
) -> None:
    """399, 400 and 401 are all ordinary sizes now, and so is 600.

    The old behaviour refused everything above 400 outright, before any call.
    """
    segments = long_transcript(count)
    seed_transcript(db_session, project_id, segments, document_id=TRANSCRIPT_DOC)
    script, _ = script_for(segments)
    run = service(*script, flow_max_provider_calls_per_run=GENEROUS_CALLS)

    response = run.reconstruct(db_session, project_id=project_id)

    purposes = [call.purpose for call in calls_of(run)]
    assert purposes.count(TRANSCRIPT_EXTRACT_PURPOSE) == len(chunk_segments(segments))
    assert purposes[-2:] == [TRANSCRIPT_FLOW_PURPOSE, TRANSCRIPT_NAVIGATION_PURPOSE]
    assert response.flow_version is not None


def test_a_transcript_over_the_configured_total_is_refused_before_any_call(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """The limit is explicit, actionable and names the setting to change."""
    segments = long_transcript(120)
    seed_transcript(db_session, project_id, segments, document_id=TRANSCRIPT_DOC)
    run = service(flow_max_total_segments=119)

    with pytest.raises(AppError) as exc:
        run.reconstruct(db_session, project_id=project_id)

    details = exc.value.details
    assert "more source segments than one reconstruction accepts" in exc.value.message
    assert details["segment_count"] == 120
    assert details["max_total_segments"] == 119
    assert details["setting"] == "FLOW_MAX_TOTAL_SEGMENTS"
    assert calls_of(run) == [], "refused before anything was paid for"


def test_the_total_limit_is_a_limit_not_an_off_by_one(
    db_session: Session, project_id: uuid.UUID
) -> None:
    segments = long_transcript(120)
    seed_transcript(db_session, project_id, segments, document_id=TRANSCRIPT_DOC)
    script, _ = script_for(segments)
    run = service(
        *script,
        flow_max_total_segments=120,
        flow_max_provider_calls_per_run=GENEROUS_CALLS,
    )

    assert run.reconstruct(db_session, project_id=project_id).flow_version is not None


def test_too_many_planned_chunks_is_refused_after_planning_before_any_call(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """The second limit, and a different failure from the first.

    An input inside the accepted size can still plan an absurd number of units
    if a chunk bound is misconfigured. Checked after planning, because the unit
    count is what planning decides.
    """
    segments = long_transcript(120)
    seed_transcript(db_session, project_id, segments, document_id=TRANSCRIPT_DOC)
    planned = len(chunk_segments(segments))
    assert planned > 2
    run = service(flow_max_planned_chunks=planned - 1)

    with pytest.raises(AppError) as exc:
        run.reconstruct(db_session, project_id=project_id)

    details = exc.value.details
    assert "more chunks than one reconstruction allows" in exc.value.message
    assert details["planned_units"] == planned
    assert details["max_planned_chunks"] == planned - 1
    assert details["setting"] == "FLOW_MAX_PLANNED_CHUNKS"
    assert calls_of(run) == []


def test_the_two_limits_are_distinct(db_session: Session, project_id: uuid.UUID) -> None:
    """A per-call bound below the input no longer refuses the run.

    The regression this whole workstream is about: `flow_max_segments` governs
    one call, and a chunked run makes many small ones.
    """
    configured = Settings(_env_file=None)
    assert configured.flow_max_segments == 400, "still the per-call catalogue cap"
    assert configured.flow_max_total_segments > configured.flow_max_segments
    assert configured.flow_max_planned_chunks > 0

    segments = long_transcript(500)
    seed_transcript(db_session, project_id, segments, document_id=TRANSCRIPT_DOC)
    script, _ = script_for(segments)
    run = service(
        *script,
        max_segments=50,  # far below the input, and irrelevant to a chunked run
        flow_max_provider_calls_per_run=GENEROUS_CALLS,
    )

    assert run.reconstruct(db_session, project_id=project_id).flow_version is not None


# --- a long input really completes ---------------------------------------------


@pytest.mark.parametrize("count", [600, 1200])
def test_every_segment_of_a_long_transcript_is_accounted_for(
    db_session: Session, project_id: uuid.UUID, count: int
) -> None:
    """Planned, called, reconciled and persisted — not just planned.

    The plan is a partition over primary ownership, the number of extraction
    calls equals the number of chunks, and the persisted flow cites only
    segments this project supplied.
    """
    segments = long_transcript(count)
    seed_transcript(db_session, project_id, segments, document_id=TRANSCRIPT_DOC)
    chunks = chunk_segments(segments)
    script, _ = script_for(segments)
    run = service(*script, flow_max_provider_calls_per_run=GENEROUS_CALLS)

    response = run.reconstruct(db_session, project_id=project_id)

    owned = [key for chunk in chunks for key in chunk.own_segment_ids]
    assert owned == [segment.segment_id for segment in segments], "a partition, in order"
    assert len(set(owned)) == count
    assert [call.purpose for call in calls_of(run)].count(TRANSCRIPT_EXTRACT_PURPOSE) == len(chunks)

    stored = Flow.model_validate(db_session.get(FlowVersion, response.flow_version.id).artifact)
    supplied = {segment.segment_id for segment in segments}
    assert stored.referenced_segment_ids() <= supplied, "nothing cited from outside"
    assert stored.referenced_segment_ids(), "and the flow is grounded in the source"


def test_no_call_of_a_long_transcript_carries_the_whole_catalogue(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Bounded processing is the reason the input can be accepted at all."""
    segments = long_transcript(600)
    seed_transcript(db_session, project_id, segments, document_id=TRANSCRIPT_DOC)
    script, _ = script_for(segments)
    run = service(*script, flow_max_provider_calls_per_run=GENEROUS_CALLS)

    run.reconstruct(db_session, project_id=project_id)

    extraction = [call for call in calls_of(run) if call.purpose == TRANSCRIPT_EXTRACT_PURPOSE]
    assert extraction
    for call in extraction:
        assert call.prompt.count("[seg_") <= 21, "chunk bound plus overlap"


def test_distinct_segments_with_similar_text_are_not_conflated(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Duplicate-looking observations keep their own ids and their own place."""
    repeated = [
        SourceSegment(
            segment_id=make_segment_id(TRANSCRIPT_DOC, index),
            text="Tester: the user clicks Continue on the checkout screen.",
            source_type=SourceType.TRANSCRIPT,
            ordinal=index,
        )
        for index in range(450)
    ]
    chunks = chunk_segments(repeated)
    owned = [key for chunk in chunks for key in chunk.own_segment_ids]

    assert len(set(owned)) == 450, "identical text, still 450 distinct segments"
    assert owned == [segment.segment_id for segment in repeated]


# --- the document path at the same sizes ----------------------------------------


@pytest.mark.parametrize("count", [401, 600])
def test_a_document_above_the_old_ceiling_is_planned_and_bounded(count: int) -> None:
    """The document planner at sizes that used to be refused outright."""
    configured = Settings(_env_file=None)
    segments = doc_segments(count)
    batches = plan_document_batches(
        segments,
        max_segments=configured.flow_document_batch_max_segments,
        max_chars=configured.flow_document_batch_max_chars,
        overlap=configured.flow_document_batch_overlap,
    )

    owned = [key for batch in batches for key in batch.own_segment_ids]
    assert owned == [segment.segment_id for segment in segments]
    assert len(set(owned)) == count
    assert all(
        len(batch.segment_ids) <= configured.flow_document_batch_max_segments for batch in batches
    )
    assert len(batches) <= configured.flow_max_planned_chunks


def test_a_document_over_the_configured_total_is_refused(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """The same whole-run limit, on the other chunked path."""
    from app.models import Document as DocumentRow
    from app.models import SourceSegment as SourceSegmentRow

    segments = doc_segments(100)
    document = DocumentRow(
        id=uuid.uuid4(),
        project_id=project_id,
        filename="spec.txt",
        source_type="text",
        storage_path="inline://test/spec.txt",
        metadata_={},
    )
    db_session.add(document)
    db_session.flush()
    for segment in segments:
        db_session.add(
            SourceSegmentRow(
                document_id=document.id,
                segment_id=segment.segment_id,
                text=segment.text,
                source_type="text",
                ordinal=segment.ordinal,
                metadata_={},
            )
        )
    db_session.flush()

    run = service(flow_max_total_segments=99)
    with pytest.raises(AppError) as exc:
        run.reconstruct(db_session, project_id=project_id)

    assert exc.value.details["setting"] == "FLOW_MAX_TOTAL_SEGMENTS"
    assert exc.value.details["stage"] == DOCUMENT_STAGE1_PURPOSE
    assert calls_of(run) == []


# --- empty and malformed inputs -------------------------------------------------


def test_an_empty_project_is_refused_before_any_call(
    db_session: Session, project_id: uuid.UUID
) -> None:
    run = service()
    with pytest.raises(AppError):
        run.reconstruct(db_session, project_id=project_id)
    assert calls_of(run) == []


def test_a_malformed_segment_collection_is_refused_by_the_document_planner() -> None:
    """Ownership cannot be a partition if an id appears twice."""
    segments = doc_segments(3) + doc_segments(3)
    with pytest.raises(AppError) as exc:
        plan_document_batches(segments, max_segments=60, max_chars=24_000)
    assert exc.value.details["duplicate_count"] == 3


def test_chunking_an_empty_transcript_yields_no_chunks() -> None:
    assert chunk_segments([]) == []
