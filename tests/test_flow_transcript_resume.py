"""Durable checkpoints and resume for transcript extraction.

Extraction is the longest and most expensive part of a transcript run — one
call per chunk, plus a second look wherever recall demanded one — and until now
every one of those calls was discarded by any later failure. `app.api.v1.flow`
commits only on success, so a synthesis failure after the whole conversation
had been extracted rolled the run row back and left nothing to resume from, by
construction. The capture and document paths had already been given durable
per-batch checkpoints; this is the same mechanism applied to the path that
needed it most.

These tests commit on purpose: durability across a rolled-back reconstruction
is the whole property, and the `db_session` fixture's rollback would destroy
the thing being measured. They therefore seed and purge their own project,
reusing the capture path's `purge_project` so the dependency order is not
reimplemented.

What they pin:

* every chunk's answer is checkpointed as it completes, under the right index,
  segment set and prompt version;
* a failing chunk is recorded `FAILED` and the chunks before it stay
  `COMPLETED` and reusable — an attempted chunk is never indistinguishable
  from one never attempted;
* a restarted process resumes from the checkpoints without repeating a
  successful call, and without in-memory state;
* a *later* stage failing — synthesis — still leaves all of extraction
  reusable, which is the exact waste this exists to end;
* reuse is validated, not trusted: a matching index is not a matching chunk;
* no `FlowVersion` exists while required work is incomplete;
* and the previous behaviour, reachable by turning resume off, repeats
  everything.

Offline: the provider is scripted and no live call is made.
"""

import uuid
from collections.abc import Iterator
from typing import Any

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session, sessionmaker

from app.core.errors import LLMError
from app.flow.checkpoints import (
    CheckpointStore,
    fingerprint_inputs,
    fingerprint_segments,
)
from app.flow.prompt import TRANSCRIPT_EXTRACTION_PROMPT_VERSION
from app.flow.service import (
    CHUNK_STOPPED_AT_CEILING,
    TRANSCRIPT_EXTRACT_PURPOSE,
    TRANSCRIPT_FLOW_PURPOSE,
    FlowReconstructionService,
)
from app.flow.transcript import chunk_segments
from app.models.enums import ChunkStatus
from tests.fakes import FakeProvider
from tests.test_flow_long_walkthrough import purge_project
from tests.test_flow_transcript import (
    calls_of,
    script_for,
)
from tests.transcript_flow_fixtures import english_segments


@pytest.fixture
def factory(db_engine: sa.Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=db_engine, expire_on_commit=False)


def seed_committed(
    factory: sessionmaker[Session], segments: list[Any], document_id: uuid.UUID
) -> uuid.UUID:
    """A committed transcript project, so its checkpoints have a parent row."""
    from app.models import Project, Website
    from app.models.document import Document, SourceSegment

    with factory() as session:
        website = Website(name=f"tr {uuid.uuid4().hex[:8]}", base_url="https://example.test")
        project = Project(website=website, name="transcript resume")
        session.add(project)
        session.flush()
        document = Document(
            id=document_id,
            project_id=project.id,
            filename="meeting.transcript",
            source_type="transcript",
            storage_path="inline://test/meeting.transcript",
            metadata_={"adapter": "transcript", "input_format": "transcript"},
        )
        session.add(document)
        session.flush()
        for segment in segments:
            session.add(
                SourceSegment(
                    document_id=document.id,
                    segment_id=segment.segment_id,
                    text=segment.text,
                    source_type="transcript",
                    ordinal=segment.ordinal,
                    start_time=segment.start_time,
                    end_time=segment.end_time,
                    metadata_=segment.metadata,
                )
            )
        session.commit()
        return project.id


@pytest.fixture
def committed(factory: sessionmaker[Session]) -> Iterator[tuple[uuid.UUID, list[Any]]]:
    segments = english_segments()
    # A fresh document uuid per test: `source_segments.segment_id` is unique
    # across the whole table, and these rows are committed.
    document_id = uuid.uuid4()
    rekeyed = _rekey(segments, document_id)
    project_id = seed_committed(factory, rekeyed, document_id)
    try:
        yield project_id, rekeyed
    finally:
        purge_project(factory, project_id)


def _rekey(segments: list[Any], document_id: uuid.UUID) -> list[Any]:
    """The same conversation under a fresh document's segment ids."""
    from app.core.ids import make_segment_id

    return [
        segment.model_copy(update={"segment_id": make_segment_id(document_id, segment.ordinal)})
        for segment in segments
    ]


def stage1_chunks(factory: sessionmaker[Session], project_id: uuid.UUID) -> dict[int, Any]:
    saved = CheckpointStore(factory).load_for_project(project_id)
    return {
        checkpoint.chunk_index: checkpoint
        for checkpoint in saved
        if checkpoint.purpose == TRANSCRIPT_EXTRACT_PURPOSE
    }


def service_for(
    factory: sessionmaker[Session], *responses: Any, **overrides: Any
) -> FlowReconstructionService:
    """A transcript service whose checkpoints land on this test's engine.

    Built here rather than through `transcript_service` because the default
    store reaches for `app.db.SessionLocal`, which is a different database in
    the test environment — the capture path's own tests bind the store the same
    way.
    """
    from app.config import Settings

    return FlowReconstructionService(
        provider=FakeProvider(*responses),
        settings=Settings(_env_file=None, flow_repair_attempts=0, **overrides),
        checkpoint_store=CheckpointStore(factory),
    )


def flow_versions(factory: sessionmaker[Session], project_id: uuid.UUID) -> int:
    from app.models.artifact import FlowVersion

    with factory() as session:
        return int(
            session.execute(
                sa.select(sa.func.count())
                .select_from(FlowVersion)
                .where(FlowVersion.project_id == project_id)
            ).scalar()
            or 0
        )


def long_transcript(count: int, document_id: uuid.UUID) -> list[Any]:
    """`count` synthetic turns under one document's ids, in order."""
    from app.core.ids import make_segment_id
    from app.schemas.enums import SourceType
    from app.schemas.source import SourceSegment

    speakers = ("Analyst", "Tester", "Developer")
    return [
        SourceSegment(
            segment_id=make_segment_id(document_id, index),
            text=(
                f"{speakers[index % 3]}: turn {index} about the checkout screen "
                "and what the user is expected to do there."
            ),
            source_type=SourceType.TRANSCRIPT,
            ordinal=index,
        )
        for index in range(count)
    ]


# --- B. completed work is persisted --------------------------------------------


def test_every_extraction_chunk_is_checkpointed(
    factory: sessionmaker[Session], committed: tuple[uuid.UUID, list[Any]]
) -> None:
    """The unit, its identity and its evidence, for each chunk."""
    project_id, segments = committed
    chunks = chunk_segments(segments)
    assert len(chunks) > 1, "the fixture must cross several chunks"
    script, _ = script_for(segments)

    with factory() as session:
        service = service_for(factory, *script)
        service.reconstruct(session, project_id=project_id)
        session.commit()

    saved = stage1_chunks(factory, project_id)
    assert sorted(saved) == list(range(len(chunks)))
    for chunk in chunks:
        checkpoint = saved[chunk.index]
        assert checkpoint.status is ChunkStatus.COMPLETED
        assert checkpoint.output is not None
        # The segments the call was *sent* — own plus overlap — because that is
        # what determined the answer.
        assert tuple(checkpoint.segment_ids) == chunk.segment_ids
        # Content, order and ids — not ids alone, which could not see an edit.
        assert checkpoint.input_fingerprint == fingerprint_inputs(chunk.segments)
        assert checkpoint.input_fingerprint != fingerprint_segments(chunk.segment_ids)
        assert checkpoint.prompt_version == TRANSCRIPT_EXTRACTION_PROMPT_VERSION


def test_the_run_summary_reports_the_extraction_it_did(
    factory: sessionmaker[Session], committed: tuple[uuid.UUID, list[Any]]
) -> None:
    project_id, segments = committed
    chunks = chunk_segments(segments)
    script, _ = script_for(segments)

    with factory() as session:
        service = service_for(factory, *script)
        service.reconstruct(session, project_id=project_id)
        session.commit()

    from app.models.processing import ProcessingRun

    with factory() as session:
        run = (
            session.execute(
                sa.select(ProcessingRun)
                .where(ProcessingRun.project_id == project_id)
                .order_by(ProcessingRun.created_at.desc())
            )
            .scalars()
            .first()
        )
        summary = (run.input_summary or {}).get("transcript_extraction")

    assert summary is not None
    assert summary["chunk_count"] == len(chunks)
    assert summary["calls_reused"] == 0, "a first run reuses nothing"
    assert summary["segments_planned"] == len(segments)
    assert summary["checkpointing"] is True


# --- D. failure states ----------------------------------------------------------


def test_a_failed_chunk_is_recorded_and_earlier_chunks_survive(
    factory: sessionmaker[Session], committed: tuple[uuid.UUID, list[Any]]
) -> None:
    """An attempted chunk is never mistaken for one that was never attempted."""
    project_id, segments = committed
    chunks = chunk_segments(segments)
    script, _ = script_for(segments)
    # Two chunks answer, the third fails.
    failing = [script[0], script[1], LLMError("the provider gave up")]

    with factory() as session:
        service = service_for(factory, *failing)
        with pytest.raises(LLMError) as exc:
            service.reconstruct(session, project_id=project_id)

    details = exc.value.details
    assert details["resumable"] is True
    assert details["resume_from_batch"] == 2
    assert details["batches_completed"] == 2
    assert details["batches_total"] == len(chunks)
    run_id = uuid.UUID(details["processing_run_id"])

    saved = stage1_chunks(factory, project_id)
    assert saved[0].status is ChunkStatus.COMPLETED
    assert saved[1].status is ChunkStatus.COMPLETED
    assert saved[0].output is not None, "it outlived the rollback of the run"
    assert saved[2].status is ChunkStatus.FAILED
    assert saved[2].output is None
    assert 3 not in saved, "chunks after the failure were never attempted"

    # The scrubbed diagnostic is on the row, which `Checkpoint` does not carry.
    from app.models.processing import ProcessingRunChunk

    with factory() as session:
        row = (
            session.execute(
                sa.select(ProcessingRunChunk)
                .where(ProcessingRunChunk.processing_run_id == run_id)
                .where(ProcessingRunChunk.purpose == TRANSCRIPT_EXTRACT_PURPOSE)
                .where(ProcessingRunChunk.chunk_index == 2)
            )
            .scalars()
            .one()
        )
        assert row.error_message
        assert row.segment_ids, "and names the evidence the chunk covered"


def test_no_flow_version_exists_while_extraction_is_incomplete(
    factory: sessionmaker[Session], committed: tuple[uuid.UUID, list[Any]]
) -> None:
    """A partial reconstruction is never presented as a result."""
    project_id, segments = committed
    script, _ = script_for(segments)

    with factory() as session:
        service = service_for(factory, script[0], LLMError("boom"))
        with pytest.raises(LLMError):
            service.reconstruct(session, project_id=project_id)

    assert flow_versions(factory, project_id) == 0
    assert stage1_chunks(factory, project_id), "but the completed work is there"


# --- C. resume ------------------------------------------------------------------


def test_a_restarted_process_resumes_without_repeating_a_successful_call(
    factory: sessionmaker[Session], committed: tuple[uuid.UUID, list[Any]]
) -> None:
    """The headline: chunks 1-2 are not extracted again after 3 failed."""
    project_id, segments = committed
    chunks = chunk_segments(segments)
    script, _ = script_for(segments)

    with factory() as session:
        failing = service_for(factory, script[0], script[1], LLMError("boom"))
        with pytest.raises(LLMError):
            failing.reconstruct(session, project_id=project_id)

    # A fresh store on a fresh session factory: a restarted process, not a
    # retry inside the one that failed. Nothing in memory carries over.
    restarted = sessionmaker(bind=factory.kw["bind"], expire_on_commit=False)
    with restarted() as session:
        # Only the chunks that had NOT completed are scripted, plus synthesis.
        # If the run asked for chunk 0 again it would take the wrong answer.
        service = service_for(restarted, *script[2:])
        service.reconstruct(session, project_id=project_id)
        session.commit()
        purposes = [call.purpose for call in calls_of(service)]

    extractions = [p for p in purposes if p == TRANSCRIPT_EXTRACT_PURPOSE]
    assert len(extractions) == len(chunks) - 2, "only the unfinished chunks were called"
    assert TRANSCRIPT_FLOW_PURPOSE in purposes, "and the run went on to synthesise"
    assert flow_versions(factory, project_id) == 1


def test_a_later_synthesis_failure_leaves_all_of_extraction_reusable(
    factory: sessionmaker[Session], committed: tuple[uuid.UUID, list[Any]]
) -> None:
    """The exact waste this exists to end: a late failure cost every call."""
    project_id, segments = committed
    chunks = chunk_segments(segments)
    script, _ = script_for(segments)
    extraction_responses = script[: len(chunks)]

    with factory() as session:
        failing = service_for(factory, *extraction_responses, LLMError("synthesis gave up"))
        with pytest.raises(LLMError):
            failing.reconstruct(session, project_id=project_id)

    saved = stage1_chunks(factory, project_id)
    assert len(saved) == len(chunks)
    assert all(c.status is ChunkStatus.COMPLETED for c in saved.values())
    assert flow_versions(factory, project_id) == 0

    # The resumed run makes no extraction call at all.
    with factory() as session:
        service = service_for(factory, *script[len(chunks) :])
        service.reconstruct(session, project_id=project_id)
        session.commit()
        purposes = [call.purpose for call in calls_of(service)]

    assert TRANSCRIPT_EXTRACT_PURPOSE not in purposes, "extraction was entirely reused"
    assert flow_versions(factory, project_id) == 1


def test_resuming_twice_is_idempotent(
    factory: sessionmaker[Session], committed: tuple[uuid.UUID, list[Any]]
) -> None:
    """Repeated resume neither duplicates evidence nor re-extracts."""
    project_id, segments = committed
    chunks = chunk_segments(segments)
    script, _ = script_for(segments)

    with factory() as session:
        first = service_for(factory, *script)
        first.reconstruct(session, project_id=project_id)
        session.commit()

    with factory() as session:
        second = service_for(factory, *script[len(chunks) :])
        second.reconstruct(session, project_id=project_id)
        session.commit()
        purposes = [call.purpose for call in calls_of(second)]

    assert TRANSCRIPT_EXTRACT_PURPOSE not in purposes
    # One row per chunk, not two: the upsert is keyed on
    # (run, purpose, chunk_index), and reuse writes nothing new.
    saved = stage1_chunks(factory, project_id)
    assert len(saved) == len(chunks)

    from app.models.artifact import FlowVersion

    with factory() as session:
        versions = (
            session.execute(
                sa.select(FlowVersion)
                .where(FlowVersion.project_id == project_id)
                .order_by(FlowVersion.version_no)
            )
            .scalars()
            .all()
        )
    assert len(versions) == 2, "a second run is a second version, as it always was"
    # And the second reconstruction is the same flow, not a doubled one.
    first_screens = {s["screen_id"] for s in versions[0].artifact["screens"]}
    second_screens = {s["screen_id"] for s in versions[1].artifact["screens"]}
    assert first_screens == second_screens
    assert len(versions[1].artifact["screens"]) == len(versions[0].artifact["screens"])


def test_turning_resume_off_repeats_every_chunk(
    factory: sessionmaker[Session], committed: tuple[uuid.UUID, list[Any]]
) -> None:
    """The previous behaviour, still reachable — and what it cost.

    With `flow_resume_enabled` off every chunk is extracted again although
    every one of them had completed and was stored. This is the waste the rest
    of this module measures the end of.
    """
    project_id, segments = committed
    chunks = chunk_segments(segments)
    script, _ = script_for(segments)

    with factory() as session:
        first = service_for(factory, *script)
        first.reconstruct(session, project_id=project_id)
        session.commit()

    with factory() as session:
        again = service_for(factory, *script, flow_resume_enabled=False)
        again.reconstruct(session, project_id=project_id)
        session.commit()
        purposes = [call.purpose for call in calls_of(again)]

    assert purposes.count(TRANSCRIPT_EXTRACT_PURPOSE) == len(chunks), (
        "every completed chunk was paid for a second time"
    )


# --- C. reuse is validated, not trusted -----------------------------------------


def test_a_matching_index_is_not_a_matching_chunk(
    factory: sessionmaker[Session], committed: tuple[uuid.UUID, list[Any]]
) -> None:
    """Every identity field is checked before a stored answer is reused."""
    project_id, segments = committed
    chunks = chunk_segments(segments)
    script, _ = script_for(segments)

    with factory() as session:
        service = service_for(factory, *script)
        service.reconstruct(session, project_id=project_id)
        session.commit()

    checkpoint = stage1_chunks(factory, project_id)[0]
    mine = fingerprint_inputs(chunks[0].segments)

    assert checkpoint.reusable_for(
        fingerprint=mine, prompt_version=TRANSCRIPT_EXTRACTION_PROMPT_VERSION
    ), "the real chunk is reusable"
    assert not checkpoint.reusable_for(
        fingerprint=mine, prompt_version=TRANSCRIPT_EXTRACTION_PROMPT_VERSION + 1
    ), "an edited prompt invalidates it"
    assert not checkpoint.reusable_for(
        fingerprint=fingerprint_inputs(chunks[0].segments[:-1]),
        prompt_version=TRANSCRIPT_EXTRACTION_PROMPT_VERSION,
    ), "a shorter chunk is a different chunk"
    assert not checkpoint.reusable_for(
        fingerprint=fingerprint_inputs(chunks[1].segments),
        prompt_version=TRANSCRIPT_EXTRACTION_PROMPT_VERSION,
    ), "another chunk's segments are not this one's"
    assert not checkpoint.reusable_for(
        fingerprint=mine,
        planner_version=99,
        prompt_version=TRANSCRIPT_EXTRACTION_PROMPT_VERSION,
    ), "a changed planner invalidates it"
    assert not checkpoint.reusable_for(
        fingerprint=fingerprint_inputs(
            [s.model_copy(update={"text": "different wording"}) for s in chunks[0].segments]
        ),
        prompt_version=TRANSCRIPT_EXTRACTION_PROMPT_VERSION,
    ), "edited text under the same ids invalidates it"


def test_reordering_the_conversation_invalidates_the_affected_chunks() -> None:
    """Order is part of a chunk's identity, because it decides its membership.

    The fingerprint is over the segment ids a chunk covers, so moving segments
    between chunks changes it. Pure, because what is being checked is the
    identity rule rather than a run.
    """
    segments = english_segments()
    original = chunk_segments(segments)
    shuffled = chunk_segments(list(reversed(segments)))

    assert fingerprint_segments(original[0].segment_ids) != fingerprint_segments(
        shuffled[0].segment_ids
    )


def test_an_edit_under_an_unchanged_segment_id_does_not_invalidate() -> None:
    """The documented limit of the existing contract, stated rather than implied.

    `fingerprint_segments` digests ids and deliberately not text — the
    checkpoint does not store page content, and making reuse depend on content
    it does not hold would be a different contract. Ingestion is the only writer
    of segments and mints ids from `(document_id, ordinal)`, so a re-ingested
    transcript arrives under new ids and *is* invalidated. An edit applied in
    place under the same id is not, and that is the remaining gap.
    """
    segments = english_segments()
    chunk = chunk_segments(segments)[0]
    before = fingerprint_segments(chunk.segment_ids)

    edited = [
        segment.model_copy(update={"text": "completely different wording"}) for segment in segments
    ]
    after = fingerprint_segments(chunk_segments(edited)[0].segment_ids)

    assert before == after, "ids unchanged, so the fingerprint is unchanged"


# --- E. short transcripts are unchanged -----------------------------------------


def test_a_single_chunk_transcript_behaves_as_before(
    factory: sessionmaker[Session],
) -> None:
    """One chunk, one extraction call, one checkpoint — nothing else changed."""
    document_id = uuid.uuid4()
    short = _rekey(english_segments()[:6], document_id)
    assert len(chunk_segments(short)) == 1, "the fixture is one chunk"
    project_id = seed_committed(factory, short, document_id)

    try:
        script, _ = script_for(short)
        with factory() as session:
            service = service_for(factory, *script)
            service.reconstruct(session, project_id=project_id)
            session.commit()
            purposes = [call.purpose for call in calls_of(service)]

        assert purposes.count(TRANSCRIPT_EXTRACT_PURPOSE) == 1
        saved = stage1_chunks(factory, project_id)
        assert len(saved) == 1
        assert saved[0].status is ChunkStatus.COMPLETED
        assert flow_versions(factory, project_id) == 1
    finally:
        purge_project(factory, project_id)


def test_a_long_transcript_completes_in_one_run_within_the_configured_ceiling(
    factory: sessionmaker[Session],
) -> None:
    """600 segments, default settings, one request — the WS4 acceptance case.

    The ceiling used to be 30, which covered only a 150-segment transcript, so
    an ordinary long input stopped part-way however many calls it really needed.
    It is now sized from the worst-case plan (2*chunks + 9), and this is the
    check that the sizing is right rather than merely larger: nothing here
    overrides it.
    """
    document_id = uuid.uuid4()
    segments = long_transcript(600, document_id)
    chunks = chunk_segments(segments)
    project_id = seed_committed(factory, segments, document_id)

    try:
        script, _ = script_for(segments)
        with factory() as session:
            service = service_for(factory, *script)
            service.reconstruct(session, project_id=project_id)
            session.commit()
            purposes = [call.purpose for call in calls_of(service)]

        assert purposes.count(TRANSCRIPT_EXTRACT_PURPOSE) == len(chunks)
        assert flow_versions(factory, project_id) == 1

        from app.models.processing import ProcessingRun

        with factory() as session:
            run = (
                session.execute(
                    sa.select(ProcessingRun)
                    .where(ProcessingRun.project_id == project_id)
                    .order_by(ProcessingRun.created_at.desc())
                )
                .scalars()
                .first()
            )
            plan = (run.input_summary or {})["transcript_call_plan"]

        # The projection the API reports, and it agreed with what happened.
        assert plan["chunk_count"] == len(chunks)
        assert plan["completes_in_one_run"] is True
        assert plan["projected_calls_worst_case"] <= plan["calls_allowed"]
        assert len(purposes) <= plan["projected_calls_worst_case"]
    finally:
        purge_project(factory, project_id)


def test_a_transcript_beyond_its_ceiling_stops_and_resumes_to_completion(
    factory: sessionmaker[Session],
) -> None:
    """The mechanism, exercised by pinning the ceiling below what the run needs.

    Before extraction was checkpointed, reaching the ceiling lost the whole run
    and the next request started from nothing, so such a transcript could never
    finish however many times it was retried. Now the calls that completed are
    durable, so each request resumes where the last stopped.

    **The stop is driven on the output-token axis.** It used to be the call
    ceiling, set to thirty - which is literally the configuration that refused
    a real fifteen-chunk run at its synthesis call and is the behaviour
    `RunBudget.admit_plan` removes: a run no longer refuses the chunks it
    planned. What is under test here is the stop-and-resume *mechanism*, not
    which ceiling bound, so the test uses the one that still binds. The
    ceiling below admits exactly thirty extraction calls: each reserves
    `transcript_extraction_max_output_tokens` and is reconciled to the 850
    output tokens the double reports, so the committed total before call
    *n+1* is `n * 850`.
    """
    from app.core.errors import BudgetExceededError

    document_id = uuid.uuid4()
    segments = long_transcript(600, document_id)
    chunks = chunk_segments(segments)
    ceiling = 30
    assert len(chunks) > ceiling, "the fixture must exceed the pinned ceiling"
    from app.config import Settings

    defaults = Settings(_env_file=None)
    token_ceiling = (ceiling - 1) * 850 + defaults.transcript_extraction_max_output_tokens + 425
    stops_at_the_ceiling: dict[str, object] = {
        "flow_max_output_tokens_per_run": token_ceiling,
        "llm_budget_enforced": True,
    }
    project_id = seed_committed(factory, segments, document_id)

    try:
        script, _ = script_for(segments)

        with factory() as session:
            first = service_for(factory, *script, **stops_at_the_ceiling)
            with pytest.raises(BudgetExceededError) as exc:
                first.reconstruct(session, project_id=project_id)

        assert exc.value.details["limit"] == "output_tokens"
        made = len(calls_of(first))
        assert made == ceiling, "it stopped at the ceiling rather than running on"

        saved = stage1_chunks(factory, project_id)
        completed = {i: c for i, c in saved.items() if c.status is ChunkStatus.COMPLETED}
        failed = {i: c for i, c in saved.items() if c.status is ChunkStatus.FAILED}
        assert len(completed) == made, "every call it paid for is durable"
        # The chunk whose call the budget refused is recorded `FAILED` rather
        # than left absent: it was reached, and a resume must retry it. It cost
        # nothing — the ceiling is checked before the call, not after — and the
        # diagnostic says so, which is how a caller tells a deliberate stop from
        # a real execution failure.
        assert sorted(failed) == [made]
        assert failed[made].status is ChunkStatus.FAILED
        assert exc.value.details["failure_kind"] == CHUNK_STOPPED_AT_CEILING
        assert sorted(saved) == list(range(made + 1))
        assert flow_versions(factory, project_id) == 0, "and nothing was persisted"

        # The second request picks up where the first stopped.
        with factory() as session:
            # The same ceiling again: the reused chunks cost nothing, so the
            # remaining extractions, the synthesis and the navigation all fit.
            second = service_for(factory, *script[made:], **stops_at_the_ceiling)
            second.reconstruct(session, project_id=project_id)
            session.commit()
            purposes = [call.purpose for call in calls_of(second)]

        extractions = purposes.count(TRANSCRIPT_EXTRACT_PURPOSE)
        assert extractions == len(chunks) - made, "only the unfinished chunks"
        assert TRANSCRIPT_FLOW_PURPOSE in purposes
        assert flow_versions(factory, project_id) == 1, "finished on the second request"
    finally:
        purge_project(factory, project_id)
