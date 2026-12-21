"""Durable per-batch checkpoints (F2, batch 2).

These are database tests, because durability is the whole property under test
and it cannot be demonstrated against a fake. They use the same `_test` database
every other DB test uses, and each writes through a store bound to its own
session factory so nothing leaks between them.

What they pin:

* **durability** — a committed checkpoint survives the rollback of the session
  the reconstruction itself runs on, which is the failure this exists to fix:
  `app.api.v1.flow` commits only on success, so anything written on that session
  is lost with it;
* **gated reuse** — a checkpoint is reused only when its segments and its
  planner version still match, so a re-ingested capture or a changed planner
  invalidates it rather than mixing eras of output;
* **idempotency** — recording a batch twice leaves one row, so a retry and a
  resume are the same operation;
* **safe content** — no prompt and no model text is stored.
"""

import uuid
from collections.abc import Iterator

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session, sessionmaker

from app.flow.checkpoints import (
    PLANNER_VERSION,
    Checkpoint,
    CheckpointStore,
    fingerprint_segments,
)
from app.models.enums import ChunkStatus, ProcessingRunStatus
from app.models.processing import ProcessingRun, ProcessingRunChunk

PURPOSE = "flow_reconstruction_stage1"
SEGMENTS = ("seg_aaaaaa_0001", "seg_aaaaaa_0002", "seg_aaaaaa_0003")
OUTPUT = {"screens": [{"screen_id": "s1"}]}


@pytest.fixture
def factory(db_engine: sa.Engine) -> sessionmaker[Session]:
    """Sessions on the test engine, as the store makes its own."""
    return sessionmaker(bind=db_engine, expire_on_commit=False)


@pytest.fixture
def store(factory: sessionmaker[Session]) -> CheckpointStore:
    return CheckpointStore(factory)


@pytest.fixture
def run_id(factory: sessionmaker[Session], db_engine: sa.Engine) -> Iterator[uuid.UUID]:
    """A committed project and run for checkpoints to hang on.

    Committed rather than rolled back, because a checkpoint's whole point is to
    outlive a transaction - so its parent row has to be real. Cleaned up
    afterwards, cascade taking the chunks with it.
    """
    from app.models import Project, Website

    with factory() as session:
        website = Website(name=f"cp {uuid.uuid4().hex[:8]}", base_url="https://e.test")
        project = Project(website=website, name="checkpoint test")
        session.add(project)
        session.flush()
        run = ProcessingRun(project_id=project.id, status=ProcessingRunStatus.RUNNING)
        session.add(run)
        session.commit()
        identifier, project_id = run.id, project.id
    try:
        yield identifier
    finally:
        with factory() as session:
            session.execute(sa.delete(Project).where(Project.id == project_id))
            session.execute(sa.delete(Website).where(Website.name.like("cp %")))
            session.commit()


# --- durability ----------------------------------------------------------------


def test_a_checkpoint_survives_a_rollback_of_the_run_session(
    store: CheckpointStore, run_id: uuid.UUID, db_engine: sa.Engine
) -> None:
    """The failure being fixed: the router rolls back, the checkpoint stays.

    A reconstruction's own session is the one `app.api.v1.flow` discards on
    failure. The store writes on a session of its own and commits, so a batch
    that completed before the failure is still there afterwards.
    """
    reconstruction = Session(bind=db_engine)
    try:
        store.record_completed(
            run_id, purpose=PURPOSE, chunk_index=0, segment_ids=SEGMENTS, output=OUTPUT
        )
        # Whatever the reconstruction had pending is thrown away.
        reconstruction.rollback()
    finally:
        reconstruction.close()

    saved = store.load(run_id)
    assert len(saved) == 1
    assert saved[0].status is ChunkStatus.COMPLETED
    assert saved[0].output == OUTPUT


def test_a_checkpoint_survives_a_new_process(
    store: CheckpointStore, factory: sessionmaker[Session], run_id: uuid.UUID
) -> None:
    """Simulated restart: a brand new store, nothing carried in memory."""
    store.record_completed(
        run_id, purpose=PURPOSE, chunk_index=0, segment_ids=SEGMENTS, output=OUTPUT
    )

    restarted = CheckpointStore(factory)
    reusable = restarted.reusable(run_id, purpose=PURPOSE)

    assert set(reusable) == {0}
    assert reusable[0].reusable_for(segment_ids=SEGMENTS)


def test_completed_batches_are_reusable_and_a_failed_one_is_not(
    store: CheckpointStore, run_id: uuid.UUID
) -> None:
    store.record_completed(
        run_id, purpose=PURPOSE, chunk_index=0, segment_ids=SEGMENTS, output=OUTPUT
    )
    store.record_failed(
        run_id,
        purpose=PURPOSE,
        chunk_index=1,
        segment_ids=("seg_aaaaaa_0004",),
        error_message="provider output did not match the requested schema",
        error_details={"stage": PURPOSE, "problem_count": 2},
    )

    reusable = store.reusable(run_id, purpose=PURPOSE)
    assert set(reusable) == {0}, "a failed batch is always reprocessed"

    everything = {c.chunk_index: c for c in store.load(run_id)}
    assert everything[1].status is ChunkStatus.FAILED
    assert everything[1].output is None


# --- gated reuse ---------------------------------------------------------------


def test_a_checkpoint_is_not_reused_for_different_segments() -> None:
    """A re-ingested capture mints new IDs, so the old output is not an answer."""
    checkpoint = Checkpoint(
        purpose=PURPOSE,
        chunk_index=0,
        status=ChunkStatus.COMPLETED,
        segment_ids=SEGMENTS,
        input_fingerprint=fingerprint_segments(SEGMENTS),
        planner_version=PLANNER_VERSION,
        output=OUTPUT,
    )

    assert checkpoint.reusable_for(segment_ids=SEGMENTS)
    assert not checkpoint.reusable_for(segment_ids=("seg_bbbbbb_0001",))
    assert not checkpoint.reusable_for(segment_ids=SEGMENTS[:2]), "a subset is not the batch"
    assert not checkpoint.reusable_for(segment_ids=(*SEGMENTS, "seg_aaaaaa_0009")), (
        "nor is a superset"
    )


def test_a_checkpoint_from_another_planner_is_not_reused() -> None:
    checkpoint = Checkpoint(
        purpose=PURPOSE,
        chunk_index=0,
        status=ChunkStatus.COMPLETED,
        segment_ids=SEGMENTS,
        input_fingerprint=fingerprint_segments(SEGMENTS),
        planner_version=PLANNER_VERSION + 1,
        output=OUTPUT,
    )

    assert not checkpoint.reusable_for(segment_ids=SEGMENTS)
    assert checkpoint.reusable_for(segment_ids=SEGMENTS, planner_version=PLANNER_VERSION + 1)


def test_a_completed_checkpoint_with_no_output_is_not_reused() -> None:
    checkpoint = Checkpoint(
        purpose=PURPOSE,
        chunk_index=0,
        status=ChunkStatus.COMPLETED,
        segment_ids=SEGMENTS,
        input_fingerprint=fingerprint_segments(SEGMENTS),
        planner_version=PLANNER_VERSION,
        output=None,
    )
    assert not checkpoint.reusable_for(segment_ids=SEGMENTS)


def test_the_segment_order_does_not_change_the_fingerprint() -> None:
    """What identifies a batch is which evidence it answers about."""
    assert fingerprint_segments(SEGMENTS) == fingerprint_segments(reversed(SEGMENTS))
    assert fingerprint_segments(SEGMENTS) != fingerprint_segments(SEGMENTS[:2])


def test_a_stage_only_sees_its_own_checkpoints(store: CheckpointStore, run_id: uuid.UUID) -> None:
    """Stage 1 batch 0 and stage 2 batch 0 are different batches."""
    store.record_completed(
        run_id,
        purpose="flow_reconstruction_stage1",
        chunk_index=0,
        segment_ids=SEGMENTS,
        output={"screens": []},
    )
    store.record_completed(
        run_id,
        purpose="flow_reconstruction_stage2",
        chunk_index=0,
        segment_ids=SEGMENTS,
        output={"navigation": []},
    )

    assert set(store.reusable(run_id, purpose="flow_reconstruction_stage1")) == {0}
    assert store.reusable(run_id, purpose="flow_reconstruction_stage1")[0].output == {"screens": []}
    assert store.reusable(run_id, purpose="flow_reconstruction_stage2")[0].output == {
        "navigation": []
    }
    assert len(store.load(run_id)) == 2


# --- idempotency ---------------------------------------------------------------


def test_recording_the_same_batch_twice_leaves_one_row(
    store: CheckpointStore, factory: sessionmaker[Session], run_id: uuid.UUID
) -> None:
    for _ in range(3):
        store.record_completed(
            run_id, purpose=PURPOSE, chunk_index=0, segment_ids=SEGMENTS, output=OUTPUT
        )

    with factory() as session:
        count = session.execute(
            sa.select(sa.func.count())
            .select_from(ProcessingRunChunk)
            .where(ProcessingRunChunk.processing_run_id == run_id)
        ).scalar()
    assert count == 1, "a retry updates its checkpoint rather than adding one"


def test_a_retry_after_a_failure_replaces_the_failure(
    store: CheckpointStore, run_id: uuid.UUID
) -> None:
    store.record_failed(
        run_id,
        purpose=PURPOSE,
        chunk_index=0,
        segment_ids=SEGMENTS,
        error_message="provider call failed",
    )
    assert store.reusable(run_id, purpose=PURPOSE) == {}

    store.record_completed(
        run_id, purpose=PURPOSE, chunk_index=0, segment_ids=SEGMENTS, output=OUTPUT
    )
    reusable = store.reusable(run_id, purpose=PURPOSE)

    assert set(reusable) == {0}
    assert reusable[0].output == OUTPUT
    saved = store.load(run_id)
    assert len(saved) == 1, "and still one row"
    assert saved[0].status is ChunkStatus.COMPLETED


def test_a_rerun_with_the_same_inputs_reuses_everything(
    store: CheckpointStore, run_id: uuid.UUID
) -> None:
    """Idempotent rerun: nothing needs reprocessing the second time."""
    batches = {0: SEGMENTS, 1: ("seg_aaaaaa_0004", "seg_aaaaaa_0005")}
    for index, ids in batches.items():
        store.record_completed(
            run_id,
            purpose=PURPOSE,
            chunk_index=index,
            segment_ids=ids,
            output={"screens": [{"screen_id": f"s{index}"}]},
        )

    reusable = store.reusable(run_id, purpose=PURPOSE)
    assert all(reusable[index].reusable_for(segment_ids=ids) for index, ids in batches.items())


# --- stored content is safe ----------------------------------------------------


def test_no_prompt_or_model_text_is_stored(
    store: CheckpointStore, factory: sessionmaker[Session], run_id: uuid.UUID
) -> None:
    """Only the validated artifact, as `LLMError.raw_output` is also withheld."""
    store.record_completed(
        run_id,
        purpose=PURPOSE,
        chunk_index=0,
        segment_ids=SEGMENTS,
        output=OUTPUT,
        prompt_version=9,
    )

    with factory() as session:
        row = session.execute(
            sa.select(ProcessingRunChunk).where(ProcessingRunChunk.processing_run_id == run_id)
        ).scalar_one()

    stored = {column.name for column in row.__table__.columns}
    assert "prompt" not in stored
    assert "raw_output" not in stored
    assert row.prompt_version == 9, "the version is recorded; the text is not"
    assert row.output == OUTPUT


def test_a_failure_stores_only_a_scrubbed_diagnostic(
    store: CheckpointStore, factory: sessionmaker[Session], run_id: uuid.UUID
) -> None:
    store.record_failed(
        run_id,
        purpose=PURPOSE,
        chunk_index=0,
        segment_ids=SEGMENTS,
        error_message="the reconstructed flow leaves recorded observations unrepresented",
        error_details={"stage": PURPOSE, "problem_count": 3, "problem_kinds": {"x": 3}},
    )

    with factory() as session:
        row = session.execute(
            sa.select(ProcessingRunChunk).where(ProcessingRunChunk.processing_run_id == run_id)
        ).scalar_one()

    assert row.output is None
    assert set(row.error_details) == {"stage", "problem_count", "problem_kinds"}


def test_an_empty_run_has_no_checkpoints(store: CheckpointStore, run_id: uuid.UUID) -> None:
    assert store.load(run_id) == []
    assert store.reusable(run_id, purpose=PURPOSE) == {}


# --- compatibility -------------------------------------------------------------


def test_a_run_from_before_checkpointing_reads_as_having_none(
    factory: sessionmaker[Session], run_id: uuid.UUID
) -> None:
    """Existing records are unaffected: the relationship is simply empty."""
    with factory() as session:
        run = session.get(ProcessingRun, run_id)
        assert run is not None
        assert run.chunks == []


# --- continuation progress -------------------------------------------------------


def test_a_continuation_is_stored_pending_so_no_reader_mistakes_it_for_a_result(
    store: CheckpointStore, factory: sessionmaker[Session], run_id: uuid.UUID
) -> None:
    """The safety argument for storing part-way work in this table at all.

    A continuation envelope holds items that validated individually and have
    **not** been merged, validated as a whole, or judged by the completeness
    rules. Every restore path filters on `COMPLETED`, so none of them can see
    it — which is what stops a partial collection being reused as a finished
    batch.
    """
    envelope = {"envelope_version": 1, "collection": "screens", "items": [{"screen_id": "s1"}]}
    store.record_continuation(
        run_id,
        purpose=PURPOSE,
        chunk_index=0,
        segment_ids=SEGMENTS,
        envelope=envelope,
        fingerprint="req-digest",
    )

    with factory() as session:
        row = session.execute(
            sa.select(ProcessingRunChunk).where(ProcessingRunChunk.processing_run_id == run_id)
        ).scalar_one()
    assert row.status is ChunkStatus.PENDING

    assert store.reusable(run_id, purpose=PURPOSE) == {}, "invisible to the resume path"
    restored = store.continuation_for(
        run_id, purpose=PURPOSE, chunk_index=0, fingerprint="req-digest"
    )
    assert restored == envelope, "but readable by the one reader meant to see it"


def test_a_stored_continuation_is_gated_on_the_request_it_belongs_to(
    store: CheckpointStore, run_id: uuid.UUID
) -> None:
    """Continuing an answer to a different question is worse than starting over."""
    store.record_continuation(
        run_id,
        purpose=PURPOSE,
        chunk_index=0,
        segment_ids=SEGMENTS,
        envelope={"collection": "screens"},
        fingerprint="req-a",
    )

    assert (
        store.continuation_for(run_id, purpose=PURPOSE, chunk_index=0, fingerprint="req-a")
        is not None
    )
    assert (
        store.continuation_for(run_id, purpose=PURPOSE, chunk_index=0, fingerprint="req-b") is None
    )
    assert (
        store.continuation_for(run_id, purpose=PURPOSE, chunk_index=1, fingerprint="req-a") is None
    )
    assert (
        store.continuation_for(run_id, purpose="other_stage", chunk_index=0, fingerprint="req-a")
        is None
    )


def test_completing_a_unit_supersedes_its_continuation_envelope(
    store: CheckpointStore, factory: sessionmaker[Session], run_id: uuid.UUID
) -> None:
    """One row per unit, so there is no window where both exist.

    The envelope is scaffolding for a result; when the result arrives it takes
    the row over. Nothing has to be garbage-collected, and a later reader
    cannot find a stale partial beside the finished artifact.
    """
    store.record_continuation(
        run_id,
        purpose=PURPOSE,
        chunk_index=0,
        segment_ids=SEGMENTS,
        envelope={"collection": "screens", "items": [{"screen_id": "s1"}]},
        fingerprint="req-digest",
    )
    store.record_completed(
        run_id,
        purpose=PURPOSE,
        chunk_index=0,
        segment_ids=SEGMENTS,
        output=OUTPUT,
        prompt_version=3,
    )

    with factory() as session:
        rows = (
            session.execute(
                sa.select(ProcessingRunChunk).where(ProcessingRunChunk.processing_run_id == run_id)
            )
            .scalars()
            .all()
        )

    assert len(rows) == 1, "the same unit, not a second row"
    assert rows[0].status is ChunkStatus.COMPLETED
    assert rows[0].output == OUTPUT, "the artifact, not the envelope"
    assert (
        store.continuation_for(run_id, purpose=PURPOSE, chunk_index=0, fingerprint="req-digest")
        is None
    )
    assert 0 in store.reusable(run_id, purpose=PURPOSE), "and now it is reusable"


def test_recording_continuation_progress_twice_keeps_one_row(
    store: CheckpointStore, factory: sessionmaker[Session], run_id: uuid.UUID
) -> None:
    """Every part writes, so this happens once per part of every continuation."""
    for count in (1, 2, 3):
        store.record_continuation(
            run_id,
            purpose=PURPOSE,
            chunk_index=0,
            segment_ids=SEGMENTS,
            envelope={
                "collection": "screens",
                "items": [{"screen_id": f"s{i}"} for i in range(count)],
            },
            fingerprint="req-digest",
        )

    with factory() as session:
        rows = (
            session.execute(
                sa.select(ProcessingRunChunk).where(ProcessingRunChunk.processing_run_id == run_id)
            )
            .scalars()
            .all()
        )

    assert len(rows) == 1
    stored = store.continuation_for(
        run_id, purpose=PURPOSE, chunk_index=0, fingerprint="req-digest"
    )
    assert stored is not None
    assert len(stored["items"]) == 3, "the latest part's accumulation"


def test_a_continuation_envelope_survives_the_run_session_being_rolled_back(
    store: CheckpointStore, run_id: uuid.UUID, db_engine: sa.Engine
) -> None:
    """The same durability property a completed checkpoint has, for the same reason."""
    with Session(bind=db_engine) as doomed:
        doomed.begin()
        store.record_continuation(
            run_id,
            purpose=PURPOSE,
            chunk_index=0,
            segment_ids=SEGMENTS,
            envelope={"collection": "screens", "items": [{"screen_id": "s1"}]},
            fingerprint="req-digest",
        )
        doomed.rollback()

    assert (
        store.continuation_for(run_id, purpose=PURPOSE, chunk_index=0, fingerprint="req-digest")
        is not None
    )
