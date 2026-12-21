"""Resume across the *later* transcript stages, and across concurrent runs.

Extraction was checkpointed first because it is the longest part of a run. The
stages after it were not, so a representation failure still threw away a
synthesis and a navigation call, and a second request re-paid for both. Those
three stages each produce **one** combined artifact rather than a result per
chunk, so they are checkpointed around that unit — at `chunk_index=0`, against a
digest of the chain they depend on — rather than pretending to be per-chunk.

The dependency chain is what makes invalidation proportionate::

    source text -> evidence -> draft (synthesis) -> flow (navigation) -> flow (representation)

A change at any link invalidates that link and everything below it, and nothing
above it. These tests walk the chain and check each of those statements, rather
than asserting that "a checkpoint exists".

They also cover the two identity defects the previous round left open:

* a fingerprint over segment **ids** could not see an edit under an unchanged
  id, so an obsolete answer was reusable;
* checkpoint lookup is scoped to the project, so two runs of one project — two
  documents processed separately — could read each other's rows at the same
  chunk index.

Both are now settled by the same mechanism, which is why they are tested
together: identity includes the content a stage was actually sent.

These tests commit on purpose and purge what they create, reusing the capture
path's `purge_project`. Offline: the provider is scripted.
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
    fingerprint_artifact,
    fingerprint_dependency,
    fingerprint_inputs,
)
from app.flow.prompt import (
    TRANSCRIPT_FLOW_PROMPT_VERSION,
    TRANSCRIPT_NAVIGATION_PROMPT_VERSION,
)
from app.flow.service import (
    CHUNK_EXECUTION_FAILED,
    TRANSCRIPT_EXTRACT_PURPOSE,
    TRANSCRIPT_FLOW_PURPOSE,
    TRANSCRIPT_NAVIGATION_PURPOSE,
    TRANSCRIPT_REPRESENT_PURPOSE,
)
from app.flow.transcript import chunk_segments
from app.models.enums import ChunkStatus
from tests.test_flow_long_walkthrough import purge_project
from tests.test_flow_transcript import calls_of, script_for
from tests.test_flow_transcript_resume import (
    _rekey,
    flow_versions,
    seed_committed,
    service_for,
)
from tests.transcript_flow_fixtures import english_segments


@pytest.fixture
def factory(db_engine: sa.Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=db_engine, expire_on_commit=False)


@pytest.fixture
def committed(factory: sessionmaker[Session]) -> Iterator[tuple[uuid.UUID, list[Any]]]:
    document_id = uuid.uuid4()
    segments = _rekey(english_segments(), document_id)
    project_id = seed_committed(factory, segments, document_id)
    try:
        yield project_id, segments
    finally:
        purge_project(factory, project_id)


def saved_by_purpose(factory: sessionmaker[Session], project_id: uuid.UUID) -> dict[str, list[Any]]:
    grouped: dict[str, list[Any]] = {}
    for checkpoint in CheckpointStore(factory).load_for_project(project_id):
        grouped.setdefault(checkpoint.purpose, []).append(checkpoint)
    return grouped


def purposes_of(service: Any) -> list[str]:
    return [call.purpose for call in calls_of(service)]


# --- 1. the global stages are checkpointed -------------------------------------


def test_a_successful_run_checkpoints_synthesis_navigation_and_representation(
    factory: sessionmaker[Session], committed: tuple[uuid.UUID, list[Any]]
) -> None:
    """One row each, at index 0, because each produces one combined artifact."""
    project_id, segments = committed
    # `drop=1` leaves a finding unrepresented, so representation really runs.
    script, _ = script_for(segments, drop=1)

    with factory() as session:
        service = service_for(factory, *script)
        service.reconstruct(session, project_id=project_id)
        session.commit()

    saved = saved_by_purpose(factory, project_id)
    for purpose in (
        TRANSCRIPT_FLOW_PURPOSE,
        TRANSCRIPT_NAVIGATION_PURPOSE,
        TRANSCRIPT_REPRESENT_PURPOSE,
    ):
        rows = saved.get(purpose, [])
        assert len(rows) == 1, f"{purpose} is one unit of work, not many"
        assert rows[0].chunk_index == 0
        assert rows[0].status is ChunkStatus.COMPLETED
        assert rows[0].output is not None
    # And extraction is still per chunk, which is a different unit.
    assert len(saved[TRANSCRIPT_EXTRACT_PURPOSE]) == len(chunk_segments(segments))


def test_synthesis_is_keyed_on_the_evidence_it_was_given(
    factory: sessionmaker[Session], committed: tuple[uuid.UUID, list[Any]]
) -> None:
    """Its identity is the dependency chain, not a segment range."""
    project_id, segments = committed
    script, evidence = script_for(segments)

    with factory() as session:
        service = service_for(factory, *script)
        service.reconstruct(session, project_id=project_id)
        session.commit()

    from app.flow.transcript import TranscriptEvidenceBatch

    synthesis = saved_by_purpose(factory, project_id)[TRANSCRIPT_FLOW_PURPOSE][0]
    recorded = synthesis.input_fingerprint
    assert synthesis.prompt_version == TRANSCRIPT_FLOW_PROMPT_VERSION
    assert synthesis.reusable_for(
        fingerprint=recorded, prompt_version=TRANSCRIPT_FLOW_PROMPT_VERSION
    )
    # It is a dependency digest over the source *and* the evidence, not a
    # segment range: the segments alone do not identify it.
    assert recorded != fingerprint_inputs(segments)
    # Different evidence, same segments: not the same question. Built from the
    # real chain so the assertion does not restate the service's own recipe —
    # what matters is that changing the evidence link changes the identity.
    assert not synthesis.reusable_for(
        fingerprint=fingerprint_dependency(
            fingerprint_inputs(segments),
            fingerprint_artifact(TranscriptEvidenceBatch(evidence=[])),
        ),
        prompt_version=TRANSCRIPT_FLOW_PROMPT_VERSION,
    )
    assert evidence, "the fixture really did produce evidence"


# --- 2/3. failure in a later stage, then resume --------------------------------


def test_a_synthesis_failure_resumes_without_repeating_extraction(
    factory: sessionmaker[Session], committed: tuple[uuid.UUID, list[Any]]
) -> None:
    project_id, segments = committed
    chunks = chunk_segments(segments)
    script, _ = script_for(segments)

    with factory() as session:
        failing = service_for(factory, *script[: len(chunks)], LLMError("synthesis"))
        with pytest.raises(LLMError):
            failing.reconstruct(session, project_id=project_id)

    saved = saved_by_purpose(factory, project_id)
    assert len(saved[TRANSCRIPT_EXTRACT_PURPOSE]) == len(chunks)
    assert TRANSCRIPT_FLOW_PURPOSE not in saved, "synthesis never completed"
    assert flow_versions(factory, project_id) == 0

    with factory() as session:
        resumed = service_for(factory, *script[len(chunks) :])
        resumed.reconstruct(session, project_id=project_id)
        session.commit()

    assert TRANSCRIPT_EXTRACT_PURPOSE not in purposes_of(resumed)
    assert flow_versions(factory, project_id) == 1


def test_a_representation_failure_resumes_without_repeating_synthesis(
    factory: sessionmaker[Session], committed: tuple[uuid.UUID, list[Any]]
) -> None:
    """The gap this workstream closed: synthesis and navigation were re-paid."""
    project_id, segments = committed
    chunks = chunk_segments(segments)
    script, _ = script_for(segments, drop=1)
    upstream = len(chunks) + 2  # extraction + synthesis + navigation

    with factory() as session:
        failing = service_for(factory, *script[:upstream], LLMError("representation"))
        with pytest.raises(LLMError):
            failing.reconstruct(session, project_id=project_id)

    saved = saved_by_purpose(factory, project_id)
    assert len(saved[TRANSCRIPT_EXTRACT_PURPOSE]) == len(chunks)
    assert len(saved[TRANSCRIPT_FLOW_PURPOSE]) == 1, "synthesis survived"
    assert len(saved[TRANSCRIPT_NAVIGATION_PURPOSE]) == 1, "navigation survived"
    assert TRANSCRIPT_REPRESENT_PURPOSE not in saved
    assert flow_versions(factory, project_id) == 0

    with factory() as session:
        resumed = service_for(factory, *script[upstream:])
        resumed.reconstruct(session, project_id=project_id)
        session.commit()
        purposes = purposes_of(resumed)

    assert TRANSCRIPT_EXTRACT_PURPOSE not in purposes
    assert TRANSCRIPT_FLOW_PURPOSE not in purposes, "synthesis was reused"
    assert TRANSCRIPT_NAVIGATION_PURPOSE not in purposes, "navigation was reused"
    assert flow_versions(factory, project_id) == 1


def test_a_navigation_failure_reuses_extraction_and_synthesis(
    factory: sessionmaker[Session], committed: tuple[uuid.UUID, list[Any]]
) -> None:
    project_id, segments = committed
    chunks = chunk_segments(segments)
    script, _ = script_for(segments)
    upstream = len(chunks) + 1

    with factory() as session:
        failing = service_for(factory, *script[:upstream], LLMError("navigation"))
        with pytest.raises(LLMError):
            failing.reconstruct(session, project_id=project_id)

    saved = saved_by_purpose(factory, project_id)
    assert len(saved[TRANSCRIPT_FLOW_PURPOSE]) == 1
    assert TRANSCRIPT_NAVIGATION_PURPOSE not in saved

    with factory() as session:
        resumed = service_for(factory, *script[upstream:])
        resumed.reconstruct(session, project_id=project_id)
        session.commit()
        purposes = purposes_of(resumed)

    assert purposes.count(TRANSCRIPT_FLOW_PURPOSE) == 0
    assert purposes.count(TRANSCRIPT_NAVIGATION_PURPOSE) == 1
    assert flow_versions(factory, project_id) == 1


# --- 9. an execution failure is labelled as one --------------------------------


def test_an_execution_failure_is_distinguished_from_a_deliberate_stop(
    factory: sessionmaker[Session], committed: tuple[uuid.UUID, list[Any]]
) -> None:
    """`FAILED` says a unit is unfinished; the diagnostic says why.

    A ceiling stop and a real failure are both `FAILED`, and retrying them means
    different things, so the kind is carried in the structured diagnostic the
    row already has rather than in a fourth enum value.
    """
    project_id, segments = committed
    script, _ = script_for(segments)

    with factory() as session:
        failing = service_for(factory, script[0], LLMError("the provider gave up"))
        with pytest.raises(LLMError) as exc:
            failing.reconstruct(session, project_id=project_id)

    assert exc.value.details["failure_kind"] == CHUNK_EXECUTION_FAILED
    assert exc.value.details["resumable"] is True

    from app.models.processing import ProcessingRunChunk

    with factory() as session:
        row = (
            session.execute(
                sa.select(ProcessingRunChunk)
                .where(
                    ProcessingRunChunk.processing_run_id
                    == uuid.UUID(exc.value.details["processing_run_id"])
                )
                .where(ProcessingRunChunk.status == ChunkStatus.FAILED)
            )
            .scalars()
            .one()
        )
        assert row.error_details["failure_kind"] == CHUNK_EXECUTION_FAILED


# --- 5/6. content and ordering identity ----------------------------------------


def test_editing_a_segment_under_the_same_id_invalidates_its_chunk(
    factory: sessionmaker[Session], committed: tuple[uuid.UUID, list[Any]]
) -> None:
    """The defect this closed: ids alone could not see a content change.

    The row is still there, the index still matches, and the segment ids are
    identical — only the text differs. The old identity rule would have reused
    an answer about wording the source no longer has.
    """
    project_id, segments = committed
    script, _ = script_for(segments)

    with factory() as session:
        first = service_for(factory, *script)
        first.reconstruct(session, project_id=project_id)
        session.commit()

    before = saved_by_purpose(factory, project_id)[TRANSCRIPT_EXTRACT_PURPOSE]
    assert before

    # Edit the first segment in place, keeping its id and ordinal.
    from app.models.document import SourceSegment as SourceSegmentRow

    with factory() as session:
        row = (
            session.execute(
                sa.select(SourceSegmentRow).where(
                    SourceSegmentRow.segment_id == segments[0].segment_id
                )
            )
            .scalars()
            .one()
        )
        row.text = "Analyst: an entirely different requirement was stated here."
        session.commit()

    # Only the edited chunk is re-asked, so the script is that one batch
    # followed by the downstream stages.
    with factory() as session:
        again = service_for(factory, script[0], *script[len(chunk_segments(segments)) :])
        again.reconstruct(session, project_id=project_id)
        session.commit()
        purposes = purposes_of(again)

    # The chunk holding the edited segment is re-extracted. The later chunks are
    # untouched, so they are still reused — the invalidation is proportionate.
    extractions = purposes.count(TRANSCRIPT_EXTRACT_PURPOSE)
    assert extractions >= 1, "the edited chunk was re-extracted"
    assert extractions < len(chunk_segments(segments)), (
        "and the chunks that did not change were still reused"
    )
    # Everything downstream of the edit is invalidated too, because the evidence
    # digest changed.
    assert TRANSCRIPT_FLOW_PURPOSE in purposes, "synthesis was redone"


def test_reordering_changes_chunk_identity() -> None:
    """Order decides chunk membership, so it is part of the input digest."""
    segments = english_segments()
    forward = chunk_segments(segments)[0]
    backward = chunk_segments(list(reversed(segments)))[0]

    assert fingerprint_inputs(forward.segments) != fingerprint_inputs(backward.segments)
    # And the same segments in the same order are the same input.
    assert fingerprint_inputs(forward.segments) == fingerprint_inputs(
        chunk_segments(segments)[0].segments
    )


# --- 7. only the affected stages are invalidated -------------------------------


def test_a_changed_navigation_prompt_leaves_synthesis_reusable(
    factory: sessionmaker[Session], committed: tuple[uuid.UUID, list[Any]]
) -> None:
    """The smallest correct invalidation, not all-or-nothing."""
    project_id, segments = committed
    script, _ = script_for(segments)

    with factory() as session:
        service = service_for(factory, *script)
        service.reconstruct(session, project_id=project_id)
        session.commit()

    saved = saved_by_purpose(factory, project_id)
    synthesis = saved[TRANSCRIPT_FLOW_PURPOSE][0]
    navigation = saved[TRANSCRIPT_NAVIGATION_PURPOSE][0]

    # A navigation prompt change refuses the navigation checkpoint...
    assert not navigation.reusable_for(
        fingerprint=navigation.input_fingerprint,
        prompt_version=TRANSCRIPT_NAVIGATION_PROMPT_VERSION + 1,
    )
    # ...and says nothing about synthesis, which is upstream of it.
    assert synthesis.reusable_for(
        fingerprint=synthesis.input_fingerprint,
        prompt_version=TRANSCRIPT_FLOW_PROMPT_VERSION,
    )


def test_a_stored_output_that_no_longer_parses_is_not_reused(
    factory: sessionmaker[Session], committed: tuple[uuid.UUID, list[Any]]
) -> None:
    """A database row is not evidence that the answer in it is usable."""
    project_id, segments = committed
    chunks = chunk_segments(segments)
    script, _ = script_for(segments)

    with factory() as session:
        service = service_for(factory, *script)
        service.reconstruct(session, project_id=project_id)
        session.commit()

    # Corrupt the stored synthesis output, keeping its identity intact.
    from app.models.processing import ProcessingRunChunk

    with factory() as session:
        row = (
            session.execute(
                sa.select(ProcessingRunChunk).where(
                    ProcessingRunChunk.purpose == TRANSCRIPT_FLOW_PURPOSE
                )
            )
            .scalars()
            .one()
        )
        row.output = {"not": "a flow draft"}
        session.commit()

    with factory() as session:
        again = service_for(factory, *script[len(chunks) :])
        again.reconstruct(session, project_id=project_id)
        session.commit()
        purposes = purposes_of(again)

    assert TRANSCRIPT_FLOW_PURPOSE in purposes, "the unusable row was re-asked, not trusted"
    assert flow_versions(factory, project_id) == 2


# --- 8. two runs of one project --------------------------------------------------


def test_two_documents_of_one_project_do_not_consume_each_others_checkpoints(
    factory: sessionmaker[Session],
) -> None:
    """Checkpoint lookup is per project, so identity has to do the separating.

    Both runs plan a chunk 0, both store it under the same project, and the rows
    are only told apart by what each call was actually sent. Before identity
    included content this was the shape that could cross over.
    """
    from app.models import Project, Website
    from app.models.document import Document
    from app.models.document import SourceSegment as SourceSegmentRow

    first_doc, second_doc = uuid.uuid4(), uuid.uuid4()
    first_segments = _rekey(english_segments()[:20], first_doc)
    second_segments = [
        segment.model_copy(update={"text": f"Developer: a different topic, turn {index}."})
        for index, segment in enumerate(_rekey(english_segments()[:20], second_doc))
    ]

    with factory() as session:
        website = Website(name=f"two {uuid.uuid4().hex[:8]}", base_url="https://example.test")
        project = Project(website=website, name="two documents")
        session.add(project)
        session.flush()
        for document_id, segments in (
            (first_doc, first_segments),
            (second_doc, second_segments),
        ):
            session.add(
                Document(
                    id=document_id,
                    project_id=project.id,
                    filename=f"{document_id}.transcript",
                    source_type="transcript",
                    storage_path="inline://test/x.transcript",
                    metadata_={"adapter": "transcript", "input_format": "transcript"},
                )
            )
            session.flush()
            for segment in segments:
                session.add(
                    SourceSegmentRow(
                        document_id=document_id,
                        segment_id=segment.segment_id,
                        text=segment.text,
                        source_type="transcript",
                        ordinal=segment.ordinal,
                        metadata_={},
                    )
                )
        session.commit()
        project_id = project.id

    try:
        first_script, _ = script_for(first_segments)
        second_script, _ = script_for(second_segments)

        with factory() as session:
            run_a = service_for(factory, *first_script)
            run_a.reconstruct(session, project_id=project_id, document_ids=[first_doc])
            session.commit()

        # The second document's run must not take the first's answers, even
        # though they share a project and both start at chunk index 0.
        with factory() as session:
            run_b = service_for(factory, *second_script)
            run_b.reconstruct(session, project_id=project_id, document_ids=[second_doc])
            session.commit()
            b_purposes = purposes_of(run_b)

        assert b_purposes.count(TRANSCRIPT_EXTRACT_PURPOSE) == len(
            chunk_segments(second_segments)
        ), "the second document was extracted on its own evidence"
        assert TRANSCRIPT_FLOW_PURPOSE in b_purposes, "and synthesised on its own"

        # Both documents' rows coexist, distinguished by fingerprint.
        extract_rows = saved_by_purpose(factory, project_id)[TRANSCRIPT_EXTRACT_PURPOSE]
        digests = {row.input_fingerprint for row in extract_rows}
        assert len(digests) == len(extract_rows), "no two units share an identity"

        # And the first document can still resume its own work.
        with factory() as session:
            again = service_for(factory, *first_script[len(chunk_segments(first_segments)) :])
            again.reconstruct(session, project_id=project_id, document_ids=[first_doc])
            session.commit()
            a_purposes = purposes_of(again)
        assert TRANSCRIPT_EXTRACT_PURPOSE not in a_purposes, "it reused its own chunks"
    finally:
        purge_project(factory, project_id)


# --- 13. idempotence --------------------------------------------------------------


def test_repeated_finalisation_reuses_everything_and_duplicates_nothing(
    factory: sessionmaker[Session], committed: tuple[uuid.UUID, list[Any]]
) -> None:
    """A third run makes no call at all and adds no entity to the flow."""
    project_id, segments = committed
    chunks = chunk_segments(segments)
    script, _ = script_for(segments)

    with factory() as session:
        first = service_for(factory, *script)
        first.reconstruct(session, project_id=project_id)
        session.commit()

    for _ in range(2):
        with factory() as session:
            later = service_for(factory)  # nothing scripted: any call would fail
            later.reconstruct(session, project_id=project_id)
            session.commit()
            assert purposes_of(later) == [], "every stage was reused"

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

    assert len(versions) == 3, "each request is still its own immutable version"
    shapes = [
        (
            len(version.artifact["screens"]),
            sum(len(s["elements"]) for s in version.artifact["screens"]),
            sum(len(s["actions"]) for s in version.artifact["screens"]),
            len(version.artifact["navigation"]),
            len(version.artifact["rules"]),
        )
        for version in versions
    ]
    assert shapes[0] == shapes[1] == shapes[2], "reconciliation converged, nothing doubled"

    # One row per unit per run, so a resume never leaves two answers for one unit.
    rows = saved_by_purpose(factory, project_id)
    assert len(rows[TRANSCRIPT_EXTRACT_PURPOSE]) == len(chunks)
    assert len(rows[TRANSCRIPT_FLOW_PURPOSE]) == 1
