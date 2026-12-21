"""The M3 transcript reconstruction path.

A QA conversation is not a walkthrough capture and is not a specification. The
single stage-1 call it used to get summarised 150 segments into eleven screens
and sixteen rules, and `traceability.ok` was `true` the whole time — every claim
it made *was* cited, and nothing could ask what the conversation established
that the flow never said.

These tests cover the path that asks that question: chunked extraction into
canonical evidence, a deterministic merge, synthesis from the evidence, and a
coverage audit that fails the run when a requirement is missing. They also pin
the two things most likely to go wrong by accident — that the walkthrough path
is untouched, and that language is content rather than routing.

**No provider is called.** Every response is a fixture driven through
`FakeProvider`, which validates each one against the schema the stage actually
requested, so the seam is exercised without a key or a network.
"""

import json
import uuid
from itertools import pairwise
from typing import Any

import pytest
from sqlalchemy.orm import Session

from app.config import Settings
from app.core.errors import (
    CompletenessError,
    LLMError,
    TraceabilityError,
)
from app.flow.prompt import (
    TRANSCRIPT_SECOND_LOOK_TASK,
    FlowPromptContext,
    build_transcript_evidence_retry_prompt,
    build_transcript_extraction_prompt,
)
from app.flow.service import (
    STAGE1_PURPOSE,
    STAGE1B_PURPOSE,
    STAGE2_PURPOSE,
    TRANSCRIPT_EVIDENCE_REPAIR_PURPOSE,
    TRANSCRIPT_EXTRACT_PURPOSE,
    TRANSCRIPT_FLOW_PURPOSE,
    TRANSCRIPT_NAVIGATION_PURPOSE,
    TRANSCRIPT_REPAIR_PURPOSE,
    TRANSCRIPT_REPRESENT_PURPOSE,
    TRANSCRIPT_SECOND_LOOK_PURPOSE,
    FlowReconstructionService,
)
from app.flow.transcript import (
    CHUNK_MAX_CHARS,
    CoverageState,
    EvidenceCategory,
    EvidenceStanding,
    TranscriptAdditions,
    TranscriptEvidenceBatch,
    audit_coverage,
    chunk_segments,
    merge_additions,
    merge_evidence,
    segments_for_second_look,
    splice_repaired_evidence,
)
from app.models import Document, FlowVersion, LLMCall, ProcessingRun, SourceSegment
from app.schemas.flow import Flow
from tests.fakes import FakeProvider
from tests.transcript_flow_fixtures import (
    ENGLISH_DOCUMENT_ID,
    ENGLISH_FINDINGS,
    FOREIGN_SEGMENT_ID,
    LOST_CLAUSES,
    PARAGRAPH_DOCUMENT_ID,
    PARAGRAPH_PAIRS,
    additions_for,
    batch_for,
    draft_for,
    empty_batch,
    english_evidence_batch,
    english_segments,
    evidence_item,
    flow_for,
    flow_missing,
    foreign_citation_defect,
    hinglish_segments,
    long_transcript_segments,
    merged_evidence,
    navigation_for,
    no_additions,
    paragraph_segments,
    synthesis_script,
    tamil_segments,
)

# --- harness -------------------------------------------------------------------


def seed_transcript(
    session: Session,
    project_id: uuid.UUID,
    segments: list[Any],
    *,
    document_id: uuid.UUID = ENGLISH_DOCUMENT_ID,
    source_type: str = "transcript",
    document_metadata: dict[str, Any] | None = None,
) -> None:
    """A transcript document and its segments, as ingestion would store them.

    `source_type` and `document_metadata` are overridable so one helper can seed
    both a native transcript and a conversation circulated as a PDF, which is
    the shape the real ShopSphere document has.
    """
    document = Document(
        id=document_id,
        project_id=project_id,
        filename="meeting.transcript",
        source_type=source_type,
        storage_path="inline://test/meeting.transcript",
        metadata_=document_metadata
        if document_metadata is not None
        else {"adapter": "transcript", "input_format": "transcript"},
    )
    session.add(document)
    session.flush()
    for segment in segments:
        session.add(
            SourceSegment(
                document_id=document.id,
                segment_id=segment.segment_id,
                text=segment.text,
                source_type=source_type,
                ordinal=segment.ordinal,
                start_time=segment.start_time,
                end_time=segment.end_time,
                metadata_=segment.metadata,
            )
        )
    session.flush()


def transcript_service(
    *responses: object,
    attempts: int = 1,
    max_segments: int | None = None,
    **setting_overrides: Any,
) -> FlowReconstructionService:
    return FlowReconstructionService(
        provider=FakeProvider(*responses),
        settings=Settings(_env_file=None, flow_repair_attempts=attempts, **setting_overrides),
        max_segments=max_segments,
    )


def calls_of(service: FlowReconstructionService) -> list[Any]:
    return service.provider.calls  # type: ignore[attr-defined]


def script_for(segments: list[Any], *, drop: int = 0) -> tuple[list[Any], list[Any]]:
    """The provider script a one-chunk transcript run consumes, and its evidence.

    Returns `(script, evidence)` so a test can assert against the same evidence
    the run was built from rather than restating it.
    """
    ids = [segment.segment_id for segment in segments]
    chunks = chunk_segments(segments)
    batches = [
        english_evidence_batch([s.segment_id for s in chunk.segments])
        if index == 0
        else empty_batch()
        for index, chunk in enumerate(chunks)
    ]
    evidence = merged_evidence(batches)
    script: list[Any] = [*batches, *synthesis_script(evidence, drop=drop)]
    if drop:
        script.append(additions_for(evidence[-drop:]))
    assert ids  # the fixture must have produced segments
    return script, evidence


def run_transcript(
    session: Session, project_id: uuid.UUID, segments: list[Any], *, drop: int = 0
) -> tuple[FlowReconstructionService, Any, list[Any]]:
    """Seed, reconstruct, and hand back the service, result and evidence."""
    seed_transcript(session, project_id, segments)
    script, evidence = script_for(segments, drop=drop)
    service = transcript_service(*script)
    result = service.reconstruct(session, project_id=project_id)
    return service, result, evidence


def stored_flow(session: Session, result: Any) -> Flow:
    return Flow.model_validate(session.get(FlowVersion, result.flow_version.id).artifact)


# --- A. strategy routing --------------------------------------------------------


def test_a_transcript_project_selects_the_transcript_path(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Routed on the input kind ingestion recorded, not on any setting."""
    service, _, _ = run_transcript(db_session, project_id, english_segments())

    purposes = [call.purpose for call in calls_of(service)]
    assert purposes[0] == TRANSCRIPT_EXTRACT_PURPOSE
    # Synthesis is two stages: screens/actions first, then navigation against a
    # schema narrowed to the IDs the first stage declared.
    assert purposes[-2] == TRANSCRIPT_FLOW_PURPOSE
    assert purposes[-1] == TRANSCRIPT_NAVIGATION_PURPOSE
    assert STAGE1_PURPOSE not in purposes, "the walkthrough path is not used"
    assert STAGE1B_PURPOSE not in purposes
    assert STAGE2_PURPOSE not in purposes


def test_the_transcript_path_is_chosen_whether_staging_is_on_or_off(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """`flow_staged_generation` governs the walkthrough split, not the kind of source."""
    segments = english_segments()
    seed_transcript(db_session, project_id, segments)
    script, _ = script_for(segments)

    for staged in (True, False):
        service = FlowReconstructionService(
            provider=FakeProvider(*script),
            settings=Settings(
                _env_file=None, flow_staged_generation=staged, flow_repair_attempts=1
            ),
        )
        service.reconstruct(db_session, project_id=project_id)
        assert calls_of(service)[0].purpose == TRANSCRIPT_EXTRACT_PURPOSE


@pytest.mark.parametrize(
    "capture", [english_segments, hinglish_segments, tamil_segments], ids=["en", "hi-en", "ta"]
)
def test_language_does_not_affect_strategy_selection(
    db_session: Session, project_id: uuid.UUID, capture: Any
) -> None:
    """One strategy for all three. No language branch exists to take."""
    segments = capture()
    seed_transcript(db_session, project_id, segments)
    script, _ = script_for(segments)
    service = transcript_service(*script)
    service.reconstruct(db_session, project_id=project_id)

    assert calls_of(service)[0].purpose == TRANSCRIPT_EXTRACT_PURPOSE


def test_a_walkthrough_project_still_selects_the_walkthrough_path(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """The regression that matters most: a capture is never seen as a transcript."""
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
            draft,
            *with_actions(draft, segments),
            merged_actions_navigation_data(segments),
        ),
        settings=Settings(_env_file=None, flow_staged_generation=True, flow_repair_attempts=0),
    )
    service.reconstruct(db_session, project_id=project_id)

    purposes = [call.purpose for call in calls_of(service)]
    assert purposes[0] == STAGE1_PURPOSE
    assert STAGE1B_PURPOSE in purposes
    assert purposes[-1] == STAGE2_PURPOSE
    assert not any(purpose.startswith("flow_transcript") for purpose in purposes)


def test_a_static_text_project_keeps_its_existing_path(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """A text document is not a transcript, and its behaviour is unchanged."""
    from tests.flow_fixtures import canonical_flow
    from tests.test_flow_service import seed_document

    seed_document(db_session, project_id)
    service = FlowReconstructionService(
        provider=FakeProvider(canonical_flow()),
        settings=Settings(_env_file=None, flow_staged_generation=False),
    )
    service.reconstruct(db_session, project_id=project_id)

    assert [call.purpose for call in calls_of(service)] == ["flow_reconstruction"]


# --- B. multilingual, one implementation ----------------------------------------


@pytest.mark.parametrize(
    "capture", [english_segments, hinglish_segments, tamil_segments], ids=["en", "hi-en", "ta"]
)
def test_the_same_architecture_reconstructs_every_language(
    db_session: Session, project_id: uuid.UUID, capture: Any
) -> None:
    """Same code, same stages, same guarantees — only the content differs."""
    segments = capture()
    _, result, evidence = run_transcript(db_session, project_id, segments)
    flow = stored_flow(db_session, result)

    assert result.traceability.ok is True
    assert flow.screens, "a flow was reconstructed"
    allowed = {segment.segment_id for segment in segments}
    cited = {ref.segment_id for ref in flow.iter_source_refs()}
    assert cited <= allowed, "citations stay inside this project's segments"
    assert audit_coverage(flow, evidence, total_segments=len(segments)).ok


@pytest.mark.parametrize(
    "capture", [english_segments, hinglish_segments, tamil_segments], ids=["en", "hi-en", "ta"]
)
def test_the_original_text_is_never_rewritten(capture: Any) -> None:
    """Segments are stored as spoken; only `source_refs` travel."""
    segments = capture()

    assert all(segment.text.strip() for segment in segments)
    assert all(segment.segment_id.startswith("seg_") for segment in segments)


def test_evidence_statements_keep_the_sources_script() -> None:
    """A Tamil finding stays Tamil: nothing translates the evidence."""
    segments = tamil_segments()
    statement = segments[4].text
    batch = TranscriptEvidenceBatch.model_validate(
        {
            "evidence": [
                evidence_item(
                    "ev_0", "business_rule", "confirmed", statement, [segments[4].segment_id]
                )
            ]
        }
    )

    assert batch.evidence[0].normalized_statement == statement


# --- C. the English regression, on the requirements that went missing ------------

#: The categories the ShopSphere conversation establishes and the previous
#: single call lost. Asserted on normalised category and citation, never on the
#: model's prose.
REQUIRED_CATEGORIES = (
    EvidenceCategory.AUTHORIZATION,
    EvidenceCategory.VALIDATION,
    EvidenceCategory.API_CONTRACT,
    EvidenceCategory.PAYMENT_BEHAVIOR,
    EvidenceCategory.CONCURRENCY,
    EvidenceCategory.RECOVERY_BEHAVIOR,
    EvidenceCategory.ACCESSIBILITY,
    EvidenceCategory.BROWSER_SUPPORT,
    EvidenceCategory.SECURITY,
    EvidenceCategory.BOUNDARY,
    EvidenceCategory.STATE_TRANSITION,
    EvidenceCategory.DATA_BEHAVIOR,
    EvidenceCategory.AMBIGUITY,
    EvidenceCategory.ELEMENT,
    EvidenceCategory.USER_ACTION,
)


@pytest.mark.parametrize("category", REQUIRED_CATEGORIES, ids=lambda c: c.value)
def test_every_required_requirement_category_is_represented(
    db_session: Session, project_id: uuid.UUID, category: EvidenceCategory
) -> None:
    """Each previously-missed area reaches the flow, by category and citation."""
    segments = english_segments()
    _, result, evidence = run_transcript(db_session, project_id, segments)
    flow = stored_flow(db_session, result)
    report = audit_coverage(flow, evidence, total_segments=len(segments))

    verdicts = [v for v in report.verdicts if v.category is category]
    assert verdicts, f"the fixture establishes no {category.value} finding"
    assert all(v.state is not CoverageState.NOT_REPRESENTED for v in verdicts)
    cited = {ref.segment_id for ref in flow.iter_source_refs()}
    for verdict in verdicts:
        assert set(verdict.segment_ids) & cited, "its own segments are cited"


def test_transcript_actions_are_not_systematically_empty(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """A conversation about people using the system yields actions."""
    _, result, _ = run_transcript(db_session, project_id, english_segments())
    flow = stored_flow(db_session, result)

    assert sum(len(screen.actions) for screen in flow.screens) > 0


def test_an_unresolved_finding_is_carried_as_unresolved(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Ambiguity is preserved, not invented into a confirmed rule."""
    segments = english_segments()
    _, result, evidence = run_transcript(db_session, project_id, segments)
    flow = stored_flow(db_session, result)
    report = audit_coverage(flow, evidence, total_segments=len(segments))

    open_items = [v for v in report.verdicts if v.standing is EvidenceStanding.UNRESOLVED]
    assert open_items, "the conversation leaves something open"
    assert all(v.state is not CoverageState.NOT_REPRESENTED for v in open_items)
    assert any(v.state is CoverageState.REPRESENTED_AS_AMBIGUITY for v in open_items)


def test_a_qa_suggestion_is_not_treated_as_a_confirmed_requirement() -> None:
    """A tester's idea is recorded, and is not thereby a product rule."""
    segments = english_segments()
    evidence = merged_evidence([english_evidence_batch([s.segment_id for s in segments])])
    suggested = [e for e in evidence if e.standing is EvidenceStanding.SUGGESTED]

    assert suggested, "the fixture contains a QA suggestion"
    assert not any(item.is_requirement_bearing for item in suggested)
    report = audit_coverage(
        Flow.model_validate(
            flow_for([e for e in evidence if e.standing is not EvidenceStanding.SUGGESTED])
        ),
        evidence,
        total_segments=len(segments),
    )
    assert report.ok, "an unrepresented suggestion does not fail the run"


# --- D. evidence coverage -------------------------------------------------------


# --- D1. the second look, on the clauses the real document lost ----------------
#
# Two requirements went missing from the real English transcript: "an
# unsupported country can still be selected" and "the client receives a payment
# session identifier". Both are subordinate clauses inside dense multi-turn
# paragraphs whose *other* statements were extracted, and both were passed over
# because a neighbouring paragraph had already covered the topic. The merge
# never saw them; the loss was pure extraction recall, and nothing noticed
# because the findings that were returned cited their segments correctly.


def _faulty_first_pass(segments: list[Any], skipped: str) -> dict[str, Any]:
    """The answer that lost the clause: every segment cited but `skipped`."""
    cited = [s.segment_id for s in segments if s.segment_id != skipped]
    return batch_for(cited, ENGLISH_FINDINGS[: len(cited)])


def test_the_second_look_reads_only_what_was_passed_over() -> None:
    """Selective skipping is reported; uniform silence is not.

    The gate that keeps filler free: a chunk that returned nothing was read in
    full under these instructions and judged to carry nothing, so re-asking is
    a verbatim repeat rather than a second look.
    """
    segments = paragraph_segments(["First turn.", "Second turn.", "Third turn."])
    chunk = chunk_segments(segments)[0]
    skipped = segments[1].segment_id

    some = merge_evidence(
        [TranscriptEvidenceBatch.model_validate(_faulty_first_pass(segments, skipped))]
    )
    assert [s.segment_id for s in segments_for_second_look(chunk, some)] == [skipped]

    everything = merge_evidence(
        [
            TranscriptEvidenceBatch.model_validate(
                batch_for([s.segment_id for s in segments], ENGLISH_FINDINGS[:3])
            )
        ]
    )
    assert segments_for_second_look(chunk, everything) == (), "nothing was skipped"
    assert segments_for_second_look(chunk, []) == (), "a filler chunk is not re-asked"


def test_the_second_look_never_re_reads_another_chunks_segments() -> None:
    """Only a chunk's own segments are its responsibility, overlap excluded."""
    segments = long_transcript_segments(120)
    chunks = chunk_segments(segments)
    later = next(chunk for chunk in chunks if chunk.overlap)
    overlap = set(later.segment_ids[: later.overlap])

    passed_over = segments_for_second_look(later, [])
    assert passed_over == ()

    one = merge_evidence(
        [
            TranscriptEvidenceBatch.model_validate(
                {
                    "evidence": [
                        evidence_item(
                            "a",
                            "business_rule",
                            "confirmed",
                            "Something.",
                            [later.own_segment_ids[0]],
                        )
                    ]
                }
            )
        ]
    )
    assert {s.segment_id for s in segments_for_second_look(later, one)} & overlap == set()


@pytest.mark.parametrize(
    ("neighbour", "paragraph", "clause"),
    LOST_CLAUSES,
    ids=["unsupported-country", "payment-session-identifier"],
)
def test_a_clause_the_first_pass_passed_over_reaches_the_flow(
    db_session: Session,
    project_id: uuid.UUID,
    neighbour: str,
    paragraph: str,
    clause: str,
) -> None:
    """The two real regressions: the skipped segment is re-read and represented.

    Scripted from what actually happened — a first pass that cites the
    neighbouring paragraph and passes over the clause-bearing one — so the test
    fails if the second look stops firing or stops being merged in.
    """
    segments = paragraph_segments([neighbour, paragraph, "Ravi - QA Lead Noted."])
    seed_transcript(
        db_session,
        project_id,
        segments,
        document_id=PARAGRAPH_DOCUMENT_ID,
        source_type="pdf",
        document_metadata={"adapter": "pdf", "input_format": "transcript"},
    )
    lost = segments[1].segment_id

    first = _faulty_first_pass(segments, lost)
    recovered = {"evidence": [evidence_item("again", "business_rule", "confirmed", clause, [lost])]}
    evidence = merged_evidence([first, recovered])
    service = transcript_service(first, recovered, *synthesis_script(evidence), attempts=0)

    result = service.reconstruct(db_session, project_id=project_id)

    purposes = [call.purpose for call in calls_of(service)]
    assert purposes == [
        TRANSCRIPT_EXTRACT_PURPOSE,
        TRANSCRIPT_SECOND_LOOK_PURPOSE,
        TRANSCRIPT_FLOW_PURPOSE,
        TRANSCRIPT_NAVIGATION_PURPOSE,
    ]
    second = calls_of(service)[1]
    assert lost in second.prompt, "the skipped segment is the second look's task"
    assert neighbour not in second.prompt, (
        "and it is read in isolation - the neighbour whose topic made it look "
        "redundant is not in the prompt"
    )

    assert clause in {item.normalized_statement for item in evidence}
    flow = stored_flow(db_session, result)
    assert lost in {ref.segment_id for ref in flow.iter_source_refs()}
    assert audit_coverage(flow, evidence, total_segments=len(segments)).ok
    assert result.traceability.ok is True


@pytest.mark.parametrize("language", list(PARAGRAPH_PAIRS), ids=list(PARAGRAPH_PAIRS))
def test_the_second_look_recovers_a_clause_in_any_script(
    db_session: Session, project_id: uuid.UUID, language: str
) -> None:
    """Recovery is set arithmetic over segment IDs, so the script is irrelevant.

    The same two-paragraph shape in English, Hinglish and Tamil: the clause is
    recovered and the statement reaches the evidence in the source's own script,
    untranslated.
    """
    first_paragraph, clause_paragraph = PARAGRAPH_PAIRS[language]
    segments = paragraph_segments([first_paragraph, clause_paragraph])
    seed_transcript(
        db_session,
        project_id,
        segments,
        document_id=PARAGRAPH_DOCUMENT_ID,
        source_type="pdf",
        document_metadata={"adapter": "pdf", "input_format": "transcript"},
    )
    lost = segments[1].segment_id
    # The recovered statement is the clause-bearing paragraph's own wording, so
    # a translation anywhere in the path would fail this.
    clause = clause_paragraph

    first = _faulty_first_pass(segments, lost)
    recovered = {"evidence": [evidence_item("again", "business_rule", "confirmed", clause, [lost])]}
    evidence = merged_evidence([first, recovered])
    service = transcript_service(first, recovered, *synthesis_script(evidence), attempts=0)

    result = service.reconstruct(db_session, project_id=project_id)

    assert [call.purpose for call in calls_of(service)] == [
        TRANSCRIPT_EXTRACT_PURPOSE,
        TRANSCRIPT_SECOND_LOOK_PURPOSE,
        TRANSCRIPT_FLOW_PURPOSE,
        TRANSCRIPT_NAVIGATION_PURPOSE,
    ]
    assert clause in {item.normalized_statement for item in evidence}
    assert lost in {ref.segment_id for ref in stored_flow(db_session, result).iter_source_refs()}
    assert result.traceability.ok is True


def test_the_second_look_prompt_adds_framing_without_changing_the_request() -> None:
    """Same system prompt and schema; one added paragraph and a shorter catalogue.

    The second look must stay the same question — asking a different one would
    make its findings incomparable with the first pass's, which the merge relies
    on. It must also leave "this carries nothing" available.
    """
    segments = paragraph_segments(["First turn.", "Second turn."])
    context = FlowPromptContext(project_name="p")

    plain = build_transcript_extraction_prompt(context, segments)
    again = build_transcript_extraction_prompt(context, segments[1:], second_look=True)

    assert again.system == plain.system, "same instructions"
    assert again.user.startswith(plain.user.split("SEGMENTS")[0]), "same framing"
    assert TRANSCRIPT_SECOND_LOOK_TASK in again.user
    assert TRANSCRIPT_SECOND_LOOK_TASK not in plain.user
    assert again.segment_ids == (segments[1].segment_id,), "only the skipped segment"
    assert segments[0].segment_id not in again.user


def test_a_filler_only_chunk_is_not_re_read(db_session: Session, project_id: uuid.UUID) -> None:
    """Noise handling is untouched: nothing is re-asked and nothing is forced."""
    segments = english_segments()
    seed_transcript(db_session, project_id, segments)
    chunks = chunk_segments(segments)
    batches = [
        english_evidence_batch([s.segment_id for s in chunk.segments])
        if index == 0
        else empty_batch()
        for index, chunk in enumerate(chunks)
    ]
    evidence = merged_evidence(batches)
    service = transcript_service(*batches, *synthesis_script(evidence), attempts=0)

    service.reconstruct(db_session, project_id=project_id)

    purposes = [call.purpose for call in calls_of(service)]
    assert TRANSCRIPT_SECOND_LOOK_PURPOSE not in purposes
    assert purposes.count(TRANSCRIPT_EXTRACT_PURPOSE) == len(chunks)


@pytest.mark.parametrize(
    "capture",
    [english_segments, hinglish_segments, tamil_segments, long_transcript_segments],
    ids=["en", "hi-en", "ta", "long"],
)
def test_every_segment_is_considered_exactly_once(capture: Any) -> None:
    """Chunking is total: nothing is skipped and nothing is owned twice."""
    segments = capture()
    chunks = chunk_segments(segments)
    owned = [segment_id for chunk in chunks for segment_id in chunk.own_segment_ids]

    assert sorted(owned) == sorted(segment.segment_id for segment in segments)
    assert len(owned) == len(set(owned))


def test_chunks_stay_within_the_size_budget() -> None:
    """Bounded by characters, and never split mid-segment."""
    segments = long_transcript_segments()
    chunks = chunk_segments(segments)

    assert len(chunks) > 1, "the fixture is larger than one call should take"
    for chunk in chunks:
        own = sum(len(s.text) for s in chunk.segments[chunk.overlap :])
        assert own <= CHUNK_MAX_CHARS or len(chunk.own_segment_ids) == 1


def test_overlap_gives_a_cross_boundary_requirement_two_chances() -> None:
    """A question and its answer must not be split beyond either call's view."""
    chunks = chunk_segments(long_transcript_segments())

    assert all(chunk.overlap > 0 for chunk in chunks[1:])
    for previous, nxt in pairwise(chunks):
        assert set(nxt.segment_ids[: nxt.overlap]) <= set(previous.segment_ids)


def test_requirement_bearing_evidence_always_carries_refs() -> None:
    segments = english_segments()
    evidence = merged_evidence([english_evidence_batch([s.segment_id for s in segments])])

    assert all(item.segment_ids for item in evidence if item.is_requirement_bearing)


def test_filler_need_not_become_flow_content(db_session: Session, project_id: uuid.UUID) -> None:
    """A greeting is not a requirement, and no rule is invented for it."""
    segments = english_segments()
    _, result, evidence = run_transcript(db_session, project_id, segments)
    flow = stored_flow(db_session, result)

    cited = {ref.segment_id for ref in flow.iter_source_refs()}
    assert cited < {s.segment_id for s in segments}, "not every turn is a claim"
    assert audit_coverage(flow, evidence, total_segments=len(segments)).ok


def test_duplicate_evidence_merges_and_keeps_every_reference() -> None:
    """Overlap pays for itself: the duplicate collapses, the citations do not."""
    one = TranscriptEvidenceBatch.model_validate(
        {
            "evidence": [
                evidence_item(
                    "a", "business_rule", "confirmed", "Phone is mandatory.", ["seg_x_0001"]
                )
            ]
        }
    )
    two = TranscriptEvidenceBatch.model_validate(
        {
            "evidence": [
                evidence_item(
                    "b", "business_rule", "confirmed", "phone is mandatory", ["seg_x_0009"]
                )
            ]
        }
    )
    merged = merge_evidence([one, two])

    assert len(merged) == 1
    assert sorted(merged[0].segment_ids) == ["seg_x_0001", "seg_x_0009"]


def test_contradictory_evidence_is_preserved_rather_than_resolved() -> None:
    """Both statements survive, with their own citations and standings."""
    batch = TranscriptEvidenceBatch.model_validate(
        {
            "evidence": [
                evidence_item(
                    "a", "business_rule", "confirmed", "Returns close at delivery.", ["seg_x_0001"]
                ),
                evidence_item(
                    "b",
                    "business_rule",
                    "unresolved",
                    "Returns close at delivery.",
                    ["seg_x_0020"],
                    open_question="delivery timestamp or end of day?",
                ),
            ]
        }
    )
    merged = merge_evidence([batch])

    assert len(merged) == 2
    assert {item.standing for item in merged} == {
        EvidenceStanding.CONFIRMED,
        EvidenceStanding.UNRESOLVED,
    }
    assert {next(iter(item.segment_ids)) for item in merged} == {"seg_x_0001", "seg_x_0020"}


def test_no_evidence_is_silently_dropped_by_the_merge() -> None:
    """Every distinct finding survives, and every citation with it."""
    segments = long_transcript_segments()
    chunks = chunk_segments(segments)
    batches = [
        TranscriptEvidenceBatch.model_validate(
            batch_for([s.segment_id for s in chunk.segments], ENGLISH_FINDINGS[:4])
        )
        for chunk in chunks
    ]
    merged = merge_evidence(batches)

    incoming = {
        (item.category, item.standing, item.normalized_statement)
        for batch in batches
        for item in batch.evidence
    }
    assert len(merged) == len(incoming), "distinct findings are all kept"
    assert {ref for item in merged for ref in item.segment_ids} == {
        ref for batch in batches for item in batch.evidence for ref in item.segment_ids
    }


def test_the_extractor_may_return_nothing_for_pure_filler() -> None:
    assert merge_evidence([TranscriptEvidenceBatch.model_validate(empty_batch())]) == []


# --- E. flow completeness and the audit -----------------------------------------


def test_the_audit_rejects_a_flow_that_drops_a_requirement() -> None:
    """The question that had nowhere to be asked before."""
    segments = english_segments()
    evidence = merged_evidence([english_evidence_batch([s.segment_id for s in segments])])
    report = audit_coverage(
        Flow.model_validate(flow_missing(evidence, drop=4)), evidence, total_segments=len(segments)
    )

    assert not report.ok
    assert len(report.unrepresented) >= 1
    assert all(v.state is CoverageState.NOT_REPRESENTED for v in report.unrepresented)


def test_a_claim_of_the_wrong_shape_does_not_count_as_representation() -> None:
    """A screen citing the same turn does not represent a payment rule.

    The false "covered" the design has to avoid: citation alone is not enough,
    the claim must be of a shape that could carry the finding.
    """
    evidence = merge_evidence(
        [
            TranscriptEvidenceBatch.model_validate(
                {
                    "evidence": [
                        evidence_item(
                            "a",
                            "payment_behavior",
                            "confirmed",
                            "The verified webhook is authoritative.",
                            ["seg_x_0001"],
                        )
                    ]
                }
            )
        ]
    )
    screen_only = Flow.model_validate(
        {
            "schema_version": 1,
            "name": "f",
            "entry_screen_id": "main",
            "screens": [
                {
                    "screen_id": "main",
                    "name": "Main",
                    "source_refs": [{"segment_id": "seg_x_0001", "confidence": "explicit"}],
                }
            ],
            "rules": [],
            "source_refs": [{"segment_id": "seg_x_0001", "confidence": "explicit"}],
        }
    )
    report = audit_coverage(screen_only, evidence, total_segments=1)

    assert not report.ok, "a screen does not represent a payment rule"


def _single_finding_flow(*, rules: list[dict[str, Any]], segment_id: str = "seg_x_0001") -> Flow:
    """A flow whose only claims are flow-level rules citing `segment_id`."""
    refs = [{"segment_id": segment_id, "confidence": "explicit"}]
    return Flow.model_validate(
        {
            "schema_version": 1,
            "name": "f",
            "entry_screen_id": "main",
            "screens": [{"screen_id": "main", "name": "Main", "source_refs": refs}],
            "rules": rules,
            "source_refs": refs,
        }
    )


def _one_item_evidence(category: str, statement: str) -> list[Any]:
    return merge_evidence(
        [
            TranscriptEvidenceBatch.model_validate(
                {"evidence": [evidence_item("a", category, "confirmed", statement, ["seg_x_0001"])]}
            )
        ]
    )


@pytest.mark.parametrize(
    ("category", "statement"),
    [
        ("element", "The UI shows no countdown while the account is locked."),
        ("navigation", "Search results are paginated at twenty products per page."),
        ("user_action", "The user is asked to sign in again."),
    ],
)
def test_a_rule_represents_an_affordance_a_control_cannot_carry(
    category: str, statement: str
) -> None:
    """A negative or quantitative UI statement is honestly represented by a rule.

    The real ShopSphere run failed on exactly these two shapes. There is no
    control to declare for "no countdown is shown" and no edge to draw for a
    page size, so demanding an element or a navigation edge left only the thing
    the synthesis prompt forbids — inventing structure nobody described.
    """
    evidence = _one_item_evidence(category, statement)
    flow = _single_finding_flow(
        rules=[
            {
                "rule_id": "r1",
                "description": statement,
                "source_refs": [{"segment_id": "seg_x_0001", "confidence": "explicit"}],
            }
        ]
    )

    report = audit_coverage(flow, evidence, total_segments=1)

    assert report.ok
    assert all(v.state is CoverageState.REPRESENTED for v in report.verdicts)


@pytest.mark.parametrize(
    "category",
    [
        "payment_behavior",
        "security",
        "api_contract",
        "concurrency",
        "authorization",
        "data_behavior",
        "screen",
    ],
)
def test_the_rule_widening_is_one_way(category: str) -> None:
    """A behavioural finding is still not represented by a structural claim.

    The guard the mapping exists for, pinned against the widening: accepting a
    rule for an affordance must not make a screen or an element stand in for a
    payment, security or API behaviour — nor for a screen the flow never
    declared.
    """
    evidence = _one_item_evidence(category, "Something the conversation established.")
    refs = [{"segment_id": "seg_x_0001", "confidence": "explicit"}]
    structural_only = Flow.model_validate(
        {
            "schema_version": 1,
            "name": "f",
            "entry_screen_id": "main",
            "screens": [
                {
                    "screen_id": "main",
                    "name": "Main",
                    "elements": [
                        {
                            "element_id": "e1",
                            "label": "Something",
                            "element_type": "control",
                            "source_refs": refs,
                        }
                    ],
                    "actions": [
                        {"action_id": "a1", "description": "Does something", "source_refs": refs}
                    ],
                    "source_refs": refs,
                }
            ],
            "rules": [],
            "source_refs": refs,
        }
    )

    report = audit_coverage(structural_only, evidence, total_segments=1)

    expected_ok = category == "screen"
    assert report.ok is expected_ok, (
        "a screen finding is represented by the screen that cites it; "
        "a behavioural one needs a rule"
    )


def test_a_gap_is_closed_additively_and_the_audit_runs_again(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """The splice is additive and the audit re-runs on the spliced flow.

    The stage that does this is now `flow_transcript_represent`: synthesis
    answers for the flow's shape, and the requirements that shape did not carry
    are represented a bounded batch at a time. Coverage repair is unchanged and
    still behind it — see `test_coverage_repair_still_closes_a_gap_on_its_own`.
    """
    segments = english_segments()
    service, result, evidence = run_transcript(db_session, project_id, segments, drop=2)
    flow = stored_flow(db_session, result)

    purposes = [call.purpose for call in calls_of(service)]
    assert purposes[-1] == TRANSCRIPT_REPRESENT_PURPOSE
    assert audit_coverage(flow, evidence, total_segments=len(segments)).ok
    assert result.traceability.ok is True


def test_coverage_repair_still_closes_a_gap_on_its_own(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """The final gate's repair is untouched, and provably still reached.

    With the representation stage disabled the pipeline is exactly what it was,
    so this pins that the new stage is additive rather than a replacement.
    """
    segments = english_segments()
    seed_transcript(db_session, project_id, segments)
    script, evidence = script_for(segments, drop=2)
    service = transcript_service(*script, transcript_max_representation_batches=0)

    result = service.reconstruct(db_session, project_id=project_id)

    purposes = [call.purpose for call in calls_of(service)]
    assert purposes[-1] == TRANSCRIPT_REPAIR_PURPOSE
    assert TRANSCRIPT_REPRESENT_PURPOSE not in purposes
    flow = stored_flow(db_session, result)
    assert audit_coverage(flow, evidence, total_segments=len(segments)).ok


def test_a_run_fails_when_a_requirement_cannot_be_recovered(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """No silent success. The unrepresented findings are named in the error."""
    segments = english_segments()
    seed_transcript(db_session, project_id, segments)
    chunks = chunk_segments(segments)
    batches = [
        english_evidence_batch([s.segment_id for s in chunk.segments]) if i == 0 else empty_batch()
        for i, chunk in enumerate(chunks)
    ]
    evidence = merged_evidence(batches)
    service = transcript_service(
        *batches,
        *synthesis_script(evidence, drop=3),
        # Offered to the representation stage, which adds nothing and stops
        # rather than re-asking an identical question...
        no_additions(),
        # ...and then to coverage repair, which also cannot recover it.
        no_additions(),
        attempts=1,
    )

    with pytest.raises(CompletenessError) as exc:
        service.reconstruct(db_session, project_id=project_id)

    details = exc.value.details
    assert details["stage"] == TRANSCRIPT_REPAIR_PURPOSE
    assert details["unresolved_evidence_unit_count"] >= 1
    assert details["unrepresented_evidence"], "the gap is surfaced, not dropped"
    assert exc.value.problems, "and named for the repair prompt"
    assert db_session.query(FlowVersion).count() == 0, "nothing is persisted"


def test_the_run_records_transcript_coverage_metrics(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Optional audit metrics, alongside the unchanged traceability fields."""
    segments = english_segments()
    _, result, _ = run_transcript(db_session, project_id, segments)
    summary = db_session.get(ProcessingRun, result.processing_run_id).input_summary
    metrics = summary["transcript_coverage"]

    assert metrics["evidence_unit_count"] > 0
    assert metrics["unresolved_evidence_unit_count"] == 0
    assert metrics["requirement_bearing_segment_count"] <= len(segments)
    assert 0.0 < metrics["requirement_bearing_segment_coverage"] <= 1.0
    assert metrics["evidence_by_category"], "categories are reported"
    assert result.traceability.ok is True, "the existing contract is untouched"


def test_coverage_is_not_a_cited_over_total_ratio() -> None:
    """Completeness is about requirements; a conversation is mostly not one."""
    segments = english_segments()
    evidence = merged_evidence([english_evidence_batch([s.segment_id for s in segments])])
    report = audit_coverage(
        Flow.model_validate(flow_for(evidence)), evidence, total_segments=len(segments)
    )

    assert report.ok
    assert report.requirement_bearing_segments < {s.segment_id for s in segments}


# --- shared validation is not bypassed ------------------------------------------


def test_an_out_of_project_citation_is_still_rejected(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """The shared traceability check runs on the transcript path too."""
    segments = english_segments()
    seed_transcript(db_session, project_id, segments)
    chunks = chunk_segments(segments)
    batches = [
        english_evidence_batch([s.segment_id for s in chunk.segments]) if i == 0 else empty_batch()
        for i, chunk in enumerate(chunks)
    ]
    evidence = merged_evidence(batches)
    draft = draft_for(evidence)
    draft["rules"][0]["source_refs"] = [{"segment_id": "seg_zzzzzz_0001", "confidence": "explicit"}]
    service = transcript_service(*batches, draft, navigation_for(), attempts=0)

    with pytest.raises(TraceabilityError):
        service.reconstruct(db_session, project_id=project_id)


def test_evidence_citing_a_foreign_segment_is_repairable(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """A finding must cite its own chunk, and that is fixed where it happened."""
    segments = hinglish_segments()
    seed_transcript(db_session, project_id, segments)
    bad = {
        "evidence": [
            evidence_item("a", "business_rule", "confirmed", "Invented.", ["seg_zzzzzz_0001"])
        ]
    }
    service = transcript_service(bad, attempts=0)

    with pytest.raises(LLMError, match="did not cite its own segments") as exc:
        service.reconstruct(db_session, project_id=project_id)
    assert exc.value.details["purpose"] == TRANSCRIPT_EXTRACT_PURPOSE


def test_an_uncited_finding_is_repaired_in_place(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """A finding with no citation is re-asked for *on its own*, and spliced back."""
    segments = hinglish_segments()
    seed_transcript(db_session, project_id, segments)
    chunks = chunk_segments(segments)
    first_ids = [s.segment_id for s in chunks[0].segments]

    # One defective finding among several correct ones, which is the real shape:
    # the batch is usable apart from a few entries.
    good_items = batch_for(first_ids, ENGLISH_FINDINGS[:3])["evidence"]
    rejected = {
        "evidence": [
            *good_items,
            {
                "evidence_id": "ev_bad",
                "category": "business_rule",
                "standing": "confirmed",
                "normalized_statement": "Something.",
                "source_refs": [],
            },
        ]
    }
    # The repair returns only the defective finding, keeping its id.
    corrected = {
        "evidence": [
            evidence_item("ev_bad", "business_rule", "confirmed", "Something.", first_ids[:1])
        ]
    }
    spliced = TranscriptEvidenceBatch.model_validate(
        {"evidence": [*good_items, corrected["evidence"][0]]}
    )
    rest = [empty_batch() for _ in chunks[1:]]
    evidence = merge_evidence([spliced, *(TranscriptEvidenceBatch.model_validate(b) for b in rest)])
    service = transcript_service(
        rejected, corrected, *rest, *synthesis_script(evidence), attempts=1
    )

    service.reconstruct(db_session, project_id=project_id)

    purposes = [call.purpose for call in calls_of(service)]
    assert purposes[0] == TRANSCRIPT_EXTRACT_PURPOSE
    assert purposes[1] == TRANSCRIPT_EVIDENCE_REPAIR_PURPOSE, (
        "the citation defect is repaired in place, not by regenerating the batch"
    )


# --- Priority 8: the targeted evidence repair -----------------------------------
#
# Reproduces the real failure: one chunk's extraction returned a usable batch in
# which three findings cited a segment as inferred without an
# `inference_reason`. The whole batch was re-requested to fix three strings,
# which cost a second full-price generation and hit MAX_TOKENS.


def test_only_the_defective_findings_are_re_requested(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Three defective citations among twelve good findings, repaired in place.

    The defect is a citation pointing outside the chunk, which the schema cannot
    prevent — segment IDs are deliberately not enumerated. Unjustified inference
    used to be the fixture here and is now caught a layer earlier; see
    `tests/test_flow_transcript_inference.py`.
    """
    segments = english_segments()
    seed_transcript(db_session, project_id, segments)
    chunks = chunk_segments(segments)
    first_ids = [s.segment_id for s in chunks[0].segments]

    rejected, corrected, defective_ids, intact = foreign_citation_defect(first_ids)
    spliced = TranscriptEvidenceBatch.model_validate(
        {
            "evidence": [
                *(
                    item
                    for item in rejected["evidence"]
                    if item["evidence_id"] not in defective_ids
                ),
                *corrected["evidence"],
            ]
        }
    )
    rest = [empty_batch() for _ in chunks[1:]]
    evidence = merge_evidence([spliced, *(TranscriptEvidenceBatch.model_validate(b) for b in rest)])
    service = transcript_service(
        rejected, corrected, *rest, *synthesis_script(evidence), attempts=1
    )

    service.reconstruct(db_session, project_id=project_id)

    calls = calls_of(service)
    assert [c.purpose for c in calls[:2]] == [
        TRANSCRIPT_EXTRACT_PURPOSE,
        TRANSCRIPT_EVIDENCE_REPAIR_PURPOSE,
    ]
    repair_prompt = calls[1].prompt
    for defective in defective_ids:
        assert defective in repair_prompt, "the defective finding is named"
    for untouched in intact:
        assert untouched not in repair_prompt, (
            "a finding that was already correct is not re-requested"
        )
    assert "TranscriptEvidenceBatch" not in repair_prompt
    assert "corrected flow" not in repair_prompt, "the stage returns findings, not a flow"


def test_the_repair_carries_the_defect_and_not_the_whole_batch(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Cost control: the repair is proportional to the defect, not to the chunk.

    The old envelope embedded the entire rejected batch (`_previous_flow_json`)
    and asked for all of it back, so both halves of the call scaled with the
    chunk. The segment catalogue is still present — a citation can only be
    corrected against the IDs it must be copied from — so the prompt is not
    unconditionally smaller; what it no longer carries is the ~30 correct
    findings, and what it no longer asks for is their regeneration.
    """
    segments = english_segments()
    seed_transcript(db_session, project_id, segments)
    chunks = chunk_segments(segments)
    rejected, corrected, defective_ids, _ = foreign_citation_defect(
        [s.segment_id for s in chunks[0].segments]
    )
    spliced = TranscriptEvidenceBatch.model_validate(
        {
            "evidence": [
                *(i for i in rejected["evidence"] if i["evidence_id"] not in defective_ids),
                *corrected["evidence"],
            ]
        }
    )
    rest = [empty_batch() for _ in chunks[1:]]
    evidence = merge_evidence([spliced, *(TranscriptEvidenceBatch.model_validate(b) for b in rest)])
    service = transcript_service(
        rejected, corrected, *rest, *synthesis_script(evidence), attempts=1
    )

    service.reconstruct(db_session, project_id=project_id)

    calls = calls_of(service)
    original, repair = calls[0].prompt, calls[1].prompt

    # What the old whole-batch envelope would have sent for the same defect.
    whole_batch = build_transcript_evidence_retry_prompt(
        build_transcript_extraction_prompt(FlowPromptContext(project_name="p"), chunks[0].segments),
        problems=["EV-054: cites a segment as inferred without an `inference_reason`"],
        previous_json=json.dumps(rejected, indent=2),
    ).user

    assert len(repair) < len(whole_batch), "the rejected batch is no longer resent"
    assert len(repair) - len(original) < len(whole_batch) - len(original), (
        "and the growth over the original call is a few findings, not thirty"
    )


def test_findings_that_were_correct_survive_the_splice_unchanged() -> None:
    """Every non-defective finding is preserved exactly, citations and all."""
    ids = [f"seg_x_{index:04d}" for index in range(6)]
    rejected, corrected, defective_ids, _ = foreign_citation_defect(ids)
    accepted = TranscriptEvidenceBatch.model_validate(rejected)
    repaired = TranscriptEvidenceBatch.model_validate(corrected)

    spliced = splice_repaired_evidence(accepted, repaired, defective_ids=defective_ids)

    before = {i.evidence_id: i for i in accepted.evidence if i.evidence_id not in defective_ids}
    after = {i.evidence_id: i for i in spliced.evidence}
    assert set(after) == {i.evidence_id for i in accepted.evidence}, "nothing added or lost"
    for evidence_id, item in before.items():
        assert after[evidence_id] == item, "a correct finding is carried over untouched"
        # Equality, not identity. `ContractModel` sets
        # `revalidate_instances="always"` — which is what stops an instance
        # mutated by `model_copy` from entering a contract unchecked — and a
        # consequence is that a container revalidates and so *copies* the nested
        # models it is given. The property this line protects is that the splice
        # alters nothing about a correct finding, and whole-model equality over
        # every field says that; object identity would only have said that the
        # container happened to alias the caller's object, which is now never
        # true and was never the point.
        assert after[evidence_id].model_dump() == item.model_dump(), (
            "field for field, so nothing was dropped or coerced in the splice"
        )
    for evidence_id in defective_ids:
        # The defect is fixed: the citation now names a segment of this chunk.
        assert after[evidence_id].source_refs == next(
            i.source_refs for i in repaired.evidence if i.evidence_id == evidence_id
        )
        assert FOREIGN_SEGMENT_ID not in after[evidence_id].segment_ids


def test_the_splice_refuses_findings_that_were_not_defective() -> None:
    """A repair cannot smuggle in extra findings or rewrite a correct one."""
    ids = ["seg_x_0001", "seg_x_0002"]
    accepted = TranscriptEvidenceBatch.model_validate(
        {
            "evidence": [
                evidence_item("ev_keep", "business_rule", "confirmed", "Kept.", ids[:1]),
                evidence_item("ev_bad", "business_rule", "confirmed", "Broken.", ids[1:]),
            ]
        }
    )
    overreaching = TranscriptEvidenceBatch.model_validate(
        {
            "evidence": [
                evidence_item("ev_bad", "business_rule", "confirmed", "Fixed.", ids[1:]),
                evidence_item("ev_keep", "business_rule", "confirmed", "REWRITTEN.", ids[:1]),
                evidence_item("ev_new", "business_rule", "confirmed", "Invented.", ids[:1]),
            ]
        }
    )

    spliced = splice_repaired_evidence(accepted, overreaching, defective_ids=["ev_bad"])

    statements = {i.evidence_id: i.normalized_statement for i in spliced.evidence}
    assert statements == {"ev_keep": "Kept.", "ev_bad": "Fixed."}


def test_an_unfixed_finding_still_fails_rather_than_disappearing(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """A repair that returns nothing useful must not be mistaken for success."""
    segments = english_segments()
    seed_transcript(db_session, project_id, segments)
    chunks = chunk_segments(segments)
    rejected, _, _, _ = foreign_citation_defect([s.segment_id for s in chunks[0].segments])
    service = transcript_service(rejected, empty_batch(), attempts=1)

    with pytest.raises(LLMError, match="did not cite its own segments"):
        service.reconstruct(db_session, project_id=project_id)


def test_a_transcript_that_establishes_nothing_fails_loudly(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """No evidence means no flow; inventing one is the opposite of the point."""
    segments = hinglish_segments()
    seed_transcript(db_session, project_id, segments)
    chunks = chunk_segments(segments)
    service = transcript_service(*[empty_batch() for _ in chunks], attempts=0)

    with pytest.raises(CompletenessError, match="established no requirement-bearing"):
        service.reconstruct(db_session, project_id=project_id)


# --- F. large transcripts -------------------------------------------------------


def test_a_large_transcript_is_processed_in_bounded_calls(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """900 turns, one extraction call per chunk, every segment seen.

    `max_segments` is raised for this one case: 900 segments is over the
    configured cap, which is the point of
    `test_a_transcript_over_the_segment_cap_fails_before_any_call`. Here the cap
    is lifted deliberately so the chunking property is still exercised at scale.
    """
    segments = long_transcript_segments()
    seed_transcript(db_session, project_id, segments)
    chunks = chunk_segments(segments)
    batches = [
        batch_for([s.segment_id for s in chunk.segments], ENGLISH_FINDINGS[:3]) for chunk in chunks
    ]
    evidence = merged_evidence(batches)
    service = transcript_service(
        *batches,
        *synthesis_script(evidence),
        attempts=0,
        max_segments=len(segments) + 1,
        flow_max_provider_calls_per_run=len(chunks) + 4,
        flow_max_output_tokens_per_run=10_000_000,
    )
    result = service.reconstruct(db_session, project_id=project_id)

    extraction = [c for c in calls_of(service) if c.purpose == TRANSCRIPT_EXTRACT_PURPOSE]
    assert len(extraction) == len(chunks) > 1
    seen = {sid for chunk in chunks for sid in chunk.segment_ids}
    assert seen == {s.segment_id for s in segments}
    assert result.traceability.ok is True


def test_source_refs_survive_chunking_overlap_and_merge() -> None:
    """A citation still names an original segment after the whole pipeline."""
    segments = long_transcript_segments()
    allowed = {segment.segment_id for segment in segments}
    chunks = chunk_segments(segments)
    batches = [
        TranscriptEvidenceBatch.model_validate(
            batch_for([s.segment_id for s in chunk.segments], ENGLISH_FINDINGS[:3])
        )
        for chunk in chunks
    ]
    merged = merge_evidence(batches)

    cited = {ref for item in merged for ref in item.segment_ids}
    assert cited <= allowed
    assert all(ref.startswith("seg_") for ref in cited)


def test_overlap_does_not_explode_the_evidence_set() -> None:
    """Duplicates from overlap collapse rather than multiplying."""
    chunks = chunk_segments(long_transcript_segments())
    batches = [
        TranscriptEvidenceBatch.model_validate(
            batch_for([s.segment_id for s in chunk.segments], ENGLISH_FINDINGS[:2])
        )
        for chunk in chunks
    ]
    merged = merge_evidence(batches)
    raw = sum(len(batch.evidence) for batch in batches)

    assert len(merged) < raw, "duplicates merged"
    assert len(merged) <= 2 * len(chunks)


# --- the additive splice --------------------------------------------------------


def test_merge_additions_is_additive_and_deterministic() -> None:
    """Repair can only add: nothing is reordered, replaced or removed."""
    segments = english_segments()
    evidence = merged_evidence([english_evidence_batch([s.segment_id for s in segments])])
    flow = Flow.model_validate(flow_missing(evidence, drop=2))
    additions = TranscriptAdditions.model_validate(additions_for(evidence[-2:]))

    once = merge_additions(flow, additions)
    twice = merge_additions(flow, additions)

    assert once.model_dump(mode="json") == twice.model_dump(mode="json")
    assert [s.screen_id for s in once.screens][: len(flow.screens)] == [
        s.screen_id for s in flow.screens
    ]
    assert len(once.rules) > len(flow.rules)
    assert merge_additions(once, additions).model_dump(mode="json") == once.model_dump(
        mode="json"
    ), "re-applying adds nothing"


def test_the_audit_log_names_the_transcript_stages(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """`llm_calls.purpose` separates extraction from synthesis and repair."""
    segments = english_segments()
    service, result, _ = run_transcript(db_session, project_id, segments, drop=1)
    rows = [
        row.purpose
        for row in db_session.query(LLMCall)
        .filter(LLMCall.processing_run_id == result.processing_run_id)
        .order_by(LLMCall.created_at)
    ]

    assert rows[0] == TRANSCRIPT_EXTRACT_PURPOSE
    assert TRANSCRIPT_FLOW_PURPOSE in rows
    assert TRANSCRIPT_NAVIGATION_PURPOSE in rows
    # Every stage is separately attributable, which is what makes a run's cost
    # readable: the representation batches are not folded into synthesis.
    assert rows[-1] == TRANSCRIPT_REPRESENT_PURPOSE
    assert len(calls_of(service)) == len(rows)


def test_the_stored_artifact_is_exactly_a_flow(db_session: Session, project_id: uuid.UUID) -> None:
    """No schema extension: downstream consumers see an unchanged `Flow`."""
    _, result, _ = run_transcript(db_session, project_id, english_segments())
    artifact = db_session.get(FlowVersion, result.flow_version.id).artifact

    assert set(artifact) == set(Flow.model_fields)
    assert Flow.model_validate(artifact) is not None
    assert json.dumps(artifact), "serializable for the API response"
