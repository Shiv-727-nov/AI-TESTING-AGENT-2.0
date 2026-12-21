"""Mixed-input reconstruction: a conversation beside a specification or capture.

A project holding only a transcript gets evidence extraction; one holding only
a specification or a capture gets the shared reconstruction. A project holding
*both* used to get the shared reconstruction for everything, so its
conversation never reached extraction and its requirements were condensed by
the single-pass prompt the transcript path exists to replace.

`FlowReconstructionService._generate_mixed_flow` composes the two existing
pipelines instead of adding a third::

    all segments    -> existing shared reconstruction       -> Flow
    transcript only -> existing extraction (+ second look)  -> evidence
    Flow + evidence -> existing representation stage         -> Flow'
    Flow'           -> existing audit, traceability, gates

Opt-in: `flow_mixed_transcript_enabled` is off by default, because the path
adds provider calls to a run that makes one today.

Every test here is offline. `FakeProvider` is scripted per stage, no key is
read and no network call is made.
"""

import contextlib
import uuid
from typing import Any

import pytest
from sqlalchemy.orm import Session

from app.config import Settings
from app.core.errors import BudgetExceededError, CompletenessError, TraceabilityError
from app.flow.service import (
    PURPOSE,
    TRANSCRIPT_EXTRACT_PURPOSE,
    TRANSCRIPT_NAVIGATION_PURPOSE,
    TRANSCRIPT_REPRESENT_PURPOSE,
    FlowReconstructionService,
    _is_transcript_document,
)
from app.models import Document, FlowVersion, SourceSegment
from app.schemas.flow import Flow
from tests.fakes import FakeProvider
from tests.flow_fixtures import DOC_A, canonical_flow_data, ingested_segments
from tests.transcript_flow_fixtures import (
    ENGLISH_DOCUMENT_ID,
    additions_for,
    empty_batch,
    english_evidence_batch,
    english_segments,
    merged_evidence,
    navigation_for,
    transcript_navigation,
)

STATIC_DOCUMENT_ID = uuid.UUID("d0c5ba51-0000-4000-8000-00000000c0de")
WALKTHROUGH_DOCUMENT_ID = uuid.UUID("d0c5ba51-0000-4000-8000-00000000ca7e")


# --- seeding ---------------------------------------------------------------------


def _add_segments(
    session: Session, document_id: uuid.UUID, segments: list[Any], **extra: Any
) -> None:
    for index, segment in enumerate(segments, start=1):
        session.add(
            SourceSegment(
                document_id=document_id,
                segment_id=segment.segment_id,
                text=segment.text,
                source_type=segment.source_type.value,
                ordinal=index,
                page=segment.page,
                start_time=segment.start_time,
                end_time=segment.end_time,
                metadata_={**(segment.metadata or {}), **extra},
            )
        )
    session.flush()


def seed_static(session: Session, project_id: uuid.UUID) -> list[Any]:
    """An ordinary requirements PDF: the half the shared reconstruction reads."""
    session.add(
        Document(
            id=STATIC_DOCUMENT_ID,
            project_id=project_id,
            filename="requirements.pdf",
            source_type="pdf",
            storage_path="inline://test/requirements.pdf",
            metadata_={"adapter": "pdf"},
        )
    )
    session.flush()
    segments = ingested_segments(DOC_A)
    _add_segments(session, STATIC_DOCUMENT_ID, segments)
    return segments


def seed_conversation(session: Session, project_id: uuid.UUID) -> list[Any]:
    """A marked transcript: the half extraction must read, and only this half."""
    session.add(
        Document(
            id=ENGLISH_DOCUMENT_ID,
            project_id=project_id,
            filename="meeting.transcript",
            source_type="transcript",
            storage_path="inline://test/meeting.transcript",
            metadata_={"adapter": "transcript", "input_format": "transcript"},
        )
    )
    session.flush()
    segments = english_segments()
    _add_segments(session, ENGLISH_DOCUMENT_ID, segments)
    return segments


def seed_capture(session: Session, project_id: uuid.UUID) -> list[Any]:
    """A walkthrough capture, with the observation metadata the adapter writes.

    Deliberately also *marked* as a transcript at the document level, which is
    the adversarial shape: adapters merge `raw.metadata` last, so a caller can
    forge `input_format`. The per-segment observation metadata cannot be forged
    that way, and is what must settle it.
    """
    session.add(
        Document(
            id=WALKTHROUGH_DOCUMENT_ID,
            project_id=project_id,
            filename="session.walkthrough.json",
            source_type="html",
            storage_path="inline://test/session.walkthrough.json",
            metadata_={"adapter": "walkthrough", "input_format": "transcript"},
        )
    )
    session.flush()
    # Its own canonical IDs: a segment ID is unique project-wide, and reusing
    # the conversation's would make the fixture, not the code, decide the test.
    from app.core.ids import make_segment_id

    segments = [
        segment.model_copy(update={"segment_id": make_segment_id(WALKTHROUGH_DOCUMENT_ID, index)})
        for index, segment in enumerate(english_segments()[:3], start=1)
    ]
    _add_segments(
        session,
        WALKTHROUGH_DOCUMENT_ID,
        segments,
        observation_kind="screen",
        observation_index=0,
        input_format="walkthrough",
    )
    return segments


def service_for(*responses: Any, **overrides: Any) -> FlowReconstructionService:
    """A mixed-path service: the flag on unless a test says otherwise."""
    settings = {
        "flow_mixed_transcript_enabled": True,
        "flow_repair_attempts": 0,
        # The base reconstruction stays single-call here: this module is about
        # what the *mixed* path adds on top of it, and its scripts carry one
        # whole `Flow` for that call. The staged default has its own suite.
        "flow_staged_generation": False,
        **overrides,
    }
    return FlowReconstructionService(
        provider=FakeProvider(*responses), settings=Settings(_env_file=None, **settings)
    )


def scope_of(session: Session, project_id: uuid.UUID, **overrides: Any) -> Any:
    service = FlowReconstructionService(settings=Settings(_env_file=None, **overrides))
    return service._load_scope(session, project_id=project_id, document_ids=None)


def mixed_script(
    transcript_segments: list[Any], *, navigation: list[dict[str, Any]] | None = None
) -> tuple[list[Any], list[Any]]:
    """Every response one mixed run consumes, in the order it consumes them.

    Base flow, one evidence batch per chunk, one additions call, then the
    navigation plan. `navigation` defaults to one edge the canonical flow does
    not have — `dashboard` has no actions, so the narrowed schema would permit
    only a null `action_id` there, which is what the default uses.
    """
    from app.flow.transcript import chunk_segments

    chunks = chunk_segments(transcript_segments)
    batches = [
        english_evidence_batch([s.segment_id for s in chunk.segments])
        if index == 0
        else empty_batch()
        for index, chunk in enumerate(chunks)
    ]
    evidence = merged_evidence(batches)
    edges = (
        navigation
        if navigation is not None
        else [transcript_navigation("dashboard", "login", transcript_segments[0].segment_id)]
    )
    script = [
        canonical_flow_data(),
        *batches,
        additions_for(evidence),
        navigation_for(edges),
    ]
    return script, evidence


def purposes(service: FlowReconstructionService) -> list[str]:
    return [call.purpose for call in service.provider.calls]  # type: ignore[attr-defined]


def stored_flow(session: Session, result: Any) -> Flow:
    return Flow.model_validate(session.get(FlowVersion, result.flow_version.id).artifact)


# --- 7. the flag ------------------------------------------------------------------


def test_the_flag_is_off_by_default() -> None:
    """No existing project starts spending extraction calls on a release."""
    assert Settings(_env_file=None).flow_mixed_transcript_enabled is False


def test_with_the_flag_off_a_mixed_project_keeps_the_single_pass_path(
    db_session: Session, project_id: uuid.UUID
) -> None:
    seed_static(db_session, project_id)
    seed_conversation(db_session, project_id)
    service = service_for(canonical_flow_data(), flow_mixed_transcript_enabled=False)

    service.reconstruct(db_session, project_id=project_id)

    assert purposes(service) == [PURPOSE], "one call, the shared reconstruction"
    assert TRANSCRIPT_EXTRACT_PURPOSE not in purposes(service)


def test_with_the_flag_on_the_mixed_branch_runs(db_session: Session, project_id: uuid.UUID) -> None:
    seed_static(db_session, project_id)
    transcript = seed_conversation(db_session, project_id)
    script, _ = mixed_script(transcript)
    service = service_for(*script)

    service.reconstruct(db_session, project_id=project_id)

    ran = purposes(service)
    assert ran[0] == PURPOSE, "the shared reconstruction goes first"
    assert TRANSCRIPT_EXTRACT_PURPOSE in ran
    assert TRANSCRIPT_REPRESENT_PURPOSE in ran


# --- 6. the three existing routes are untouched -----------------------------------


def test_an_all_transcript_project_is_not_mixed(db_session: Session, project_id: uuid.UUID) -> None:
    seed_conversation(db_session, project_id)

    scope = scope_of(db_session, project_id, flow_mixed_transcript_enabled=True)

    assert scope.is_transcript is True
    assert scope.is_mixed_transcript is False, "the transcript route still owns it"


def test_a_static_only_project_is_not_mixed(db_session: Session, project_id: uuid.UUID) -> None:
    seed_static(db_session, project_id)

    scope = scope_of(db_session, project_id, flow_mixed_transcript_enabled=True)

    assert scope.is_transcript is False
    assert scope.has_transcript_portion is False
    assert scope.is_mixed_transcript is False


def test_a_capture_only_project_is_not_mixed(db_session: Session, project_id: uuid.UUID) -> None:
    """Even when its document is forged as a transcript.

    The guard is the per-segment `observation_kind` the walkthrough adapter
    writes, which a caller cannot overwrite through `raw.metadata` — so it is
    what the assertion reads, rather than the richer `SourceEvidence` a full
    capture would also produce.
    """
    seed_capture(db_session, project_id)

    scope = scope_of(db_session, project_id, flow_mixed_transcript_enabled=True)

    assert all(segment.metadata_.get("observation_kind") for segment in scope.segments), (
        "the fixture really is observed material"
    )
    assert _is_transcript_document(scope.documents[0]), "and really is forged"
    assert scope.has_transcript_portion is False, "observed material is not dialogue"
    assert scope.is_mixed_transcript is False


# --- 3. extraction sees the conversation and nothing else -------------------------


def test_extraction_is_offered_only_transcript_origin_segments(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """The attribution guarantee, asserted on what actually reached the prompt.

    A finding cannot cite a specification segment because the extraction
    prompt is never shown one and its allow-list never contains one.
    """
    static = seed_static(db_session, project_id)
    transcript = seed_conversation(db_session, project_id)
    script, _ = mixed_script(transcript)
    service = service_for(*script)

    service.reconstruct(db_session, project_id=project_id)

    static_ids = {segment.segment_id for segment in static}
    transcript_ids = {segment.segment_id for segment in transcript}
    extraction_prompts = [
        call.prompt
        for call in service.provider.calls  # type: ignore[attr-defined]
        if call.purpose == TRANSCRIPT_EXTRACT_PURPOSE
    ]
    assert extraction_prompts
    for body in extraction_prompts:
        assert not [sid for sid in static_ids if sid in body], "no spec segment offered"
        assert [sid for sid in transcript_ids if sid in body], "the conversation is"


def test_a_capture_beside_a_conversation_never_reaches_extraction(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Requirement: observed content is never treated as transcript dialogue."""
    seed_static(db_session, project_id)
    transcript = seed_conversation(db_session, project_id)
    capture = seed_capture(db_session, project_id)

    scope = scope_of(db_session, project_id, flow_mixed_transcript_enabled=True)

    extracted = {segment.segment_id for segment in scope.transcript_origin_segments}
    assert extracted == {segment.segment_id for segment in transcript}
    assert not (extracted & {segment.segment_id for segment in capture})
    assert scope.is_mixed_transcript is True


def test_the_transcript_portion_is_chosen_by_document_not_by_segment_type(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """A conversation circulated as a PDF has `pdf` segments.

    That is the real ShopSphere shape, and filtering on segment `source_type`
    would extract nothing from it.
    """
    seed_static(db_session, project_id)
    db_session.add(
        Document(
            id=uuid.UUID("d0c5ba51-0000-4000-8000-00000000beef"),
            project_id=project_id,
            filename="shopsphere.pdf",
            source_type="pdf",
            storage_path="inline://test/shopsphere.pdf",
            metadata_={"adapter": "pdf", "input_format": "transcript"},
        )
    )
    db_session.flush()
    conversation = english_segments()
    _add_segments(db_session, uuid.UUID("d0c5ba51-0000-4000-8000-00000000beef"), conversation)

    scope = scope_of(db_session, project_id, flow_mixed_transcript_enabled=True)

    assert {s.segment_id for s in scope.transcript_origin_segments} == {
        s.segment_id for s in conversation
    }


# --- 1, 4, 5. both halves survive, additively, validated project-wide -------------


def test_both_source_types_keep_their_citations(db_session: Session, project_id: uuid.UUID) -> None:
    """Requirement 1: the merged flow cites the specification *and* the conversation."""
    static = seed_static(db_session, project_id)
    transcript = seed_conversation(db_session, project_id)
    script, _ = mixed_script(transcript)
    service = service_for(*script)

    result = service.reconstruct(db_session, project_id=project_id)
    flow = stored_flow(db_session, result)

    cited = flow.referenced_segment_ids()
    assert cited & {segment.segment_id for segment in static}, "specification cited"
    assert cited & {segment.segment_id for segment in transcript}, "conversation cited"
    assert result.traceability.ok


def test_the_base_reconstruction_survives_the_merge(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Requirement 4: additions add; they never overwrite what was reconstructed."""
    seed_static(db_session, project_id)
    transcript = seed_conversation(db_session, project_id)
    script, _ = mixed_script(transcript)
    service = service_for(*script)

    result = service.reconstruct(db_session, project_id=project_id)
    flow = stored_flow(db_session, result)

    base = Flow.model_validate(canonical_flow_data())
    merged_screens = {screen.screen_id for screen in flow.screens}
    assert {screen.screen_id for screen in base.screens} <= merged_screens
    # Every base rule is still present, by id and by description.
    merged_rules = {rule.rule_id: rule.description for rule in flow.rules}
    for rule in base.rules:
        assert merged_rules.get(rule.rule_id) == rule.description, rule.rule_id
    # And the entry screen was not rewritten by a later stage.
    assert flow.entry_screen_id == base.entry_screen_id


def test_traceability_is_validated_against_the_whole_project_scope(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Requirement 5: one scope, both halves, no per-stage allow-list leaking out.

    A citation outside the project is rejected wherever it came from, so the
    merged artifact is held to the same contract a single-pass flow is.
    """
    seed_static(db_session, project_id)
    transcript = seed_conversation(db_session, project_id)
    script, evidence = mixed_script(transcript)
    # The additions response — now second-to-last, since navigation follows
    # it — cites a segment the project does not own.
    script[-2] = {
        "rules": [
            {
                "rule_id": "rule-foreign",
                "description": "A rule resting on a segment from nowhere.",
                "source_refs": [{"segment_id": "seg_zzzzzz_0009", "confidence": "explicit"}],
            }
        ],
        "screen_patches": [],
        "new_screens": [],
    }
    service = service_for(*script)

    with pytest.raises(TraceabilityError) as caught:
        service.reconstruct(db_session, project_id=project_id)

    reported = str(caught.value.details)
    assert "seg_zzzzzz_0009" in reported or "unknown_segment" in reported, reported
    assert db_session.query(FlowVersion).count() == 0, "nothing persisted"
    assert evidence, "the run really had evidence to represent"


def test_unrepresented_evidence_fails_the_run(db_session: Session, project_id: uuid.UUID) -> None:
    """Requirement 9: no apparently-complete flow when evidence is left over.

    The additions response represents nothing, so the audit still reports the
    findings unrepresented once the repair bound is spent, and the run fails
    rather than persisting a flow that looks finished.
    """
    seed_static(db_session, project_id)
    transcript = seed_conversation(db_session, project_id)
    script, _ = mixed_script(transcript)
    script[-2] = {"rules": [], "screen_patches": [], "new_screens": []}
    service = service_for(*script, transcript_max_representation_batches=1)

    with pytest.raises(CompletenessError) as caught:
        service.reconstruct(db_session, project_id=project_id)

    assert caught.value.details["stage"]
    assert db_session.query(FlowVersion).count() == 0


# --- 8. one budget, every stage, the transcript ceiling ---------------------------


def test_a_mixed_run_takes_the_transcript_ceilings_not_the_walkthrough_ones(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """A capture alongside must not buy the looser walkthrough runaway stop."""
    seed_static(db_session, project_id)
    transcript = seed_conversation(db_session, project_id)
    seed_capture(db_session, project_id)
    script, _ = mixed_script(transcript)
    service = service_for(*script)

    # Whether this particular script runs to completion is beside the point:
    # the budget is sized in `reconstruct` before any stage runs, and that
    # sizing is what this test reads.
    with contextlib.suppress(Exception):
        service.reconstruct(db_session, project_id=project_id)

    settings = Settings(_env_file=None)
    budget = service._budget
    assert budget.max_calls == settings.flow_max_provider_calls_per_run == 96
    assert budget.max_output_tokens == settings.flow_max_output_tokens_per_run == 120_000
    assert budget.max_calls != settings.flow_max_walkthrough_provider_calls_per_run


def test_every_stage_draws_on_one_shared_allowance(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Requirement 8, restated after the ceiling stopped refusing planned work.

    It used to lower the ceiling to two calls and assert the run stopped
    there. That is the behaviour this change removes: base reconstruction,
    extraction and additions are a *plan*, and a plan the run declared before
    its first call is not refused - the mixed path declares it exactly as the
    transcript-only path does. See `RunBudget.admit_plan`.

    What the requirement actually says is still pinned here, and is the part
    that never depended on refusing: one allowance, one count, every stage
    inside it. With the ceiling set to two and enforcement *on*, the run
    completes and its count covers all three stages.
    """
    seed_static(db_session, project_id)
    transcript = seed_conversation(db_session, project_id)
    script, _ = mixed_script(transcript)
    service = service_for(*script, flow_max_provider_calls_per_run=2, llm_budget_enforced=True)

    service.reconstruct(db_session, project_id=project_id)

    made = service._budget.calls_made
    assert made == len(purposes(service)) > 2, "one count across every stage"
    assert db_session.query(FlowVersion).count() == 1
    reported = service._budget.to_metrics()
    assert reported["calls_configured"] == 2
    assert reported["calls_allowed"] == 2 + reported["calls_planned"]


def test_the_output_token_ceiling_binds_across_every_stage_combined(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """The second half of the same guard, on the other axis."""
    seed_static(db_session, project_id)
    transcript = seed_conversation(db_session, project_id)
    script, _ = mixed_script(transcript)
    service = service_for(
        *script,
        flow_max_output_tokens_per_run=1000,
        # A usage ceiling refuses only where ceilings may refuse.
        llm_budget_enforced=True,
    )

    with pytest.raises(BudgetExceededError):
        service.reconstruct(db_session, project_id=project_id)

    assert db_session.query(FlowVersion).count() == 0


def test_the_mixed_path_adds_no_repair_loop(db_session: Session, project_id: uuid.UUID) -> None:
    """Bounded by the same settings as every other path, with repairs at 0.

    The call count is the base reconstruction plus one per chunk plus the
    representation batches — nothing re-asks on its own.
    """
    seed_static(db_session, project_id)
    transcript = seed_conversation(db_session, project_id)
    script, _ = mixed_script(transcript)
    service = service_for(*script)

    service.reconstruct(db_session, project_id=project_id)

    from app.flow.transcript import chunk_segments

    chunks = len(chunk_segments(transcript))
    ran = purposes(service)
    assert ran.count(PURPOSE) == 1, "one shared reconstruction, never retried"
    assert ran.count(TRANSCRIPT_EXTRACT_PURPOSE) <= 2 * chunks, "first pass + second look"
    assert len(ran) <= 30, "inside the transcript call ceiling"


def test_the_run_records_what_the_mixed_path_did(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Readable afterwards: which half was extracted, and what it cost."""
    static = seed_static(db_session, project_id)
    transcript = seed_conversation(db_session, project_id)
    script, _ = mixed_script(transcript)
    service = service_for(*script)

    result = service.reconstruct(db_session, project_id=project_id)

    from app.models.processing import ProcessingRun

    run = db_session.get(ProcessingRun, result.processing_run_id)
    summary = run.input_summary["mixed_transcript"]
    assert summary["transcript_segments"] == len(transcript)
    assert summary["total_segments"] == len(transcript) + len(static)
    assert summary["evidence_items"] > 0
    assert "run_budget" in run.input_summary


# --- A+. transcript-stated navigation, added to the reconstructed flow ----------
#
# `TranscriptAdditions` carries rules, screen patches and new screens and no
# edges, so representation alone leaves a mixed flow's navigation graph thinner
# than an all-transcript run's. `_add_transcript_navigation` closes that by
# reusing the existing navigation stage: the merged flow is projected onto
# `FlowDraft` (which is `Flow` minus `navigation`, field for field), the stage
# runs unchanged, and its edges are spliced back in additively.


def edge_tuples(flow: Flow) -> set[tuple[str, str, str | None]]:
    return {(edge.from_screen_id, edge.to_screen_id, edge.action_id) for edge in flow.navigation}


def test_a_transcript_stated_edge_reaches_the_final_flow(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """The gap, closed: an edge the conversation states is in the artifact."""
    seed_static(db_session, project_id)
    transcript = seed_conversation(db_session, project_id)
    script, _ = mixed_script(transcript)
    service = service_for(*script)

    result = service.reconstruct(db_session, project_id=project_id)
    flow = stored_flow(db_session, result)

    assert ("dashboard", "login", None) in edge_tuples(flow), "the new edge"
    assert TRANSCRIPT_NAVIGATION_PURPOSE in purposes(service)


def test_the_navigation_stage_is_skipped_when_no_evidence_describes_a_transition(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """No call, no cost. Nothing to represent is not a failure.

    `empty_batch()` for every chunk means the run has no evidence at all, so
    neither representation nor navigation is asked for.
    """
    from app.flow.transcript import chunk_segments

    seed_static(db_session, project_id)
    transcript = seed_conversation(db_session, project_id)
    batches = [empty_batch() for _ in chunk_segments(transcript)]
    service = service_for(canonical_flow_data(), *batches)

    service.reconstruct(db_session, project_id=project_id)

    assert TRANSCRIPT_NAVIGATION_PURPOSE not in purposes(service)
    assert TRANSCRIPT_REPRESENT_PURPOSE not in purposes(service)


def test_the_existing_edges_survive_the_navigation_merge(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Requirement 4: additive. The reconstruction's own edge is still there."""
    seed_static(db_session, project_id)
    transcript = seed_conversation(db_session, project_id)
    script, _ = mixed_script(transcript)
    service = service_for(*script)

    result = service.reconstruct(db_session, project_id=project_id)
    flow = stored_flow(db_session, result)

    base = Flow.model_validate(canonical_flow_data())
    assert edge_tuples(base) <= edge_tuples(flow), "nothing was replaced"
    # And the base edge kept its condition rather than being rewritten.
    original = next(edge for edge in flow.navigation if edge.action_id == "submit-login")
    assert original.condition == "Credentials are valid"
    # Screens and rules are untouched by the navigation splice too.
    assert {s.screen_id for s in base.screens} <= {s.screen_id for s in flow.screens}
    assert {r.rule_id for r in base.rules} <= {r.rule_id for r in flow.rules}


def test_restating_an_edge_the_flow_already_has_changes_nothing(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Identity is behavioural, so a duplicate is skipped rather than appended."""
    seed_static(db_session, project_id)
    transcript = seed_conversation(db_session, project_id)
    duplicate = {
        "from_screen_id": "login",
        "to_screen_id": "dashboard",
        "action_id": "submit-login",
        "condition": "Credentials are valid",
        "source_refs": [{"segment_id": transcript[0].segment_id, "confidence": "explicit"}],
    }
    script, _ = mixed_script(transcript, navigation=[duplicate])
    service = service_for(*script)

    result = service.reconstruct(db_session, project_id=project_id)
    flow = stored_flow(db_session, result)

    assert len(flow.navigation) == 1, "no second copy of the same transition"


def test_navigation_citations_must_be_transcript_origin(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Requirement 3: an edge from transcript evidence rests on transcript evidence.

    The shared `finalize_navigation` validates against the whole project
    scope, which is right for the artifact but not strict enough here — a PDF
    segment is in scope and would pass. So the stricter check runs after, and
    the all-transcript path keeps the validation it has.
    """
    static = seed_static(db_session, project_id)
    transcript = seed_conversation(db_session, project_id)
    foreign = {
        "from_screen_id": "dashboard",
        "to_screen_id": "login",
        "action_id": None,
        "source_refs": [{"segment_id": static[0].segment_id, "confidence": "explicit"}],
    }
    script, _ = mixed_script(transcript, navigation=[foreign])
    service = service_for(*script)

    with pytest.raises(TraceabilityError) as caught:
        service.reconstruct(db_session, project_id=project_id)

    assert caught.value.details["foreign_segment_ids"] == [static[0].segment_id]
    assert db_session.query(FlowVersion).count() == 0, "nothing persisted"


def test_a_contradicted_edge_fails_rather_than_picking_a_side(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Requirement 6: one trigger cannot carry two different conditions.

    The reconstruction says `login -> dashboard` on `submit-login` happens when
    credentials are valid; the transcript says it happens on a different guard.
    Nothing in the artifact can decide, so the run fails with both sides named.
    """
    seed_static(db_session, project_id)
    transcript = seed_conversation(db_session, project_id)
    contradiction = {
        "from_screen_id": "login",
        "to_screen_id": "dashboard",
        "action_id": "submit-login",
        "condition": "Two-factor authentication is disabled",
        "source_refs": [{"segment_id": transcript[0].segment_id, "confidence": "explicit"}],
    }
    script, _ = mixed_script(transcript, navigation=[contradiction])
    service = service_for(*script)

    with pytest.raises(CompletenessError) as caught:
        service.reconstruct(db_session, project_id=project_id)

    assert caught.value.details["conflict_count"] == 1
    problem = caught.value.problems[0]
    assert "Credentials are valid" in problem, problem
    assert "Two-factor authentication is disabled" in problem, problem
    assert db_session.query(FlowVersion).count() == 0


def test_two_triggers_between_one_pair_are_both_kept(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """The false-positive guard that decides how far the conflict rule reaches.

    "Save" and "Cancel" can legitimately both lead to the same screen. A rule
    that called a second trigger a conflict would fail correct work, so a
    different `action_id` is an addition, not a contradiction.
    """
    seed_static(db_session, project_id)
    transcript = seed_conversation(db_session, project_id)
    # A second edge between the same pair, triggered by nothing rather than by
    # `submit-login`, so it is a different trigger.
    second = {
        "from_screen_id": "login",
        "to_screen_id": "dashboard",
        "action_id": None,
        "condition": "A valid session cookie is already present",
        "source_refs": [{"segment_id": transcript[0].segment_id, "confidence": "explicit"}],
    }
    script, _ = mixed_script(transcript, navigation=[second])
    service = service_for(*script)

    result = service.reconstruct(db_session, project_id=project_id)
    flow = stored_flow(db_session, result)

    assert ("login", "dashboard", "submit-login") in edge_tuples(flow)
    assert ("login", "dashboard", None) in edge_tuples(flow)


def test_an_edge_to_a_screen_that_does_not_exist_fails_safely(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Requirement 5: endpoints are validated.

    The narrowed schema makes this unrepresentable for a real provider, and
    `assemble_flow` plus `Flow`'s own cross-reference rules are the second line
    of defence a fake can still reach.
    """
    seed_static(db_session, project_id)
    transcript = seed_conversation(db_session, project_id)
    nowhere = {
        "from_screen_id": "dashboard",
        "to_screen_id": "screen-that-does-not-exist",
        "action_id": None,
        "source_refs": [{"segment_id": transcript[0].segment_id, "confidence": "explicit"}],
    }
    script, _ = mixed_script(transcript, navigation=[nowhere])
    service = service_for(*script)

    with pytest.raises(Exception):  # noqa: B017 - the contract chooses the type
        service.reconstruct(db_session, project_id=project_id)

    assert db_session.query(FlowVersion).count() == 0


def test_the_walkthrough_half_is_untouched_by_the_navigation_splice(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Observed content keeps its segments and stays citable after the merge."""
    seed_static(db_session, project_id)
    transcript = seed_conversation(db_session, project_id)
    capture = seed_capture(db_session, project_id)
    script, _ = mixed_script(transcript)
    service = service_for(*script)

    service.reconstruct(db_session, project_id=project_id)

    scope = scope_of(db_session, project_id, flow_mixed_transcript_enabled=True)
    allowed = scope.allowed_segment_ids
    assert {segment.segment_id for segment in capture} <= allowed
    # And none of the capture's segments were offered to extraction.
    extracted = {segment.segment_id for segment in scope.transcript_origin_segments}
    assert not (extracted & {segment.segment_id for segment in capture})


# --- the navigation call draws on the same aggregate budget ----------------------


def test_the_navigation_call_is_counted_and_planned_for(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Requirement 7: one allowance across every stage, navigation included.

    It used to set the ceiling to the exact number of calls needed *before*
    navigation and assert navigation was refused. Navigation is the last stage
    of the plan, so refusing it is the precise failure this change removes -
    a run that has paid for every extraction and then cannot finish. The
    projection the run declares (`_project_transcript_calls`) counts it.

    The requirement itself - navigation draws on the same allowance as every
    other stage rather than having one of its own - is pinned on the count,
    which is where it was always observable.
    """
    from app.flow.transcript import chunk_segments

    seed_static(db_session, project_id)
    transcript = seed_conversation(db_session, project_id)
    script, _ = mixed_script(transcript)
    before_navigation = 1 + len(chunk_segments(transcript)) + 1
    service = service_for(
        *script,
        flow_max_provider_calls_per_run=before_navigation,
        llm_budget_enforced=True,
    )

    service.reconstruct(db_session, project_id=project_id)

    assert TRANSCRIPT_NAVIGATION_PURPOSE in purposes(service)
    assert service._budget.calls_made == len(purposes(service))
    assert service._budget.calls_made > before_navigation, (
        "navigation was reached past a ceiling that used to refuse it"
    )
    assert db_session.query(FlowVersion).count() == 1, "the whole plan ran"


def test_the_navigation_call_shares_the_run_output_token_ceiling(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """The same guard on the other axis.

    Every stage reserves its own `max_output_tokens` against the one run
    ceiling, so a mixed run is bounded on tokens as well as on calls. The
    ceiling here is below what the run needs in total, and the run fails with
    nothing persisted. Which stage is refused is pinned on the call axis
    instead — see the test above — because that is where the per-stage
    arithmetic is stable rather than dependent on which chunks trigger a
    second look.
    """
    seed_static(db_session, project_id)
    transcript = seed_conversation(db_session, project_id)
    script, _ = mixed_script(transcript)
    # The **run** ceiling stays at the mandated 120,000. What is raised is the
    # navigation stage's own per-call reservation, so that reservation no
    # longer fits in what the earlier stages left — which is exactly the
    # aggregation being asserted. Lowering the run ceiling instead would bind
    # at the base call, whose own reservation is larger than anything later.
    service = service_for(
        *script,
        transcript_navigation_max_output_tokens=115_000,
        # A usage ceiling refuses only where ceilings may refuse.
        llm_budget_enforced=True,
    )

    with pytest.raises(BudgetExceededError) as caught:
        service.reconstruct(db_session, project_id=project_id)

    assert service._budget.max_output_tokens == 120_000, "the run ceiling is unchanged"
    assert caught.value.details["limit"] == "output_tokens"
    assert caught.value.details["refused_purpose"] == TRANSCRIPT_NAVIGATION_PURPOSE
    assert service._budget.output_tokens_remaining < 120_000, "earlier stages had spent"
    assert db_session.query(FlowVersion).count() == 0


def test_the_whole_mixed_run_stays_inside_the_transcript_ceilings(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """The ceilings are unchanged by A+: still 30 calls and 120,000 tokens."""
    seed_static(db_session, project_id)
    transcript = seed_conversation(db_session, project_id)
    script, _ = mixed_script(transcript)
    service = service_for(*script)

    service.reconstruct(db_session, project_id=project_id)

    settings = Settings(_env_file=None)
    assert service._budget.max_calls == 96 == settings.flow_max_provider_calls_per_run
    assert service._budget.max_output_tokens == 120_000
    assert service._budget.calls_made <= 30
    assert len(purposes(service)) == service._budget.calls_made


def test_navigation_adds_exactly_one_call_and_no_repair_loop(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Bounded: one navigation call, never re-asked on its own."""
    seed_static(db_session, project_id)
    transcript = seed_conversation(db_session, project_id)
    script, _ = mixed_script(transcript)
    service = service_for(*script)

    service.reconstruct(db_session, project_id=project_id)

    assert purposes(service).count(TRANSCRIPT_NAVIGATION_PURPOSE) == 1


# --- the merge and conflict rules, as pure functions ----------------------------


def edge(
    from_screen: str,
    to_screen: str,
    action_id: str | None = None,
    condition: str | None = None,
) -> Any:
    from app.schemas.flow import NavigationEdge

    return NavigationEdge.model_validate(
        {
            "from_screen_id": from_screen,
            "to_screen_id": to_screen,
            "action_id": action_id,
            "condition": condition,
            "source_refs": [{"segment_id": "seg_abc123_0001", "confidence": "explicit"}],
        }
    )


def test_navigation_conflicts_fires_only_on_a_contradicted_trigger() -> None:
    from app.flow.transcript import navigation_conflicts

    existing = [edge("a", "b", "go", "x is true")]

    assert navigation_conflicts(existing, [edge("a", "b", "go", "x is true")]) == []
    assert navigation_conflicts(existing, [edge("a", "b", "other", "y is true")]) == []
    assert navigation_conflicts(existing, [edge("b", "a", "go", "y is true")]) == []
    assert navigation_conflicts(existing, [edge("a", "c", "go", "y is true")]) == []
    assert len(navigation_conflicts(existing, [edge("a", "b", "go", "y is true")])) == 1


def test_merge_navigation_is_additive_and_order_preserving() -> None:
    from app.flow.transcript import merge_navigation

    base = Flow.model_validate(canonical_flow_data())
    before = list(base.navigation)
    merged = merge_navigation(
        base,
        [
            edge("dashboard", "login"),
            # A duplicate of the base edge, which must be skipped.
            edge("login", "dashboard", "submit-login", "Credentials are valid"),
        ],
    )

    assert [e.action_id for e in merged.navigation[: len(before)]] == [
        e.action_id for e in before
    ], "existing edges keep their place"
    assert len(merged.navigation) == len(before) + 1, "one added, one skipped"


def test_merge_navigation_returns_the_flow_unchanged_when_nothing_is_new() -> None:
    from app.flow.transcript import merge_navigation

    base = Flow.model_validate(canonical_flow_data())

    assert merge_navigation(base, []) is base
    assert (
        merge_navigation(
            base, [edge("login", "dashboard", "submit-login", "Credentials are valid")]
        )
        is base
    )


def test_the_navigation_diagnostic_reaches_the_run_summary(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """The output location: `input_summary["transcript_coverage"]`.

    `CoverageReport.to_metrics()` already lands there for both paths that audit
    coverage, so the diagnostic needed no new reporting surface — which is why
    neither the service nor any schema changed to carry it.
    """
    from app.models.processing import ProcessingRun

    seed_static(db_session, project_id)
    transcript = seed_conversation(db_session, project_id)
    script, _ = mixed_script(transcript)
    service = service_for(*script)

    result = service.reconstruct(db_session, project_id=project_id)

    run = db_session.get(ProcessingRun, result.processing_run_id)
    coverage = run.input_summary["transcript_coverage"]
    key = "navigation_represented_structurally_not_by_edge"
    assert f"{key}_count" in coverage, "the count is reported"
    assert key in coverage, "and the itemised list beside it"
    assert isinstance(coverage[f"{key}_count"], int)
    # Advisory: the run succeeded and persisted a flow regardless.
    assert result.flow_version.id is not None
    assert coverage["unresolved_evidence_unit_count"] == 0
