"""A walkthrough too long for one call, reconstructed end to end (F2).

`build_flow_prompt` refuses a catalogue above `flow_max_segments`, and stage 1
and stage 2 each sent the whole catalogue — so a capture of more than four
hundred segments failed outright, before any provider call. These tests drive
the batched path that replaces that refusal.

**The cap is not raised and nothing is trimmed.** Each call's catalogue sits
inside the same 400 it always did; what changed is that the work is divided into
units that fit. A capture at or under the cap still takes the single-call path,
byte for byte, which is what the 219-segment fixtures in `test_flow_staged.py`
continue to pin.

Every capture here is synthetic and generic — screens, roles, verbs and counts.
Nothing keys on a real application, a URL shape or a workflow.

No provider and no browser: `FakeProvider` answers each scripted call and raises
on an unscripted one, so "exactly these calls happen" is enforced rather than
assumed.
"""

import uuid
from typing import Any

import pytest
from sqlalchemy.orm import Session

from app.config import Settings
from app.core.errors import AppError, CompletenessError
from app.flow.batching import plan_screen_batches
from app.flow.checkpoints import fingerprint_inputs
from app.flow.completeness import SourceEvidence, primary_host_of
from app.flow.service import (
    STAGE1_PURPOSE,
    STAGE2_PURPOSE,
    FlowReconstructionService,
)
from app.flow.staged import FlowDraft
from tests.completeness_fixtures import (
    merged_actions_draft_data,
    merged_actions_navigation_data,
    screen_action_responses,
)
from tests.fakes import FakeProvider
from tests.test_flow_evidence_aggregation import Walk
from tests.test_flow_staged import calls_of, seed_capture

#: Deliberately above `flow_max_segments` (400) so the single-call path is not
#: an option at all. 26 screens x 3 controls x 5 repeats + navigations.
LONG_SCREENS = 26


def long_walk(screens: int = LONG_SCREENS, controls: int = 3, repeats: int = 5) -> Walk:
    """A generic capture larger than one call can carry."""
    walk = Walk()
    roles = ["button", "textbox", "link"]
    for index in range(screens):
        path = f"/s{index}"
        walk.screen(path, [(roles[j % 3], f"c{j}") for j in range(controls)])
        for j in range(controls):
            role = roles[j % 3]
            verb = "fill" if role == "textbox" else "click"
            walk.act(path, verb, role, f"c{j}", times=repeats)
        if index:
            walk.nav(f"/s{index - 1}", path, None)
    return walk


def settings_for(**overrides: Any) -> Settings:
    return Settings(_env_file=None, flow_staged_generation=True, **overrides)


def scripted(segments: list[Any], *, movement_batch: int = 10_000) -> list[dict[str, Any]]:
    """Every response a batched run over `segments` will ask for, in order.

    Derived from the batch plan rather than hand-counted, so a changed bound or
    a changed capture is tracked instead of pinning a stale call sequence. The
    order is the service's: stage 1 once per screen batch, stage 1b once per
    screen with recorded interactions, then stage 2 once per movement batch.
    """
    by_id = {s.segment_id: s for s in segments}
    host = primary_host_of(segments)
    evidence = SourceEvidence.from_segments(segments, primary_host=host)
    batches = plan_screen_batches(
        evidence,
        segments,
        max_segments=Settings(_env_file=None).flow_batch_max_segments,
        max_chars=Settings(_env_file=None).flow_batch_max_chars,
        max_elements=Settings(_env_file=None).flow_batch_max_elements,
    )

    responses: list[dict[str, Any]] = []
    screens: list[dict[str, Any]] = []
    for batch in batches:
        own = [by_id[i] for i in batch.segment_ids if i in by_id]
        # Each batch answers for the screens the plan gave it and no others, the
        # same contract `SourceEvidence.owned_screens` states on the production
        # side. A batch that merely navigates to another batch's screen must not
        # declare it, or the combined draft carries duplicate `screen_id`s.
        draft = merged_actions_draft_data(own, batch.screen_keys, evidence.screens)
        responses.append(draft)
        screens.extend(draft["screens"])

    combined = {"screens": screens}
    responses.extend(screen_action_responses(combined, segments))

    # Stage 2: the edges of each movement batch, in movement order.
    navigation = merged_actions_navigation_data(segments)["navigation"]
    size = max(movement_batch, 1)
    for start in range(0, max(len(navigation), 1), size):
        responses.append({"navigation": navigation[start : start + size]})
    return responses


def service_for(segments: list[Any], *, movement_batch: int = 10_000, **overrides: Any):
    return FlowReconstructionService(
        provider=FakeProvider(*scripted(segments, movement_batch=movement_batch)),
        settings=settings_for(flow_movement_batch_max_items=movement_batch, **overrides),
    )


def purge_project(factory: Any, project_id: Any) -> None:
    """Remove a committed project and everything that references it.

    In dependency order, because the schema does not cascade all the way:
    `llm_calls` blocks deleting a `processing_run`, and
    `processing_run_documents` blocks deleting a `document`. These tests commit
    on purpose — durability is what they are testing — so they are also
    responsible for leaving the shared test database as they found it.
    """
    import sqlalchemy as sa

    from app.models import Project, Website
    from app.models.approval import ApprovalRecord
    from app.models.artifact import FlowVersion, TestCaseVersion
    from app.models.document import Document, SourceSegment
    from app.models.llm_call import LLMCall
    from app.models.processing import ProcessingRun, processing_run_documents

    with factory() as session:
        runs = [
            row
            for row in session.execute(
                sa.select(ProcessingRun.id).where(ProcessingRun.project_id == project_id)
            ).scalars()
        ]
        documents = [
            row
            for row in session.execute(
                sa.select(Document.id).where(Document.project_id == project_id)
            ).scalars()
        ]
        if runs:
            session.execute(sa.delete(LLMCall).where(LLMCall.processing_run_id.in_(runs)))
            session.execute(
                processing_run_documents.delete().where(
                    processing_run_documents.c.processing_run_id.in_(runs)
                )
            )
            session.execute(sa.delete(ProcessingRun).where(ProcessingRun.id.in_(runs)))
        if documents:
            session.execute(
                sa.delete(SourceSegment).where(SourceSegment.document_id.in_(documents))
            )
            session.execute(sa.delete(Document).where(Document.id.in_(documents)))
        # Artifacts a successful run produced. `parent_version_id` is a
        # self-reference, so it is cleared before the rows go, and approvals
        # point at versions so they go first.
        session.execute(sa.delete(ApprovalRecord).where(ApprovalRecord.project_id == project_id))
        # Version rows are immutable by database trigger — only `is_current`
        # may change — so `parent_version_id` cannot be cleared first. They are
        # deleted newest first instead, which removes each child before the
        # parent it points at.
        for model in (FlowVersion, TestCaseVersion):
            for identifier in session.execute(
                sa.select(model.id)
                .where(model.project_id == project_id)
                .order_by(model.version_no.desc())
            ).scalars():
                session.execute(sa.delete(model).where(model.id == identifier))
        website = session.execute(
            sa.select(Project.website_id).where(Project.id == project_id)
        ).scalar()
        session.execute(sa.delete(Project).where(Project.id == project_id))
        if website is not None:
            session.execute(sa.delete(Website).where(Website.id == website))
        session.commit()


# --- above the cap, end to end -------------------------------------------------


def test_a_capture_above_the_segment_cap_reconstructs(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """The headline: what used to fail before any call now completes."""
    walk = long_walk()
    segments = walk.segments()
    assert len(segments) > Settings(_env_file=None).flow_max_segments, "over the cap"

    seed_capture(db_session, project_id, segments)
    service = service_for(segments)
    response = service.reconstruct(db_session, project_id=project_id)

    assert response.flow_version is not None
    assert response.traceability.ok is True


def test_the_single_call_path_would_have_refused_it(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """The same capture, with batching unavailable, fails exactly as before.

    Batching is made unavailable the way an operator would: a batch bound above
    the cap, which means no batch could sit inside it. That is the configuration
    the old refusal is correct for, and it still produces it.
    """
    walk = long_walk()
    segments = walk.segments()
    seed_capture(db_session, project_id, segments)
    service = FlowReconstructionService(
        provider=FakeProvider(),
        settings=settings_for(flow_batch_max_segments=100_000),
    )

    with pytest.raises(AppError, match="too many source segments"):
        service.reconstruct(db_session, project_id=project_id)
    assert calls_of(service) == [], "refused before any provider call"


def test_every_segment_is_covered_by_exactly_one_batch(
    db_session: Session, project_id: uuid.UUID
) -> None:
    walk = long_walk()
    segments = walk.segments()
    evidence = SourceEvidence.from_segments(segments, primary_host=primary_host_of(segments))
    batches = plan_screen_batches(
        evidence,
        segments,
        max_segments=Settings(_env_file=None).flow_batch_max_segments,
        max_chars=Settings(_env_file=None).flow_batch_max_chars,
    )

    placed = [s for batch in batches for s in batch.segment_ids]
    assert len(batches) > 1, "this capture genuinely needs batching"
    assert set(placed) == set(evidence.observed)
    assert len(placed) == len(set(placed))


def test_no_call_carries_more_than_the_batch_bound(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """The point of bounding: no individual prompt grows with the capture."""
    walk = long_walk()
    segments = walk.segments()
    seed_capture(db_session, project_id, segments)
    service = service_for(segments)
    service.reconstruct(db_session, project_id=project_id)

    bound = Settings(_env_file=None).flow_max_segments
    for call in calls_of(service):
        count = getattr(call, "segment_count", None)
        if isinstance(count, int):
            assert count <= bound, call


def test_the_run_records_the_batching_it_did(db_session: Session, project_id: uuid.UUID) -> None:
    from app.models.processing import ProcessingRun

    walk = long_walk()
    segments = walk.segments()
    seed_capture(db_session, project_id, segments)
    service_for(segments).reconstruct(db_session, project_id=project_id)

    run = db_session.query(ProcessingRun).order_by(ProcessingRun.created_at.desc()).first()
    assert run is not None
    batching = (run.input_summary or {}).get("batching")
    assert batching is not None
    assert batching["batch_count"] > 1
    assert batching["segments_planned"] == len(
        SourceEvidence.from_segments(segments, primary_host=primary_host_of(segments)).observed
    )
    assert batching["max_batch_segments"] <= Settings(_env_file=None).flow_max_segments


# --- strict validation survives batching ---------------------------------------


def test_dropping_one_citation_still_fails(db_session: Session, project_id: uuid.UUID) -> None:
    """The guard is the citations, batched or not."""
    walk = long_walk()
    segments = walk.segments()
    seed_capture(db_session, project_id, segments)

    responses = scripted(segments)
    # Remove one interaction citation from the first stage-1b answer.
    for response in responses:
        actions = response.get("actions")
        if actions and actions[0].get("source_refs"):
            actions[0]["source_refs"].pop()
            break
    service = FlowReconstructionService(provider=FakeProvider(*responses), settings=settings_for())

    with pytest.raises(CompletenessError):
        service.reconstruct(db_session, project_id=project_id)


def test_a_batch_that_omits_a_screen_is_refused(db_session: Session, project_id: uuid.UUID) -> None:
    """A short answer from one batch cannot pass by the others being complete."""
    walk = long_walk()
    segments = walk.segments()
    seed_capture(db_session, project_id, segments)

    responses = scripted(segments)
    responses[0] = {"screens": responses[0]["screens"][:-1]}
    service = FlowReconstructionService(provider=FakeProvider(*responses), settings=settings_for())

    with pytest.raises((CompletenessError, AppError)):
        service.reconstruct(db_session, project_id=project_id)


def test_malformed_output_from_one_batch_fails_the_run(
    db_session: Session, project_id: uuid.UUID
) -> None:
    walk = long_walk()
    segments = walk.segments()
    seed_capture(db_session, project_id, segments)

    responses = scripted(segments)
    responses[0] = {"screens": "not a list"}
    service = FlowReconstructionService(provider=FakeProvider(*responses), settings=settings_for())

    with pytest.raises(AppError):
        service.reconstruct(db_session, project_id=project_id)


# --- movement batching ---------------------------------------------------------


def test_navigation_is_asked_for_in_bounded_movement_batches(
    db_session: Session, project_id: uuid.UUID
) -> None:
    walk = long_walk()
    segments = walk.segments()
    seed_capture(db_session, project_id, segments)

    service = service_for(segments, movement_batch=6)
    response = service.reconstruct(db_session, project_id=project_id)

    assert response.flow_version is not None
    stage2 = [c for c in calls_of(service) if getattr(c, "purpose", "") == STAGE2_PURPOSE]
    assert len(stage2) > 1, "the movements were divided"


def test_cross_batch_transitions_survive(db_session: Session, project_id: uuid.UUID) -> None:
    """A transition between screens described by different batches is kept.

    The walk is a chain, so most movements cross a batch boundary somewhere; the
    assertion is that the assembled flow still carries one edge per recorded
    movement, which `check_navigation_coverage` would otherwise refuse.
    """
    walk = long_walk()
    segments = walk.segments()
    evidence = SourceEvidence.from_segments(segments, primary_host=primary_host_of(segments))
    seed_capture(db_session, project_id, segments)

    service = service_for(segments, movement_batch=6)
    service.reconstruct(db_session, project_id=project_id)

    from app.models.artifact import FlowVersion

    version = db_session.query(FlowVersion).order_by(FlowVersion.created_at.desc()).first()
    assert version is not None
    edges = version.artifact["navigation"]
    assert len(edges) == len(evidence.navigations), "one edge per recorded movement"


# --- the call ceiling ----------------------------------------------------------


#: What `FakeProvider` reports it used on every call. Read from the double
#: rather than repeated, so the arithmetic in `stops_after` tracks it.
FAKE_OUTPUT_TOKENS = FakeProvider().usage.output_tokens


def stops_after(calls: int, *, reserving: int) -> dict[str, Any]:
    """Settings whose run budget refuses the call after `calls` of them.

    **Why not the call ceiling any more.** It no longer refuses work a run
    declared before making it (see `RunBudget.admit_plan`), which is the whole
    point of that change: a capture that plans twenty batches is not a
    runaway. The tests below are not about *which* ceiling stopped the run -
    they are about what survives when one does: durable checkpoints, an honest
    resume point, and a second attempt that reuses them and so gets further.
    They therefore drive the stop on the output-token axis, which a deployment
    with enforcement on still applies call by call.

    `reserving` is the per-call ceiling the stage in question reserves at -
    `flow_stage1_max_output_tokens` for stage 1, the global fallback for stage
    1b. A reservation is released and replaced by real usage when the call
    returns, so the committed total before call *n+1* is
    `n * FAKE_OUTPUT_TOKENS`, and admitting it needs `reserving` on top. Any
    ceiling strictly between the two admits exactly `calls` of them; the
    midpoint is taken so neither bound is sat on.
    """
    return {
        "flow_max_walkthrough_output_tokens_per_run": (
            (calls - 1) * FAKE_OUTPUT_TOKENS + reserving + FAKE_OUTPUT_TOKENS // 2
        ),
        "llm_budget_enforced": True,
    }


def stage1_reservation() -> int:
    return Settings(_env_file=None).flow_stage1_max_output_tokens


def stage1b_reservation() -> int:
    return Settings(_env_file=None).llm_max_output_tokens


def test_the_call_ceiling_does_not_refuse_the_planned_batches(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """**Replaces a test that asserted the opposite**, deliberately.

    It set the walkthrough ceiling to three and asserted the fourth call was
    refused. A bounded capture plans one stage-1 call per batch and one
    stage-1b call per screen before it asks anything, and refusing the fourth
    of those is refusing the plan - the same failure that stopped a
    fifteen-chunk transcript at its synthesis.

    The batched path declares that plan (`RunBudget.admit_plan`), so the
    ceiling no longer binds it, here with enforcement *on*. The evidence is
    still never trimmed to fit, which was the other half of the original
    claim and is asserted below. The ceiling's remaining job - bounding what
    a run did *not* plan - is pinned in `tests/test_flow_budget.py`.
    """
    walk = long_walk()
    segments = walk.segments()
    seed_capture(db_session, project_id, segments)

    service = FlowReconstructionService(
        provider=FakeProvider(*scripted(segments)),
        settings=settings_for(
            flow_max_walkthrough_provider_calls_per_run=3,
            llm_budget_enforced=True,
        ),
    )
    service.reconstruct(db_session, project_id=project_id)

    budget = service._budget
    assert budget.calls_made > 3, "the plan outran the configured allowance"
    reported = budget.to_metrics()
    assert reported["calls_configured"] == 3
    assert reported["calls_allowed"] == 3 + reported["calls_planned"]

    # Nothing was trimmed to fit: every recorded screen is in the flow.
    from app.models.artifact import FlowVersion

    version = db_session.query(FlowVersion).one()
    evidence = SourceEvidence.from_segments(segments, primary_host=primary_host_of(segments))
    assert len(version.artifact["screens"]) == len(evidence.screens)


def test_the_default_ceiling_admits_the_planned_range() -> None:
    """500, chosen against the projected worst case rather than a guess."""
    assert Settings(_env_file=None).flow_max_walkthrough_provider_calls_per_run == 500


# --- backward compatibility ----------------------------------------------------


def test_a_capture_inside_the_cap_takes_the_single_call_path(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """The existing behaviour, asserted by call count rather than by inspection."""
    walk = long_walk(screens=4, controls=2, repeats=2)
    segments = walk.segments()
    assert len(segments) <= Settings(_env_file=None).flow_max_segments

    seed_capture(db_session, project_id, segments)
    draft = merged_actions_draft_data(segments)
    responses = [
        draft,
        *screen_action_responses(draft, segments),
        merged_actions_navigation_data(segments),
    ]
    service = FlowReconstructionService(provider=FakeProvider(*responses), settings=settings_for())
    response = service.reconstruct(db_session, project_id=project_id)

    assert response.flow_version is not None
    stage1 = [c for c in calls_of(service) if getattr(c, "purpose", "") == STAGE1_PURPOSE]
    assert len(stage1) == 1, "one stage-1 call, exactly as before batching existed"


def test_a_small_capture_records_no_batching(db_session: Session, project_id: uuid.UUID) -> None:
    from app.models.processing import ProcessingRun

    walk = long_walk(screens=4, controls=2, repeats=2)
    segments = walk.segments()
    seed_capture(db_session, project_id, segments)
    draft = merged_actions_draft_data(segments)
    FlowReconstructionService(
        provider=FakeProvider(
            draft,
            *screen_action_responses(draft, segments),
            merged_actions_navigation_data(segments),
        ),
        settings=settings_for(),
    ).reconstruct(db_session, project_id=project_id)

    run = db_session.query(ProcessingRun).order_by(ProcessingRun.created_at.desc()).first()
    assert run is not None
    assert "batching" not in (run.input_summary or {})


def test_the_draft_contract_is_unchanged_by_batching(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """A batch's answer is validated through the same `FlowDraft`."""
    walk = long_walk()
    segments = walk.segments()
    first = merged_actions_draft_data([s for s in segments if s.metadata.get("screen_key") == "s0"])
    assert FlowDraft.model_validate(first).screens, "the per-batch shape is a FlowDraft"


# --- resumption, against committed rows ----------------------------------------
#
# These use their own committed project and run, because durability is the
# property under test: the `db_session` fixture deliberately holds an open
# transaction, so a store on another session cannot see anything it wrote. That
# is also why a batched run under that fixture proceeds without checkpointing —
# correct, simply not resumable — which the tests above exercise.


def test_a_resumed_run_reuses_completed_batches_and_reprocesses_the_rest(
    db_engine: Any,
) -> None:
    """Half the batches already done: only the remainder is asked for again."""
    from sqlalchemy.orm import sessionmaker

    from app.flow.checkpoints import CheckpointStore

    factory = sessionmaker(bind=db_engine, expire_on_commit=False)
    store = CheckpointStore(factory)

    walk = long_walk()
    segments = walk.segments()
    evidence = SourceEvidence.from_segments(segments, primary_host=primary_host_of(segments))
    batches = plan_screen_batches(
        evidence,
        segments,
        max_segments=Settings(_env_file=None).flow_batch_max_segments,
        max_chars=Settings(_env_file=None).flow_batch_max_chars,
    )
    by_id = {s.segment_id: s for s in segments}

    from app.models import Project, Website
    from app.models.processing import ProcessingRun

    with factory() as session:
        website = Website(name=f"resume {uuid.uuid4().hex[:8]}", base_url="https://e.test")
        project = Project(website=website, name="resume test")
        session.add(project)
        session.flush()
        run = ProcessingRun(project_id=project.id, status="running")
        session.add(run)
        session.commit()
        run_id, project_id = run.id, project.id

    try:
        # Batch 0 completed in an earlier run.
        first = [by_id[i] for i in batches[0].segment_ids if i in by_id]
        store.record_completed(
            run_id,
            purpose=STAGE1_PURPOSE,
            chunk_index=0,
            segment_ids=batches[0].segment_ids,
            output=merged_actions_draft_data(first),
        )

        reusable = store.reusable(run_id, purpose=STAGE1_PURPOSE)
        assert set(reusable) == {0}
        assert reusable[0].reusable_for(segment_ids=batches[0].segment_ids)
        # And the batches that did not complete are not reusable, so a resumed
        # run reprocesses exactly those.
        for batch in batches[1:]:
            assert batch.index not in reusable
    finally:
        purge_project(factory, project_id)


def test_a_checkpoint_is_invalidated_when_the_capture_changes(
    db_engine: Any,
) -> None:
    """Re-ingestion mints new segment IDs, so old output is not an answer."""
    from sqlalchemy.orm import sessionmaker

    from app.flow.checkpoints import CheckpointStore

    factory = sessionmaker(bind=db_engine, expire_on_commit=False)
    store = CheckpointStore(factory)

    from app.models import Project, Website
    from app.models.processing import ProcessingRun

    with factory() as session:
        website = Website(name=f"invalid {uuid.uuid4().hex[:8]}", base_url="https://e.test")
        project = Project(website=website, name="invalidation test")
        session.add(project)
        session.flush()
        run = ProcessingRun(project_id=project.id, status="running")
        session.add(run)
        session.commit()
        run_id, project_id = run.id, project.id

    try:
        original = long_walk(screens=3)
        store.record_completed(
            run_id,
            purpose=STAGE1_PURPOSE,
            chunk_index=0,
            segment_ids=[s.segment_id for s in original.segments()],
            output=merged_actions_draft_data(original.segments()),
        )
        reingested = long_walk(screens=3)  # a fresh document id, so fresh IDs

        checkpoint = store.reusable(run_id, purpose=STAGE1_PURPOSE)[0]
        assert not checkpoint.reusable_for(
            segment_ids=[s.segment_id for s in reingested.segments()]
        ), "different evidence, so the old output is refused"
    finally:
        purge_project(factory, project_id)


# --- an oversized screen -------------------------------------------------------
#
# One screen can be larger than one call. Before F2 the stage-1b request for
# such a screen was bounded by nothing: 600 interactions on one screen built a
# ~16,000-token prompt with no cap and no error, because treating a screen as
# atomic is exactly what makes a unit unbounded. Its groups are divided instead,
# and never split.


def oversized_walk(repeats: int = 220) -> Walk:
    """One screen used far more than one call can be asked about."""
    walk = Walk().screen("/one", [("button", "A"), ("button", "B"), ("textbox", "C")])
    walk.act("/one", "click", "button", "A", times=repeats)
    walk.act("/one", "click", "button", "B", times=repeats)
    walk.act("/one", "fill", "textbox", "C", times=repeats)
    return walk


def test_one_oversized_screen_is_asked_for_in_several_bounded_calls(
    db_session: Session, project_id: uuid.UUID
) -> None:
    from app.flow.batching import plan_group_batches
    from app.flow.service import STAGE1B_PURPOSE

    walk = oversized_walk()
    segments = walk.segments()
    evidence = SourceEvidence.from_segments(segments, primary_host=primary_host_of(segments))
    settings = Settings(_env_file=None)

    sub = plan_group_batches(
        "one",
        evidence.interaction_groups,
        {s.segment_id: len(s.text) for s in segments},
        max_segments=settings.flow_group_batch_max_segments,
        max_chars=settings.flow_group_batch_max_chars,
    )
    assert len(sub) > 1, "this screen genuinely needs more than one call"

    seed_capture(db_session, project_id, segments)
    draft = merged_actions_draft_data(segments)
    # One stage-1b response per sub-batch, each citing that sub-batch's segments.
    responses: list[Any] = [draft]
    for batch in sub:
        responses.append(
            {
                "actions": [
                    {
                        "action_id": f"act-{batch.index}",
                        "description": "the user works through this screen",
                        "source_refs": [
                            {"segment_id": s, "confidence": "explicit"} for s in batch.segment_ids
                        ],
                    }
                ]
            }
        )
    responses.append(merged_actions_navigation_data(segments))

    service = FlowReconstructionService(provider=FakeProvider(*responses), settings=settings_for())
    response = service.reconstruct(db_session, project_id=project_id)

    assert response.flow_version is not None
    stage1b = [c for c in calls_of(service) if getattr(c, "purpose", "") == STAGE1B_PURPOSE]
    assert len(stage1b) == len(sub), "one call per sub-batch, not one per screen"


def test_no_group_is_split_across_an_oversized_screens_calls() -> None:
    """A group answered from part of its evidence could not satisfy coverage."""
    from app.flow.batching import plan_group_batches

    walk = oversized_walk()
    segments = walk.segments()
    evidence = SourceEvidence.from_segments(segments, primary_host=primary_host_of(segments))
    settings = Settings(_env_file=None)

    sub = plan_group_batches(
        "one",
        evidence.interaction_groups,
        {s.segment_id: len(s.text) for s in segments},
        max_segments=settings.flow_group_batch_max_segments,
        max_chars=settings.flow_group_batch_max_chars,
    )
    for batch in sub:
        for group in batch.groups:
            assert set(group.segment_ids) <= set(batch.segment_ids), group.target_name

    placed = [s for b in sub for s in b.segment_ids]
    assert len(placed) == len(set(placed))
    assert set(placed) == set(evidence.interactions), "and nothing is lost"


def test_the_stage1b_prompt_of_an_oversized_screen_is_bounded() -> None:
    """The defect itself: the request must not grow with the screen."""
    from app.flow.batching import plan_group_batches
    from app.flow.prompt import FlowPromptContext, build_screen_actions_prompt

    walk = oversized_walk(repeats=400)
    segments = walk.segments()
    evidence = SourceEvidence.from_segments(segments, primary_host=primary_host_of(segments))
    settings = Settings(_env_file=None)
    by_id = {s.segment_id: s for s in segments}

    unbounded = build_screen_actions_prompt(
        FlowPromptContext(project_name="P"),
        screen_id="s1",
        screen_name="S",
        elements=[("e1", "A")],
        interactions=[s for s in segments if s.metadata.get("observation_kind") == "action"],
        groups=evidence.interaction_groups,
    )

    sub = plan_group_batches(
        "one",
        evidence.interaction_groups,
        {s.segment_id: len(s.text) for s in segments},
        max_segments=settings.flow_group_batch_max_segments,
        max_chars=settings.flow_group_batch_max_chars,
    )
    sizes = []
    for batch in sub:
        prompt = build_screen_actions_prompt(
            FlowPromptContext(project_name="P"),
            screen_id="s1",
            screen_name="S",
            elements=[("e1", "A")],
            interactions=[by_id[i] for i in batch.segment_ids],
            groups=batch.groups,
        )
        sizes.append(len(prompt.user))

    assert len(sub) > 1
    assert max(sizes) < len(unbounded.user), "each call is smaller than the whole screen"
    assert max(sizes) <= settings.flow_group_batch_max_chars * 2, "and bounded in absolute terms"


# --- scale and diverse application patterns ------------------------------------
#
# Generality is argued from several shapes, not from one. Each of these is a
# different pattern an unfamiliar application might present: a wide shallow
# site, a deep repetitive one, one that crosses an origin, and one routed
# entirely in the fragment.


def screen_obs(walk: Walk, url: str, key: str, controls: list[dict[str, str]]) -> None:
    """A screen observation with an explicit key, for patterns `Walk` cannot build."""
    walk.obs.append(
        {
            "kind": "screen",
            "index": len(walk.obs),
            "url": url,
            "screen_key": key,
            "title": None,
            "headings": [],
            "controls": controls,
            "links": [],
            "text": None,
        }
    )


def action_obs(walk: Walk, url: str, key: str, name: str = "Go") -> None:
    walk.obs.append(
        {
            "kind": "action",
            "index": len(walk.obs),
            "url": url,
            "screen_key": key,
            "action": "click",
            "target": {"role": "button", "name": name, "selector": None},
        }
    )


@pytest.mark.parametrize(
    ("label", "screens", "controls", "repeats"),
    [
        ("500 observations, wide", 28, 3, 5),
        ("1200 observations, wide", 66, 3, 5),
        ("1200 observations, deep", 10, 3, 39),
        ("1200 observations, many screens", 150, 2, 2),
    ],
)
def test_captures_well_above_the_cap_plan_and_cover_completely(
    label: str, screens: int, controls: int, repeats: int
) -> None:
    """Planning is total and bounded at every shape and size."""
    walk = long_walk(screens=screens, controls=controls, repeats=repeats)
    segments = walk.segments()
    settings = Settings(_env_file=None)
    evidence = SourceEvidence.from_segments(segments, primary_host=primary_host_of(segments))

    assert len(segments) > settings.flow_max_segments, label
    batches = plan_screen_batches(
        evidence,
        segments,
        max_segments=settings.flow_batch_max_segments,
        max_chars=settings.flow_batch_max_chars,
    )
    placed = [s for b in batches for s in b.segment_ids]

    assert set(placed) == set(evidence.observed), label
    assert len(placed) == len(set(placed)), label
    assert [k for b in batches for k in b.screen_keys] == list(evidence.screens), label
    for batch in batches:
        assert batch.segment_count <= settings.flow_batch_max_segments or batch.oversized


def test_the_projected_call_count_stays_inside_the_ceiling() -> None:
    """The ceiling was raised to 500 against this projection, not a guess."""
    settings = Settings(_env_file=None)
    for screens, controls, repeats in [(66, 3, 5), (150, 2, 2), (10, 3, 39)]:
        walk = long_walk(screens=screens, controls=controls, repeats=repeats)
        segments = walk.segments()
        evidence = SourceEvidence.from_segments(segments, primary_host=primary_host_of(segments))
        batches = plan_screen_batches(
            evidence,
            segments,
            max_segments=settings.flow_batch_max_segments,
            max_chars=settings.flow_batch_max_chars,
        )
        with_interactions = set(evidence.interactions.values())
        movement_calls = -(-len(evidence.navigations) // settings.flow_movement_batch_max_items)
        projected = len(batches) + len(with_interactions) + movement_calls

        assert projected <= settings.flow_max_walkthrough_provider_calls_per_run, (
            screens,
            projected,
        )


def test_a_capture_crossing_an_origin_keeps_one_identity_policy() -> None:
    """Every batch must agree about what a screen is called.

    `primary_host` is the capture-wide one, so a batch that happens to begin on
    the other origin does not re-key the screens around it.
    """
    walk = Walk()
    for index in range(30):
        host = "https://app.example.test" if index % 3 else "https://id.example.net"
        path = f"/p{index % 7}"
        screen_obs(walk, host + path, path.strip("/"), [{"role": "button", "name": "Go"}])
        for _ in range(14):
            action_obs(walk, host + path, path.strip("/"))

    segments = walk.segments()
    settings = Settings(_env_file=None)
    assert len(segments) > settings.flow_max_segments

    host = primary_host_of(segments)
    whole = SourceEvidence.from_segments(segments, primary_host=host)
    batches = plan_screen_batches(
        whole,
        segments,
        max_segments=settings.flow_batch_max_segments,
        max_chars=settings.flow_batch_max_chars,
    )
    by_id = {s.segment_id: s for s in segments}

    for batch in batches:
        own = [by_id[i] for i in batch.segment_ids if i in by_id]
        sliced = SourceEvidence.from_segments(own, primary_host=host)
        assert set(sliced.screens) <= set(whole.screens), batch.index

    # Seven paths on each of two origins is fourteen screens, and exactly the
    # seven that are not on the capture's own host carry it in their key.
    # Asserted without naming either host, because which one comes first is a
    # property of this fixture rather than of the rule.
    assert len(whole.screens) == 14, "both origins kept, neither fused into the other"
    qualified = [key for key in whole.screens if "." in key.split("/")[0]]
    assert len(qualified) == 7, "only the screens off the primary host are qualified"


def test_a_batch_rekeys_nothing_when_it_starts_on_another_origin() -> None:
    """The failure the capture-wide host prevents, stated directly."""
    walk = Walk()
    screen_obs(walk, "https://app.example.test/home", "home", [])
    screen_obs(walk, "https://id.example.net/home", "home", [])
    segments = walk.segments()
    host = primary_host_of(segments)

    whole = SourceEvidence.from_segments(segments, primary_host=host)
    second = SourceEvidence.from_segments([segments[1]], primary_host=host)
    its_own_way = SourceEvidence.from_segments([segments[1]])

    # A root path on another origin is named by that origin: `home` is the
    # capture's own landing screen and nothing else may be called it.
    assert set(whole.screens) == {"home", "id.example.net"}
    assert set(second.screens) == {"id.example.net"}, "agrees with the capture"
    assert set(its_own_way.screens) == {"home"}, "and would not, left to itself"


def test_distinct_spa_routes_survive_batching() -> None:
    """A fragment-routed application is many screens, not one.

    The route names are words rather than numbers on purpose: a numeric route
    component is masked as a record identifier, exactly as it is in a path, so
    `#/section/1` and `#/section/2` are deliberately *one* screen — see the test
    below. Distinct routes are distinct names.
    """
    names = [
        f"{a}-{b}"
        for a in ("alpha", "beta", "gamma", "delta", "epsilon")
        for b in ("one", "two", "three", "four", "five", "six", "seven", "eight")
    ]
    walk = Walk()
    for name in names:
        url = f"https://app.example.test/app#/section/{name}"
        screen_obs(walk, url, "app", [{"role": "button", "name": "Go"}])
        for _ in range(11):
            action_obs(walk, url, "app")

    segments = walk.segments()
    settings = Settings(_env_file=None)
    assert len(segments) > settings.flow_max_segments

    host = primary_host_of(segments)
    evidence = SourceEvidence.from_segments(segments, primary_host=host)
    assert len(evidence.screens) == len(names), "one screen per route, not one in total"

    batches = plan_screen_batches(
        evidence,
        segments,
        max_segments=settings.flow_batch_max_segments,
        max_chars=settings.flow_batch_max_chars,
    )
    placed = [s for b in batches for s in b.segment_ids]
    assert set(placed) == set(evidence.observed)
    assert len(batches) > 1


def test_a_record_id_in_an_spa_route_is_folded_like_one_in_a_path() -> None:
    """Two visits to one logical route are one screen, however it is routed.

    The counterpart of the test above, and the reason its routes are named
    rather than numbered: `#/orders/1041` and `#/orders/2298` address the same
    screen showing different records, exactly as `/orders/1041` does.
    """
    walk = Walk()
    for record in ("1041", "2298", "7", "90210"):
        url = f"https://app.example.test/app#/orders/{record}"
        screen_obs(walk, url, "app", [{"role": "button", "name": "Go"}])
        action_obs(walk, url, "app")

    segments = walk.segments()
    evidence = SourceEvidence.from_segments(segments, primary_host=primary_host_of(segments))

    assert set(evidence.screens) == {"app#/orders/{id}"}, "four visits, one screen"
    assert len(evidence.interactions) == 4, "and all four interactions are kept"


def test_the_call_ceiling_reports_how_to_resume(
    db_engine: Any,
) -> None:
    """Hitting the ceiling leaves durable work and says where to restart.

    Run against a committed project and run, because the resumable status is
    only meaningful when checkpointing is live — under the `db_session` fixture
    the store cannot see the run, so the run is correct but not resumable.
    """
    import sqlalchemy
    from sqlalchemy.orm import sessionmaker

    from app.core.errors import BudgetExceededError
    from app.flow.checkpoints import CheckpointStore
    from app.models import Project, Website
    from app.models.document import Document, SourceSegment

    factory = sessionmaker(bind=db_engine, expire_on_commit=False)
    walk = long_walk()
    segments = walk.segments()

    with factory() as session:
        website = Website(name=f"ceil {uuid.uuid4().hex[:8]}", base_url="https://e.test")
        project = Project(website=website, name="ceiling test")
        session.add(project)
        session.flush()
        document = Document(
            project_id=project.id,
            filename="capture.walkthrough.json",
            source_type="html",
            storage_path="inline://test/capture.walkthrough.json",
            metadata_={"adapter": "walkthrough", "input_format": "walkthrough"},
        )
        session.add(document)
        session.flush()
        for segment in segments:
            session.add(
                SourceSegment(
                    document_id=document.id,
                    segment_id=segment.segment_id,
                    text=segment.text,
                    source_type="html",
                    ordinal=segment.ordinal,
                    metadata_=segment.metadata,
                )
            )
        session.commit()
        project_id = project.id

    try:
        with factory() as session:
            service = FlowReconstructionService(
                provider=FakeProvider(*scripted(segments)),
                settings=settings_for(**stops_after(3, reserving=stage1_reservation())),
                # Bound to this engine: the default store reaches for
                # `app.db.SessionLocal`, which is a different database here.
                checkpoint_store=CheckpointStore(factory),
            )
            with pytest.raises(BudgetExceededError) as exc:
                service.reconstruct(session, project_id=project_id)

        details = exc.value.details
        assert details["limit"] == "output_tokens"
        assert details["resumable"] is True
        assert details["batches_total"] > 1
        assert details["resume_from_batch"] == details["batches_completed"]
        assert "processing_run_id" in details

        # And the batches that finished before the ceiling are durable.
        store = CheckpointStore(factory)
        saved = store.load(uuid.UUID(details["processing_run_id"]))
        assert saved, "completed work survived the refused call"
        assert any(c.status.value == "completed" for c in saved)
        assert details["batches_completed"] == sum(
            1 for c in saved if c.status.value == "completed"
        )

        # Nothing was approved: no flow version exists for a partial run.
        from app.models.artifact import FlowVersion

        with factory() as session:
            versions = (
                session.execute(
                    sqlalchemy.select(FlowVersion).where(FlowVersion.project_id == project_id)
                )
                .scalars()
                .all()
            )
        assert versions == [], "a partial reconstruction is never presented as a result"
    finally:
        purge_project(factory, project_id)


def test_resuming_after_the_ceiling_reuses_the_completed_batches(
    db_engine: Any,
) -> None:
    """The second run asks only for what the first did not finish."""
    from sqlalchemy.orm import sessionmaker

    from app.core.errors import BudgetExceededError
    from app.flow.checkpoints import CheckpointStore
    from app.models import Project, Website
    from app.models.document import Document, SourceSegment

    factory = sessionmaker(bind=db_engine, expire_on_commit=False)
    walk = long_walk()
    segments = walk.segments()

    with factory() as session:
        website = Website(name=f"resume2 {uuid.uuid4().hex[:8]}", base_url="https://e.test")
        project = Project(website=website, name="resume after ceiling")
        session.add(project)
        session.flush()
        document = Document(
            project_id=project.id,
            filename="capture.walkthrough.json",
            source_type="html",
            storage_path="inline://test/capture.walkthrough.json",
            metadata_={"adapter": "walkthrough", "input_format": "walkthrough"},
        )
        session.add(document)
        session.flush()
        for segment in segments:
            session.add(
                SourceSegment(
                    document_id=document.id,
                    segment_id=segment.segment_id,
                    text=segment.text,
                    source_type="html",
                    ordinal=segment.ordinal,
                    metadata_=segment.metadata,
                )
            )
        session.commit()
        project_id = project.id

    try:
        with factory() as session:
            first = FlowReconstructionService(
                provider=FakeProvider(*scripted(segments)),
                settings=settings_for(**stops_after(3, reserving=stage1_reservation())),
                checkpoint_store=CheckpointStore(factory),
            )
            with pytest.raises(BudgetExceededError) as exc:
                first.reconstruct(session, project_id=project_id)
        completed = exc.value.details["batches_completed"]
        assert completed >= 1

        store = CheckpointStore(factory)
        run_id = uuid.UUID(exc.value.details["processing_run_id"])
        reusable = store.reusable(run_id, purpose=STAGE1_PURPOSE)
        assert len(reusable) == completed

        # Every reusable checkpoint matches the batch it was produced for, so a
        # resumed run would skip exactly those and reprocess the rest.
        evidence = SourceEvidence.from_segments(segments, primary_host=primary_host_of(segments))
        batches = plan_screen_batches(
            evidence,
            segments,
            max_segments=Settings(_env_file=None).flow_batch_max_segments,
            max_chars=Settings(_env_file=None).flow_batch_max_chars,
        )
        # The service records a content fingerprint, not an id-only one, so a
        # re-captured page whose text changed under the same segment id cannot
        # reuse an answer about the old page. The test derives the same digest.
        by_id = {segment.segment_id: segment for segment in segments}
        for index, checkpoint in reusable.items():
            assert checkpoint.reusable_for(
                fingerprint=fingerprint_inputs([by_id[key] for key in batches[index].segment_ids])
            )
    finally:
        purge_project(factory, project_id)


# --- end-to-end durable resumption ---------------------------------------------
#
# The acceptance case for checkpointing, driven through the real service against
# committed rows: a run fails part way, a *fresh session* resumes it, and the
# result is compared against a clean run over the same input.
#
# These commit deliberately — durability is the property under test, and the
# `db_session` fixture's open transaction is invisible to the store's own
# sessions. `purge_project` leaves the shared database as it was found.


def seed_committed(factory: Any, segments: list[Any], name: str) -> Any:
    """A committed project holding `segments` as one walkthrough document."""
    from app.models import Project, Website
    from app.models.document import Document, SourceSegment

    with factory() as session:
        website = Website(name=f"{name} {uuid.uuid4().hex[:8]}", base_url="https://e.test")
        project = Project(website=website, name=name)
        session.add(project)
        session.flush()
        document = Document(
            project_id=project.id,
            filename="capture.walkthrough.json",
            source_type="html",
            storage_path="inline://test/capture.walkthrough.json",
            metadata_={"adapter": "walkthrough", "input_format": "walkthrough"},
        )
        session.add(document)
        session.flush()
        for segment in segments:
            session.add(
                SourceSegment(
                    document_id=document.id,
                    segment_id=segment.segment_id,
                    text=segment.text,
                    source_type="html",
                    ordinal=segment.ordinal,
                    metadata_=segment.metadata,
                )
            )
        session.commit()
        return project.id


def run_once(factory: Any, project_id: Any, responses: list[Any], **overrides: Any) -> Any:
    """One reconstruction on its own session, as one request would be.

    Commits on success and lets a failure roll back, which is exactly what
    `app.api.v1.flow` does — so a partial run leaves its checkpoints and no
    artifact, and a successful one leaves both.
    """
    from app.flow.checkpoints import CheckpointStore

    with factory() as session:
        service = FlowReconstructionService(
            provider=FakeProvider(*responses),
            settings=settings_for(**overrides),
            checkpoint_store=CheckpointStore(factory),
        )
        response = service.reconstruct(session, project_id=project_id)
        session.commit()
        return service, response


def flow_of(factory: Any, project_id: Any) -> dict[str, Any]:
    import sqlalchemy as sa

    from app.models.artifact import FlowVersion

    with factory() as session:
        version = (
            session.execute(
                sa.select(FlowVersion)
                .where(FlowVersion.project_id == project_id)
                .order_by(FlowVersion.created_at.desc())
            )
            .scalars()
            .first()
        )
        assert version is not None
        return dict(version.artifact)


def cited_segments(artifact: dict[str, Any]) -> set[str]:
    found: set[str] = set()
    for screen in artifact["screens"]:
        for bucket in (
            screen.get("source_refs"),
            *([e.get("source_refs") for e in screen.get("elements", [])]),
            *([a.get("source_refs") for a in screen.get("actions", [])]),
        ):
            for reference in bucket or ():
                found.add(reference["segment_id"])
    for edge in artifact.get("navigation", []):
        for reference in edge.get("source_refs", ()) or ():
            found.add(reference["segment_id"])
    return found


def test_a_failed_batched_run_resumes_in_a_fresh_session_and_matches_a_clean_run(
    db_engine: Any,
) -> None:
    """The acceptance case, end to end, through the real service.

    Run one fails after two batches have persisted. Run two is a separate
    session with a provider scripted for *only the remaining* calls — so if it
    asked for a completed batch again, `FakeProvider` would raise on the
    unscripted call and this test would fail. The resulting flow is then
    compared, claim for claim, against a clean single run over the same input.
    """
    import sqlalchemy as sa
    from sqlalchemy.orm import sessionmaker

    from app.core.errors import LLMError
    from app.flow.checkpoints import CheckpointStore
    from app.flow.prompt import STAGE1_PROMPT_VERSION
    from app.models.enums import ChunkStatus

    factory = sessionmaker(bind=db_engine, expire_on_commit=False)
    walk = long_walk()
    segments = walk.segments()
    responses = scripted(segments)
    evidence = SourceEvidence.from_segments(segments, primary_host=primary_host_of(segments))
    batches = plan_screen_batches(
        evidence,
        segments,
        max_segments=Settings(_env_file=None).flow_batch_max_segments,
        max_chars=Settings(_env_file=None).flow_batch_max_chars,
    )
    assert len(batches) > 3, "needs several batches for a partial failure to mean anything"

    resumed_id = seed_committed(factory, segments, "resume e2e")
    # A structurally identical capture, not the same one: `segment_id` is unique
    # across the whole table, so one capture cannot be seeded twice. The
    # comparison is therefore structural and coverage-based rather than an ID
    # equality, which is the right comparison anyway — what must match is the
    # flow that was reconstructed, not the identifiers it happened to cite.
    clean_walk = long_walk()
    clean_segments = clean_walk.segments()
    clean_id = seed_committed(factory, clean_segments, "clean e2e")
    store = CheckpointStore(factory)

    try:
        # --- run one: two batches land, the third call fails ------------------
        failing = [responses[0], responses[1], LLMError("the provider fell over")]
        with pytest.raises(LLMError, match="fell over"):
            run_once(factory, resumed_id, failing)

        completed = store.reusable_for_project(resumed_id, purpose=STAGE1_PURPOSE)
        assert set(completed) == {0, 1}, "exactly the batches that finished are durable"
        every = store.load_for_project(resumed_id)
        assert any(c.status is ChunkStatus.FAILED for c in every), "the failure is recorded"
        failed = next(c for c in every if c.status is ChunkStatus.FAILED)
        assert failed.chunk_index == 2
        assert failed.output is None

        # Nothing was approved by a partial run.
        from app.models.artifact import FlowVersion

        with factory() as session:
            assert (
                session.execute(
                    sa.select(sa.func.count())
                    .select_from(FlowVersion)
                    .where(FlowVersion.project_id == resumed_id)
                ).scalar()
                == 0
            ), "a partial reconstruction is never an artifact"

        # --- run two: a fresh session, scripted for the remainder only -------
        remaining = responses[2:]
        service, response = run_once(factory, resumed_id, remaining)
        assert response.flow_version is not None

        stage1_calls = [
            call for call in calls_of(service) if getattr(call, "purpose", "") == STAGE1_PURPOSE
        ]
        assert len(stage1_calls) == len(batches) - 2, "only the unfinished batches were asked for"

        # --- the clean run, for comparison -----------------------------------
        _clean_service, clean_response = run_once(factory, clean_id, scripted(clean_segments))
        assert clean_response.flow_version is not None

        resumed_flow = flow_of(factory, resumed_id)
        clean_flow = flow_of(factory, clean_id)

        # Same screens, same claims, same order.
        assert [s["screen_id"] for s in resumed_flow["screens"]] == [
            s["screen_id"] for s in clean_flow["screens"]
        ]
        assert sum(len(s["elements"]) for s in resumed_flow["screens"]) == sum(
            len(s["elements"]) for s in clean_flow["screens"]
        )
        assert sum(len(s["actions"]) for s in resumed_flow["screens"]) == sum(
            len(s["actions"]) for s in clean_flow["screens"]
        )
        assert len(resumed_flow["navigation"]) == len(clean_flow["navigation"])

        # Same evidence coverage, and complete on both sides. Compared as
        # coverage of each capture's own evidence, since the two captures carry
        # different segment IDs by necessity.
        clean_evidence = SourceEvidence.from_segments(
            clean_segments, primary_host=primary_host_of(clean_segments)
        )
        assert set(evidence.interactions) <= cited_segments(resumed_flow), (
            "every recorded interaction is cited in the resumed flow"
        )
        assert set(clean_evidence.interactions) <= cited_segments(clean_flow)
        assert len(cited_segments(resumed_flow)) == len(cited_segments(clean_flow)), (
            "the same amount of evidence is accounted for either way"
        )

        # No duplicate entities. A screen is unique in the flow; an element
        # and an action belong to a screen, so they are unique within one —
        # two screens may legitimately each carry a control of the same name.
        screen_ids = [s["screen_id"] for s in resumed_flow["screens"]]
        assert len(screen_ids) == len(set(screen_ids)), "no screen declared twice"
        for screen in resumed_flow["screens"]:
            elements = [e["element_id"] for e in screen["elements"]]
            actions = [a["action_id"] for a in screen["actions"]]
            assert len(elements) == len(set(elements)), screen["screen_id"]
            assert len(actions) == len(set(actions)), screen["screen_id"]

        # No duplicate checkpoint *processing*. Within one run a batch has
        # exactly one row, so a retry updates rather than appends. Across runs
        # there may be two — batch 2 failed in the first attempt and completed
        # in the second, which is the record of what happened and not a
        # duplicate — and reuse resolves that to one answer per batch.
        with factory() as session:
            total, distinct = session.execute(
                sa.text(
                    "select count(*), "
                    "count(distinct (processing_run_id, purpose, chunk_index)) "
                    "from processing_run_chunks c "
                    "join processing_runs r on r.id = c.processing_run_id "
                    "where r.project_id = :pid"
                ),
                {"pid": resumed_id},
            ).one()
        assert total == distinct, "one row per batch per run"

        resolved = store.reusable_for_project(resumed_id, purpose=STAGE1_PURPOSE)
        assert len(resolved) == len(batches), "one reusable answer per batch, no ambiguity"
        by_id = {segment.segment_id: segment for segment in segments}
        assert all(
            checkpoint.reusable_for(
                fingerprint=fingerprint_inputs([by_id[key] for key in batches[index].segment_ids]),
                prompt_version=STAGE1_PROMPT_VERSION,
            )
            for index, checkpoint in resolved.items()
        ), "and every one of them matches the batch it belongs to"
    finally:
        purge_project(factory, resumed_id)
        purge_project(factory, clean_id)


def test_resumption_refuses_a_checkpoint_from_another_prompt_version(
    db_engine: Any,
) -> None:
    """A stored answer to a different question is not reused."""
    from sqlalchemy.orm import sessionmaker

    from app.flow.checkpoints import PLANNER_VERSION, CheckpointStore
    from app.flow.prompt import STAGE1_PROMPT_VERSION

    factory = sessionmaker(bind=db_engine, expire_on_commit=False)
    walk = long_walk()
    segments = walk.segments()
    project_id = seed_committed(factory, segments, "prompt version")
    store = CheckpointStore(factory)

    try:
        evidence = SourceEvidence.from_segments(segments, primary_host=primary_host_of(segments))
        batches = plan_screen_batches(
            evidence,
            segments,
            max_segments=Settings(_env_file=None).flow_batch_max_segments,
            max_chars=Settings(_env_file=None).flow_batch_max_chars,
        )
        by_id = {s.segment_id: s for s in segments}
        own = [by_id[i] for i in batches[0].segment_ids if i in by_id]

        with factory() as session:
            from app.models.processing import ProcessingRun

            run = ProcessingRun(project_id=project_id, status="failed")
            session.add(run)
            session.commit()
            run_id = run.id

        store.record_completed(
            run_id,
            purpose=STAGE1_PURPOSE,
            chunk_index=0,
            segment_ids=batches[0].segment_ids,
            output=merged_actions_draft_data(own),
            prompt_version=STAGE1_PROMPT_VERSION - 1,
        )
        checkpoint = store.reusable_for_project(project_id, purpose=STAGE1_PURPOSE)[0]

        assert checkpoint.reusable_for(
            segment_ids=batches[0].segment_ids,
            prompt_version=STAGE1_PROMPT_VERSION - 1,
        ), "reusable for the prompt it was produced under"
        assert not checkpoint.reusable_for(
            segment_ids=batches[0].segment_ids, prompt_version=STAGE1_PROMPT_VERSION
        ), "and refused for the prompt now in force"
        assert not checkpoint.reusable_for(
            segment_ids=batches[0].segment_ids, planner_version=PLANNER_VERSION + 1
        ), "and refused for another planner"
    finally:
        purge_project(factory, project_id)


def test_the_call_budget_bounds_a_resumed_run_too(db_engine: Any) -> None:
    """Accounting is per run, and a reused batch costs no call.

    So a resumption has *more* headroom than the run it continues, never less —
    which is what makes a long capture finishable across attempts rather than
    restarting against the same ceiling forever.
    """
    from sqlalchemy.orm import sessionmaker

    from app.core.errors import BudgetExceededError
    from app.flow.checkpoints import CheckpointStore

    factory = sessionmaker(bind=db_engine, expire_on_commit=False)
    walk = long_walk()
    segments = walk.segments()
    responses = scripted(segments)
    project_id = seed_committed(factory, segments, "budget resume")
    store = CheckpointStore(factory)

    try:
        # Three batches' worth of ceiling, so the fourth is refused.
        with pytest.raises(BudgetExceededError) as first:
            run_once(
                factory,
                project_id,
                responses,
                **stops_after(3, reserving=stage1_reservation()),
            )
        assert first.value.details["calls_made"] == 3
        completed = store.reusable_for_project(project_id, purpose=STAGE1_PURPOSE)
        assert len(completed) == 3

        # The same ceiling again: the three reused batches cost nothing, so the
        # second attempt gets three *new* batches done.
        with pytest.raises(BudgetExceededError) as second:
            run_once(
                factory,
                project_id,
                responses[3:],
                **stops_after(3, reserving=stage1_reservation()),
            )
        assert second.value.details["calls_made"] == 3, "still bounded"
        assert len(store.reusable_for_project(project_id, purpose=STAGE1_PURPOSE)) == 6, (
            "progress accumulated across attempts"
        )
    finally:
        purge_project(factory, project_id)


def test_purging_a_committed_project_leaves_no_residue(db_engine: Any) -> None:
    """The fixtures commit, so they are also responsible for cleaning up.

    Asserted about *this* project rather than about the tables, because another
    test committing concurrently is not this test's failure — and a global
    count is exactly the brittle assertion that made three ingestion tests fail
    when these fixtures first leaked.
    """
    import sqlalchemy as sa
    from sqlalchemy.orm import sessionmaker

    from app.models import Project
    from app.models.document import Document, SourceSegment
    from app.models.processing import ProcessingRun

    factory = sessionmaker(bind=db_engine, expire_on_commit=False)
    walk = long_walk(screens=6, controls=2, repeats=2)
    segments = walk.segments()
    project_id = seed_committed(factory, segments, "residue")

    with factory() as session:
        assert session.get(Project, project_id) is not None

    purge_project(factory, project_id)

    with factory() as session:
        assert session.get(Project, project_id) is None
        assert (
            session.execute(
                sa.select(sa.func.count())
                .select_from(Document)
                .where(Document.project_id == project_id)
            ).scalar()
            == 0
        )
        assert (
            session.execute(
                sa.select(sa.func.count())
                .select_from(ProcessingRun)
                .where(ProcessingRun.project_id == project_id)
            ).scalar()
            == 0
        )
        # And its segments are gone, identified by the IDs it held.
        assert (
            session.execute(
                sa.select(sa.func.count())
                .select_from(SourceSegment)
                .where(SourceSegment.segment_id.in_([s.segment_id for s in segments]))
            ).scalar()
            == 0
        )


# --- stage-1b checkpointing ----------------------------------------------------
#
# Stage 1b is one call per screen, so on a long capture it is the bulk of what a
# run spends: 200 of a projected 228 calls for a 200-screen walkthrough. Until
# it was checkpointed, a resumption repeated all of it — stage 1 was reused and
# then every screen was asked about again.


def stage1b_calls(service: Any) -> list[Any]:
    from app.flow.service import STAGE1B_PURPOSE

    return [c for c in calls_of(service) if getattr(c, "purpose", "") == STAGE1B_PURPOSE]


def test_completed_stage1b_screens_are_checkpointed(db_engine: Any) -> None:
    """One checkpoint per stage-1b call, each naming the screen it answered."""
    from sqlalchemy.orm import sessionmaker

    from app.flow.checkpoints import CheckpointStore
    from app.flow.service import STAGE1B_PURPOSE

    factory = sessionmaker(bind=db_engine, expire_on_commit=False)
    walk = long_walk()
    segments = walk.segments()
    project_id = seed_committed(factory, segments, "stage1b checkpoints")
    store = CheckpointStore(factory)

    try:
        service, response = run_once(factory, project_id, scripted(segments))
        assert response.flow_version is not None

        saved = store.reusable_for_project(project_id, purpose=STAGE1B_PURPOSE)
        assert len(saved) == len(stage1b_calls(service)), "one per call"

        evidence = SourceEvidence.from_segments(segments, primary_host=primary_host_of(segments))
        # Every checkpoint names a screen the capture actually observed, and
        # covers only that screen's own interactions.
        for checkpoint in saved.values():
            assert checkpoint.screen_key in evidence.screens, checkpoint.screen_key
            for segment_id in checkpoint.segment_ids:
                assert evidence.interactions[segment_id] == checkpoint.screen_key
    finally:
        purge_project(factory, project_id)


def test_a_failure_during_stage1b_resumes_without_repeating_finished_screens(
    db_engine: Any,
) -> None:
    """The acceptance case for this batch, end to end in a fresh session.

    Run one gets through stage 1 and part of stage 1b, then the provider fails.
    Run two is scripted for *only* the remaining calls, so re-asking about a
    finished screen would hit an unscripted call and `FakeProvider` would raise.
    """
    from sqlalchemy.orm import sessionmaker

    from app.core.errors import LLMError
    from app.flow.checkpoints import CheckpointStore
    from app.flow.service import STAGE1_PURPOSE, STAGE1B_PURPOSE

    factory = sessionmaker(bind=db_engine, expire_on_commit=False)
    walk = long_walk()
    segments = walk.segments()
    responses = scripted(segments)

    evidence = SourceEvidence.from_segments(segments, primary_host=primary_host_of(segments))
    batches = plan_screen_batches(
        evidence,
        segments,
        max_segments=Settings(_env_file=None).flow_batch_max_segments,
        max_chars=Settings(_env_file=None).flow_batch_max_chars,
    )
    stage1_count = len(batches)
    # Fail four calls into stage 1b, so several screens are already done.
    fail_after_stage1b = 4
    cut = stage1_count + fail_after_stage1b

    resumed_id = seed_committed(factory, segments, "stage1b resume")
    clean_walk = long_walk()
    clean_segments = clean_walk.segments()
    clean_id = seed_committed(factory, clean_segments, "stage1b clean")
    store = CheckpointStore(factory)

    try:
        with pytest.raises(LLMError, match="stopped responding"):
            run_once(
                factory,
                resumed_id,
                [*responses[:cut], LLMError("the provider stopped responding")],
            )

        done_stage1 = store.reusable_for_project(resumed_id, purpose=STAGE1_PURPOSE)
        done_stage1b = store.reusable_for_project(resumed_id, purpose=STAGE1B_PURPOSE)
        assert len(done_stage1) == stage1_count, "every stage-1 batch landed"
        assert len(done_stage1b) == fail_after_stage1b, "and four stage-1b screens"
        assert set(done_stage1b) == set(range(fail_after_stage1b)), "indexed from zero"

        # Resume: scripted for the remainder only.
        service, response = run_once(factory, resumed_id, responses[cut:])
        assert response.flow_version is not None
        assert (
            len(stage1b_calls(service))
            == len([r for r in responses if "actions" in r]) - fail_after_stage1b
        ), "only the unfinished screens were asked about"

        # Compare with a clean run over an equivalent capture.
        _clean, clean_response = run_once(factory, clean_id, scripted(clean_segments))
        assert clean_response.flow_version is not None

        resumed_flow = flow_of(factory, resumed_id)
        clean_flow = flow_of(factory, clean_id)

        assert [s["screen_id"] for s in resumed_flow["screens"]] == [
            s["screen_id"] for s in clean_flow["screens"]
        ]
        assert sum(len(s["actions"]) for s in resumed_flow["screens"]) == sum(
            len(s["actions"]) for s in clean_flow["screens"]
        )
        assert sum(len(s["elements"]) for s in resumed_flow["screens"]) == sum(
            len(s["elements"]) for s in clean_flow["screens"]
        )
        assert len(resumed_flow["navigation"]) == len(clean_flow["navigation"])

        # Strict completeness held: every recorded interaction is cited.
        assert set(evidence.interactions) <= cited_segments(resumed_flow)
        assert len(cited_segments(resumed_flow)) == len(cited_segments(clean_flow))

        # Chronology and multiplicity survived. Each screen's actions cite that
        # screen's own interactions, in the order the capture recorded them.
        ordinals = {s.segment_id: s.ordinal for s in segments}
        for screen in resumed_flow["screens"]:
            for action in screen["actions"]:
                cited = [r["segment_id"] for r in action["source_refs"]]
                positions = [ordinals[c] for c in cited if c in ordinals]
                assert positions == sorted(positions), action["action_id"]
    finally:
        purge_project(factory, resumed_id)
        purge_project(factory, clean_id)


def test_a_stage1b_checkpoint_is_refused_for_another_screen(db_engine: Any) -> None:
    """Screen identity is an independent condition, not only the fingerprint."""
    from sqlalchemy.orm import sessionmaker

    from app.flow.checkpoints import PLANNER_VERSION, CheckpointStore
    from app.flow.prompt import STAGE1B_PROMPT_VERSION
    from app.flow.service import STAGE1B_PURPOSE

    factory = sessionmaker(bind=db_engine, expire_on_commit=False)
    walk = long_walk()
    segments = walk.segments()
    project_id = seed_committed(factory, segments, "stage1b identity")
    store = CheckpointStore(factory)

    try:
        _service, _response = run_once(factory, project_id, scripted(segments))
        saved = store.reusable_for_project(project_id, purpose=STAGE1B_PURPOSE)
        checkpoint = saved[0]
        assert checkpoint.screen_key is not None

        # The digest the service recorded, which is over the segments the call
        # was sent rather than over their ids alone. Read back from the row so
        # this test stays about the screen-key rule it was written for.
        recorded = checkpoint.input_fingerprint

        assert checkpoint.reusable_for(
            fingerprint=recorded,
            prompt_version=STAGE1B_PROMPT_VERSION,
            screen_key=checkpoint.screen_key,
        ), "reusable for the screen it answered about"

        for refused, why in [
            ({"screen_key": "some-other-screen"}, "another screen"),
            ({"prompt_version": STAGE1B_PROMPT_VERSION + 1}, "another prompt"),
            ({"planner_version": PLANNER_VERSION + 1}, "another planner"),
            ({"fingerprint": "0" * 64}, "different inputs"),
        ]:
            arguments = {
                "fingerprint": recorded,
                "prompt_version": STAGE1B_PROMPT_VERSION,
                "screen_key": checkpoint.screen_key,
                **refused,
            }
            assert not checkpoint.reusable_for(**arguments), why
    finally:
        purge_project(factory, project_id)


def test_rerunning_stage1b_creates_no_duplicate_checkpoints(db_engine: Any) -> None:
    """A retry updates its row; two attempts never leave two answers per batch."""
    import sqlalchemy as sa
    from sqlalchemy.orm import sessionmaker

    from app.flow.checkpoints import CheckpointStore
    from app.flow.service import STAGE1B_PURPOSE

    factory = sessionmaker(bind=db_engine, expire_on_commit=False)
    walk = long_walk()
    segments = walk.segments()
    project_id = seed_committed(factory, segments, "stage1b duplicates")
    store = CheckpointStore(factory)

    try:
        service, _first = run_once(factory, project_id, scripted(segments))
        first_calls = len(stage1b_calls(service))

        # A second run of the same project reuses everything, so it asks for
        # nothing at stage 1b at all.
        second, _response = run_once(factory, project_id, [])
        assert stage1b_calls(second) == [], "an idempotent rerun asks for nothing"

        with factory() as session:
            total, distinct = session.execute(
                sa.text(
                    "select count(*), "
                    "count(distinct (processing_run_id, purpose, chunk_index)) "
                    "from processing_run_chunks c "
                    "join processing_runs r on r.id = c.processing_run_id "
                    "where r.project_id = :pid and c.purpose = :purpose"
                ),
                {"pid": project_id, "purpose": STAGE1B_PURPOSE},
            ).one()
        assert total == distinct, "one row per batch per run"

        resolved = store.reusable_for_project(project_id, purpose=STAGE1B_PURPOSE)
        assert len(resolved) == first_calls, "one answer per batch, no ambiguity"
    finally:
        purge_project(factory, project_id)


def test_stage1b_reuse_survives_a_process_restart(db_engine: Any) -> None:
    """A brand new store and service, nothing carried in memory."""
    from sqlalchemy.orm import sessionmaker

    from app.flow.checkpoints import CheckpointStore
    from app.flow.service import STAGE1B_PURPOSE

    factory = sessionmaker(bind=db_engine, expire_on_commit=False)
    walk = long_walk()
    segments = walk.segments()
    project_id = seed_committed(factory, segments, "stage1b restart")

    try:
        run_once(factory, project_id, scripted(segments))

        restarted = CheckpointStore(sessionmaker(bind=db_engine, expire_on_commit=False))
        saved = restarted.reusable_for_project(project_id, purpose=STAGE1B_PURPOSE)
        assert saved, "the checkpoints are on disk, not in a process"
        assert all(c.screen_key for c in saved.values())

        # And a fresh service reuses them: no stage-1b call is made.
        service, response = run_once(factory, project_id, [])
        assert response.flow_version is not None
        assert stage1b_calls(service) == []
    finally:
        purge_project(factory, project_id)


def test_the_call_budget_bounds_stage1b_across_attempts(db_engine: Any) -> None:
    """Reused screens cost no call, so attempts make progress rather than loop."""
    from sqlalchemy.orm import sessionmaker

    from app.core.errors import BudgetExceededError
    from app.flow.checkpoints import CheckpointStore
    from app.flow.service import STAGE1B_PURPOSE

    factory = sessionmaker(bind=db_engine, expire_on_commit=False)
    walk = long_walk()
    segments = walk.segments()
    responses = scripted(segments)
    project_id = seed_committed(factory, segments, "stage1b budget")
    store = CheckpointStore(factory)

    try:
        evidence = SourceEvidence.from_segments(segments, primary_host=primary_host_of(segments))
        batches = plan_screen_batches(
            evidence,
            segments,
            max_segments=Settings(_env_file=None).flow_batch_max_segments,
            max_chars=Settings(_env_file=None).flow_batch_max_chars,
        )
        ceiling = len(batches) + 3

        with pytest.raises(BudgetExceededError) as first:
            run_once(
                factory,
                project_id,
                responses,
                # Every call reserves the same ceiling here, which is what
                # makes the arithmetic in `stops_after` hold across a stop
                # that falls inside stage 1b: stage 1 otherwise reserves twice
                # as much as stage 1b, and no single token ceiling can both
                # admit nine of the larger and refuse the thirteenth smaller.
                flow_stage1_max_output_tokens=stage1b_reservation(),
                **stops_after(len(batches) + 3, reserving=stage1b_reservation()),
            )
        assert first.value.details["calls_made"] == ceiling
        after_first = len(store.reusable_for_project(project_id, purpose=STAGE1B_PURPOSE))
        assert after_first == 3, "three stage-1b screens landed before the ceiling"

        with pytest.raises(BudgetExceededError) as second:
            run_once(
                factory,
                project_id,
                responses[len(batches) + 3 :],
                **stops_after(3, reserving=stage1b_reservation()),
            )
        assert second.value.details["calls_made"] == 3, "still bounded"
        after_second = len(store.reusable_for_project(project_id, purpose=STAGE1B_PURPOSE))
        assert after_second == after_first + 3, "and progress accumulated"
    finally:
        purge_project(factory, project_id)


def test_the_stage1b_tests_leave_no_residue(db_engine: Any) -> None:
    import sqlalchemy as sa
    from sqlalchemy.orm import sessionmaker

    from app.models import Project
    from app.models.processing import ProcessingRunChunk

    factory = sessionmaker(bind=db_engine, expire_on_commit=False)
    walk = long_walk(screens=6, controls=2, repeats=2)
    segments = walk.segments()
    project_id = seed_committed(factory, segments, "stage1b residue")
    purge_project(factory, project_id)

    with factory() as session:
        assert session.get(Project, project_id) is None
        assert (
            session.execute(
                sa.select(sa.func.count())
                .select_from(ProcessingRunChunk)
                .where(
                    ProcessingRunChunk.segment_ids.cast(sa.Text).like(f"%{segments[0].segment_id}%")
                )
            ).scalar()
            == 0
        ), "its checkpoints went with it"


# --- stage 2 records its failures, as stage 1 and stage 1b already did --------


def test_a_failed_navigation_batch_is_recorded_like_any_other(
    db_engine: Any,
) -> None:
    """Stage 2's batch loop checkpointed success and said nothing about failure.

    Stage 1 (`record_failed` on its `AppError` path) and stage 1b both wrote a
    `FAILED` row and enriched the error with where to resume. The stage-2 loop
    wrote `record_completed` only, so a run that died in navigation left the
    batch that broke indistinguishable from one that was never attempted — the
    exact distinction `processing_run_chunks.status` exists to carry — and the
    error carried no resume information at all.

    Here the navigation call fails after stage 1 and stage 1b have completed.
    What has to be true afterwards: a `FAILED` row for the navigation batch, a
    scrubbed diagnostic on it, every stage-1 batch still `COMPLETED` and
    durable, resume information on the error, and no artifact.
    """
    import sqlalchemy as sa
    from sqlalchemy.orm import sessionmaker

    from app.core.errors import LLMError
    from app.flow.checkpoints import CheckpointStore
    from app.models.enums import ChunkStatus

    factory = sessionmaker(bind=db_engine, expire_on_commit=False)
    # Above the segment cap, so the run takes the *batched* path — the
    # unbatched stage 2 makes one call and has no batch loop to record.
    walk = long_walk()
    segments = walk.segments()
    assert len(segments) > Settings(_env_file=None).flow_max_segments
    project_id = seed_committed(factory, segments, "stage2 failure")

    try:
        # One movement batch, so the last scripted response is the navigation
        # one and replacing it needs no arithmetic over the plan.
        responses = scripted(segments)
        assert "navigation" in responses[-1], "the last call is the navigation one"
        script = [*responses[:-1], LLMError("the provider gave up on navigation")]

        with factory() as session:
            service = FlowReconstructionService(
                provider=FakeProvider(*script),
                settings=settings_for(),
                checkpoint_store=CheckpointStore(factory),
            )
            with pytest.raises(LLMError) as exc:
                service.reconstruct(session, project_id=project_id)

        details = exc.value.details
        assert details["resumable"] is True
        assert details["resume_from_batch"] == 0
        assert details["batches_completed"] == 0
        assert details["batches_total"] == 1
        run_id = uuid.UUID(details["processing_run_id"])

        saved = CheckpointStore(factory).load_for_project(project_id)
        stage2 = [c for c in saved if c.purpose == STAGE2_PURPOSE]
        assert len(stage2) == 1
        assert stage2[0].status is ChunkStatus.FAILED
        assert stage2[0].output is None

        # `Checkpoint` carries no diagnostic, so the scrubbed message is read
        # from the row itself — that it is stored at all is half the fix.
        from app.models.processing import ProcessingRunChunk

        with factory() as session:
            row = (
                session.execute(
                    sa.select(ProcessingRunChunk)
                    .where(ProcessingRunChunk.processing_run_id == run_id)
                    .where(ProcessingRunChunk.purpose == STAGE2_PURPOSE)
                )
                .scalars()
                .one()
            )
            assert row.error_message, "the failure says something"
            assert row.output is None
            assert row.segment_ids, "and names the evidence the batch covered"

        # Stage 1 is untouched by the navigation failure, so a resume starts
        # from navigation rather than from the beginning.
        stage1 = [c for c in saved if c.purpose == STAGE1_PURPOSE]
        assert stage1 and all(c.status is ChunkStatus.COMPLETED for c in stage1)
        assert all(c.output is not None for c in stage1)

        # No artifact: a partial reconstruction is never presented as a result.
        from app.models.artifact import FlowVersion

        with factory() as session:
            assert (
                session.execute(
                    sa.select(sa.func.count())
                    .select_from(FlowVersion)
                    .where(FlowVersion.project_id == project_id)
                ).scalar()
                == 0
            )
    finally:
        purge_project(factory, project_id)
