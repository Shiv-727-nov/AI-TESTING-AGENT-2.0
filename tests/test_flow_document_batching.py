"""Bounded, checkpointed pass 1 for a long document.

The document path was two calls regardless of length. `build_flow_prompt`
admits a catalogue up to `flow_max_segments`, so a 300-segment specification
produced one call carrying all 300 segments — the same unbounded request
`app.flow.batching` exists to stop on the capture path, and the reason stage 1
there was batched in the first place. A failure anywhere in a long document's
reconstruction also lost the whole run: nothing on this path was checkpointed.

What these pin:

* **the planner** divides a document into bounded units that own every segment
  exactly once, keep catalogue order, and keep leading context distinct from
  ownership — so a coverage count over ownership is a partition;
* **the merge** treats two batches describing one screen as one screen, unions
  their evidence rather than discarding the later batch's, and *surfaces*
  scalar disagreements instead of silently preferring one;
* **the run** is bounded end to end, checkpoints each batch as it completes,
  records the batch that failed as `FAILED`, and reuses completed batches on a
  later run of the same project;
* **short documents are untouched** — at or below the bound the path is the
  single call it always was, which is what the 32-segment PDF regressions in
  `tests/test_flow_document_path.py` depend on.

Offline: the provider is scripted, and no live browser or network is involved.
"""

import uuid
from collections.abc import Iterator
from typing import Any

import pytest
import sqlalchemy as sa
from pydantic import ValidationError
from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings
from app.core.errors import AppError, LLMError
from app.core.ids import make_segment_id
from app.flow.checkpoints import CheckpointStore, fingerprint_inputs
from app.flow.document import (
    DOCUMENT_STAGE1_PROMPT_VERSION,
    merge_document_drafts,
    plan_document_batches,
)
from app.flow.service import (
    DOCUMENT_STAGE1_PURPOSE,
    DOCUMENT_STAGE2_PURPOSE,
    FlowReconstructionService,
)
from app.flow.staged import FlowDraft
from app.models.enums import ChunkStatus
from app.schemas.enums import SourceType
from app.schemas.source import SourceSegment
from tests.fakes import FakeProvider
from tests.test_flow_long_walkthrough import purge_project
from tests.test_flow_staged import calls_of

DOC_UUID = uuid.UUID("3f2a1b0c-0000-4000-8000-000000000001")


def settings_for(**overrides: Any) -> Settings:
    return Settings(_env_file=None, **overrides)


def doc_segments(
    count: int, *, size: int = 60, document_id: uuid.UUID = DOC_UUID
) -> list[SourceSegment]:
    """`count` prose segments of a document, in catalogue order.

    `document_id` defaults to a constant so the pure tests read predictably;
    the DB fixture passes a fresh one because `source_segments.segment_id` is
    unique across the whole table, not per document.
    """
    return [
        SourceSegment(
            segment_id=make_segment_id(document_id, index),
            text=f"Paragraph {index} of the specification. " + "detail " * (size // 7),
            source_type=SourceType.TEXT,
            ordinal=index,
        )
        for index in range(count)
    ]


# --- the planner ---------------------------------------------------------------


@pytest.mark.parametrize("count", [1, 2, 59, 60, 61, 119, 149, 150, 151, 400, 401, 1200])
def test_every_segment_is_owned_by_exactly_one_batch(count: int) -> None:
    """Totality and partition, which every coverage guarantee downstream needs."""
    segments = doc_segments(count)
    batches = plan_document_batches(segments, max_segments=60, max_chars=24_000, overlap=2)

    owned = [key for batch in batches for key in batch.own_segment_ids]
    assert owned == [segment.segment_id for segment in segments], "order preserved"
    assert len(set(owned)) == count, "no segment owned twice"


@pytest.mark.parametrize("count", [1, 60, 61, 149, 150, 151, 400, 401, 1200])
def test_no_batch_exceeds_the_configured_bound(count: int) -> None:
    batches = plan_document_batches(
        doc_segments(count), max_segments=60, max_chars=240_000, overlap=2
    )
    assert all(len(batch.segment_ids) <= 60 for batch in batches)
    assert all(batch.own_count >= 1 for batch in batches), "every batch makes progress"


def test_context_is_distinct_from_ownership() -> None:
    """Overlap is sent, never owned — conflating them is what breaks coverage."""
    batches = plan_document_batches(
        doc_segments(130), max_segments=60, max_chars=240_000, overlap=2
    )

    assert len(batches) > 1
    assert batches[0].context_segment_ids == (), "the first batch has nothing before it"
    for batch in batches[1:]:
        assert len(batch.context_segment_ids) == 2
        assert not set(batch.context_segment_ids) & set(batch.own_segment_ids)
    # And the context really is the preceding batch's tail, so it is context
    # rather than an arbitrary extra read.
    assert batches[1].context_segment_ids == batches[0].own_segment_ids[-2:]


def test_a_single_call_when_the_document_fits_one_batch() -> None:
    batches = plan_document_batches(doc_segments(60), max_segments=60, max_chars=240_000, overlap=2)
    assert len(batches) == 1
    assert batches[0].context_segment_ids == ()
    assert not batches[0].oversized


def test_overlap_at_or_above_the_bound_still_makes_progress() -> None:
    """Clamped rather than deadlocked: context can never crowd out the owner."""
    batches = plan_document_batches(doc_segments(10), max_segments=3, max_chars=240_000, overlap=9)
    owned = [key for batch in batches for key in batch.own_segment_ids]
    assert len(owned) == 10
    assert all(batch.own_count >= 1 for batch in batches)


def test_one_segment_larger_than_a_whole_batch_is_sent_alone() -> None:
    """It cannot be made to fit, so it is marked rather than dropped."""
    segments = doc_segments(3, size=10)
    segments[1] = SourceSegment(
        segment_id=make_segment_id(DOC_UUID, 1),
        text="y" * 5_000,
        source_type=SourceType.TEXT,
        ordinal=1,
    )
    batches = plan_document_batches(segments, max_segments=60, max_chars=1_000, overlap=2)

    oversized = [batch for batch in batches if batch.oversized]
    assert len(oversized) == 1
    assert oversized[0].own_count == 1
    assert oversized[0].context_segment_ids == (), "no context piled on top of it"
    owned = [key for batch in batches for key in batch.own_segment_ids]
    assert len(owned) == 3, "and nothing was dropped to make room"


def test_an_empty_document_is_refused_predictably() -> None:
    with pytest.raises(AppError) as exc:
        plan_document_batches([], max_segments=60, max_chars=24_000)
    assert "no source segments" in exc.value.message


def test_duplicate_segment_ids_are_refused_before_any_call() -> None:
    """Ownership cannot be a partition if an id appears twice."""
    segments = doc_segments(2) + doc_segments(2)
    with pytest.raises(AppError) as exc:
        plan_document_batches(segments, max_segments=60, max_chars=24_000)
    assert "duplicate source segment ids" in exc.value.message
    assert exc.value.details["duplicate_count"] == 2


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_segments": 0, "max_chars": 100},
        {"max_segments": -1, "max_chars": 100},
        {"max_segments": 10, "max_chars": 0},
        {"max_segments": 10, "max_chars": 100, "overlap": -1},
    ],
)
def test_a_nonsensical_bound_is_a_caller_bug(kwargs: dict[str, int]) -> None:
    with pytest.raises(ValueError):
        plan_document_batches(doc_segments(3), **kwargs)


# --- the merge -----------------------------------------------------------------


def ref(index: int, confidence: str = "explicit") -> dict[str, str]:
    return {
        "segment_id": make_segment_id(DOC_UUID, index),
        "confidence": confidence,
    }


def draft(
    *,
    name: str = "Spec",
    screens: list[dict[str, Any]],
    rules: list[dict[str, Any]] | None = None,
    entry: str | None = None,
    refs: list[dict[str, str]] | None = None,
) -> FlowDraft:
    return FlowDraft.model_validate(
        {
            "name": name,
            "entry_screen_id": entry,
            "screens": screens,
            "rules": rules or [],
            "source_refs": refs or [ref(0)],
        }
    )


def screen(
    screen_id: str,
    *,
    name: str,
    elements: list[dict[str, Any]] | None = None,
    actions: list[dict[str, Any]] | None = None,
    rules: list[dict[str, Any]] | None = None,
    refs: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    return {
        "screen_id": screen_id,
        "name": name,
        "elements": elements or [],
        "actions": actions or [],
        "rules": rules or [],
        "source_refs": refs or [ref(0)],
    }


def test_two_batches_describing_one_screen_merge_into_one() -> None:
    """Concatenating would produce two screens with one id, which `Flow` refuses."""
    first = draft(
        screens=[
            screen(
                "scr_cart",
                name="Cart",
                elements=[
                    {
                        "element_id": "el_qty",
                        "label": "Quantity",
                        "element_type": "field",
                        "required": True,
                        "source_refs": [ref(1)],
                    }
                ],
                actions=[
                    {
                        "action_id": "act_update",
                        "description": "Update quantity",
                        "element_id": "el_qty",
                        "source_refs": [ref(1)],
                    }
                ],
                refs=[ref(1)],
            )
        ]
    )
    second = draft(
        screens=[
            screen(
                "scr_cart",
                name="Cart",
                elements=[
                    {
                        "element_id": "el_promo",
                        "label": "Promo code",
                        "element_type": "field",
                        "source_refs": [ref(70)],
                    }
                ],
                refs=[ref(70)],
            ),
            screen("scr_pay", name="Payment", refs=[ref(71)]),
        ]
    )

    merged, conflicts = merge_document_drafts([first, second])

    assert [s.screen_id for s in merged.screens] == ["scr_cart", "scr_pay"]
    cart = merged.screens[0]
    assert [e.element_id for e in cart.elements] == ["el_qty", "el_promo"]
    assert conflicts == (), "nothing disagreed, so nothing is reported"
    # And it is a valid flow, which concatenation would not have been.
    assert len(merged.to_flow().screens) == 2


def test_a_later_batch_evidence_is_unioned_never_discarded() -> None:
    """Both citations are true: the document described the control twice."""
    common = {
        "element_id": "el_qty",
        "label": "Quantity",
        "element_type": "field",
        "source_refs": [ref(1)],
    }
    first = draft(screens=[screen("scr_cart", name="Cart", elements=[common])])
    second = draft(
        screens=[
            screen(
                "scr_cart",
                name="Cart",
                elements=[{**common, "source_refs": [ref(70)]}],
            )
        ]
    )

    merged, _ = merge_document_drafts([first, second])

    cited = [r.segment_id for r in merged.screens[0].elements[0].source_refs]
    assert cited == [ref(1)["segment_id"], ref(70)["segment_id"]]


def test_a_rule_stated_in_two_batches_keeps_both_citations() -> None:
    rule = {
        "rule_id": "r_min",
        "description": "Quantity must be at least 1.",
        "source_refs": [ref(1)],
    }
    first = draft(screens=[screen("scr_cart", name="Cart", rules=[rule])])
    second = draft(
        screens=[screen("scr_cart", name="Cart", rules=[{**rule, "source_refs": [ref(70)]}])]
    )

    merged, conflicts = merge_document_drafts([first, second])

    kept = merged.screens[0].rules
    assert len(kept) == 1, "one rule, not two under one id"
    assert [r.segment_id for r in kept[0].source_refs] == [
        ref(1)["segment_id"],
        ref(70)["segment_id"],
    ]
    assert conflicts == ()


def test_a_disagreement_is_surfaced_rather_than_silently_resolved() -> None:
    """The first batch's value stands, and the conflict reaches the caller."""
    first = draft(screens=[screen("scr_cart", name="Cart")])
    second = draft(screens=[screen("scr_cart", name="Shopping basket")])

    merged, conflicts = merge_document_drafts([first, second])

    assert merged.screens[0].name == "Cart"
    assert len(conflicts) == 1
    assert conflicts[0] == {
        "kind": "screen_name",
        "screen_id": "scr_cart",
        "kept": "Cart",
        "discarded": "Shopping basket",
    }


def test_contradictory_rule_text_under_one_id_is_reported() -> None:
    first = draft(
        screens=[
            screen(
                "scr_cart",
                name="Cart",
                rules=[
                    {
                        "rule_id": "r_min",
                        "description": "Quantity must be at least 1.",
                        "source_refs": [ref(1)],
                    }
                ],
            )
        ]
    )
    second = draft(
        screens=[
            screen(
                "scr_cart",
                name="Cart",
                rules=[
                    {
                        "rule_id": "r_min",
                        "description": "Quantity must be at least 5.",
                        "source_refs": [ref(70)],
                    }
                ],
            )
        ]
    )

    merged, conflicts = merge_document_drafts([first, second])

    kinds = {conflict["kind"] for conflict in conflicts}
    assert "rule_description" in kinds
    # Both sides' evidence survives, so review can see what each region said.
    refs = [r.segment_id for r in merged.screens[0].rules[0].source_refs]
    assert refs == [ref(1)["segment_id"], ref(70)["segment_id"]]


def test_one_rule_id_in_two_scopes_is_settled_not_duplicated() -> None:
    """`Flow` pools screen and flow rules, so one id in both would be a duplicate."""
    first = draft(
        screens=[
            screen(
                "scr_cart",
                name="Cart",
                rules=[
                    {
                        "rule_id": "r_tax",
                        "description": "Prices include tax.",
                        "source_refs": [ref(1)],
                    }
                ],
            )
        ]
    )
    second = draft(
        screens=[screen("scr_cart", name="Cart")],
        rules=[
            {
                "rule_id": "r_tax",
                "description": "Prices include tax.",
                "source_refs": [ref(70)],
            }
        ],
    )

    merged, conflicts = merge_document_drafts([first, second])

    assert [c["kind"] for c in conflicts] == ["rule_scope"]
    assert merged.rules == [], "it stayed where it was first declared"
    assert [r.rule_id for r in merged.screens[0].rules] == ["r_tax"]
    merged.to_flow()  # global rule-id uniqueness holds


def test_the_merged_draft_is_revalidated_by_the_schema() -> None:
    """The merge assembles screens with `model_copy`, which validates nothing.

    `ContractModel` leaves `revalidate_instances` at pydantic's default of
    "never", so handing `Screen` instances to `FlowDraft(...)` would not re-run
    `Screen._check_internal_references`. A merge defect could then reach the
    artifact as a screen the schema would have refused if it had been parsed.
    The merge round-trips its result to close that, and this is what pins it:
    a screen smuggled past construction is caught on the way out.
    """
    from app.schemas.flow import Action
    from app.schemas.flow import Screen as ScreenModel

    smuggled = ScreenModel.model_construct(
        screen_id="scr_cart",
        name="Cart",
        description=None,
        elements=[],
        actions=[
            Action.model_construct(
                action_id="act_pay",
                description="Pay",
                element_id="el_missing",
                outcome=None,
                source_refs=[],
            )
        ],
        rules=[],
        source_refs=[],
    )
    bad = FlowDraft.model_construct(
        name="Spec",
        description=None,
        entry_screen_id=None,
        screens=[smuggled],
        rules=[],
        source_refs=[],
    )

    with pytest.raises(ValidationError, match="does not match any element"):
        merge_document_drafts([bad])


def test_an_entry_screen_no_surviving_screen_declares_is_dropped() -> None:
    first = draft(screens=[screen("scr_cart", name="Cart")], entry="scr_elsewhere")
    merged, _ = merge_document_drafts([first])
    assert merged.entry_screen_id is None


def test_merging_is_idempotent_over_a_repeated_draft() -> None:
    """Reconciling the same batch twice must not double anything."""
    only = draft(
        screens=[
            screen(
                "scr_cart",
                name="Cart",
                elements=[
                    {
                        "element_id": "el_qty",
                        "label": "Quantity",
                        "element_type": "field",
                        "source_refs": [ref(1)],
                    }
                ],
                rules=[
                    {
                        "rule_id": "r_min",
                        "description": "At least 1.",
                        "source_refs": [ref(1)],
                    }
                ],
            )
        ]
    )

    once, _ = merge_document_drafts([only])
    twice, conflicts = merge_document_drafts([only, only])

    assert twice.model_dump() == once.model_dump()
    assert conflicts == ()


def test_merging_nothing_is_refused() -> None:
    with pytest.raises(AppError):
        merge_document_drafts([])


# --- the run, end to end -------------------------------------------------------


@pytest.fixture
def factory(db_engine: sa.Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=db_engine, expire_on_commit=False)


@pytest.fixture
def seeded(factory: sessionmaker[Session]) -> Iterator[tuple[uuid.UUID, list[Any]]]:
    """A committed project of 130 prose segments, so batching is live.

    Committed rather than rolled back because a checkpoint has to outlive the
    reconstruction's transaction, which is the property under test — the
    `db_session` fixture's rollback would destroy the thing being measured.

    Two consequences of committing, both handled here rather than left to bite:
    `source_segments.segment_id` is globally unique, so the segment ids are
    minted from a fresh document uuid per test instead of a module constant;
    and the rows are removed in dependency order afterwards, because the raw
    delete bypasses every ORM-level cascade.
    """
    from app.models import Project, Website
    from app.models.document import Document
    from app.models.document import SourceSegment as SourceSegmentRow

    segments = doc_segments(130, document_id=uuid.uuid4())
    with factory() as session:
        website = Website(name=f"doc {uuid.uuid4().hex[:8]}", base_url="https://example.test")
        project = Project(website=website, name="long document")
        session.add(project)
        session.flush()
        document = Document(
            project_id=project.id,
            filename="specification.txt",
            source_type="text",
            storage_path="inline://test/specification.txt",
            metadata_={},
        )
        session.add(document)
        session.flush()
        for segment in segments:
            session.add(
                SourceSegmentRow(
                    document_id=document.id,
                    segment_id=segment.segment_id,
                    text=segment.text,
                    source_type="text",
                    ordinal=segment.ordinal,
                    metadata_={},
                )
            )
        session.commit()
        project_id = project.id

    yield project_id, segments

    # The capture path's own teardown, reused rather than reimplemented: it
    # already knows the dependency order this schema needs, including the
    # `llm_calls` rows that block a `processing_run` and the version rows a
    # database trigger makes immutable. These tests commit on purpose, so they
    # are responsible for leaving the shared test database as they found it.
    purge_project(factory, project_id)


def batch_answers(segments: list[Any]) -> list[dict[str, Any]]:
    """One pass-1 answer per planned batch, then an empty navigation plan.

    Derived from the plan rather than hand-counted, so a changed bound is
    tracked instead of pinning a stale call sequence. Each answer cites only
    segments its own batch was sent, which is what the per-batch traceability
    check requires.
    """
    batches = plan_document_batches(segments, max_segments=60, max_chars=24_000, overlap=2)
    answers: list[dict[str, Any]] = []
    for index, batch in enumerate(batches):
        first = batch.own_segment_ids[0]
        cite = [{"segment_id": first, "confidence": "explicit"}]
        answers.append(
            {
                "name": "Specification",
                "entry_screen_id": None,
                # Every batch describes the same screen, which is the case
                # concatenation could not express.
                "screens": [
                    {
                        "screen_id": "scr_main",
                        "name": "Main",
                        "elements": [
                            {
                                "element_id": f"el_{index}",
                                "label": f"Field {index}",
                                "element_type": "field",
                                "source_refs": cite,
                            }
                        ],
                        "actions": [
                            {
                                "action_id": f"act_{index}",
                                "description": f"Step {index}",
                                "element_id": f"el_{index}",
                                "source_refs": cite,
                            }
                        ],
                        "rules": [],
                        "source_refs": cite,
                    }
                ],
                "rules": [],
                "source_refs": cite,
            }
        )
    answers.append({"navigation": []})
    return answers


def test_a_long_document_is_reconstructed_in_bounded_calls(
    factory: sessionmaker[Session], seeded: tuple[uuid.UUID, list[Any]]
) -> None:
    """The defect: 130 segments used to go into one call. Now they do not."""
    project_id, segments = seeded
    expected = plan_document_batches(segments, max_segments=60, max_chars=24_000, overlap=2)
    assert len(expected) > 1, "the fixture is long enough to batch"

    with factory() as session:
        service = FlowReconstructionService(
            provider=FakeProvider(*batch_answers(segments)),
            settings=settings_for(),
            checkpoint_store=CheckpointStore(factory),
        )
        service.reconstruct(session, project_id=project_id)

        calls = calls_of(service)

    assert [call.purpose for call in calls] == [
        *[DOCUMENT_STAGE1_PURPOSE] * len(expected),
        DOCUMENT_STAGE2_PURPOSE,
    ]
    # No call carried the whole document, which is the property under test.
    for call in calls[:-1]:
        assert call.prompt.count("[seg_") <= 60


def test_every_batch_is_checkpointed_as_it_completes(
    factory: sessionmaker[Session], seeded: tuple[uuid.UUID, list[Any]]
) -> None:
    project_id, segments = seeded
    planned = plan_document_batches(segments, max_segments=60, max_chars=24_000, overlap=2)

    with factory() as session:
        service = FlowReconstructionService(
            provider=FakeProvider(*batch_answers(segments)),
            settings=settings_for(),
            checkpoint_store=CheckpointStore(factory),
        )
        service.reconstruct(session, project_id=project_id)

    saved = CheckpointStore(factory).load_for_project(project_id)
    stage1 = [c for c in saved if c.purpose == DOCUMENT_STAGE1_PURPOSE]
    assert len(stage1) == len(planned)
    assert all(c.status is ChunkStatus.COMPLETED for c in stage1)
    assert [c.chunk_index for c in stage1] == list(range(len(planned)))
    assert [tuple(c.segment_ids) for c in stage1] == [batch.segment_ids for batch in planned]
    assert all(c.prompt_version == DOCUMENT_STAGE1_PROMPT_VERSION for c in stage1)


def test_a_failed_batch_is_recorded_and_the_completed_ones_survive(
    factory: sessionmaker[Session], seeded: tuple[uuid.UUID, list[Any]]
) -> None:
    """One failed chunk must not make the stage look complete."""
    project_id, segments = seeded
    answers = batch_answers(segments)
    # The second pass-1 call fails; the first has already completed.
    script = [answers[0], LLMError("the provider gave up")]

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
    assert details["resume_from_batch"] == 1
    assert details["batches_completed"] == 1

    saved = CheckpointStore(factory).load_for_project(project_id)
    stage1 = {c.chunk_index: c for c in saved if c.purpose == DOCUMENT_STAGE1_PURPOSE}
    assert stage1[0].status is ChunkStatus.COMPLETED
    assert stage1[1].status is ChunkStatus.FAILED, "distinguishable from never-attempted"
    assert stage1[1].output is None
    assert stage1[0].output is not None, "the completed batch outlived the failure"


def test_a_resumed_run_reuses_completed_batches(
    factory: sessionmaker[Session], seeded: tuple[uuid.UUID, list[Any]]
) -> None:
    """A successful call is never paid for twice across a process restart."""
    project_id, segments = seeded
    answers = batch_answers(segments)

    with factory() as session:
        failing = FlowReconstructionService(
            provider=FakeProvider(answers[0], LLMError("boom")),
            settings=settings_for(),
            checkpoint_store=CheckpointStore(factory),
        )
        with pytest.raises(LLMError):
            failing.reconstruct(session, project_id=project_id)

    # A fresh store on a fresh session factory: a restarted process, not a
    # retry inside the one that failed.
    restarted = CheckpointStore(sessionmaker(bind=factory.kw["bind"], expire_on_commit=False))
    with factory() as session:
        service = FlowReconstructionService(
            # Only the batches that had NOT completed are scripted. If the run
            # asked for batch 0 again it would take the wrong answer and fail.
            provider=FakeProvider(*answers[1:]),
            settings=settings_for(),
            checkpoint_store=restarted,
        )
        service.reconstruct(session, project_id=project_id)
        purposes = [call.purpose for call in calls_of(service)]

    planned = plan_document_batches(segments, max_segments=60, max_chars=24_000, overlap=2)
    assert purposes.count(DOCUMENT_STAGE1_PURPOSE) == len(planned) - 1
    assert purposes[-1] == DOCUMENT_STAGE2_PURPOSE


def test_changed_segments_invalidate_a_stale_checkpoint(
    factory: sessionmaker[Session], seeded: tuple[uuid.UUID, list[Any]]
) -> None:
    """Reuse is gated on the evidence, so a re-ingested document is re-asked."""
    project_id, segments = seeded
    store = CheckpointStore(factory)
    planned = plan_document_batches(segments, max_segments=60, max_chars=24_000, overlap=2)

    with factory() as session:
        service = FlowReconstructionService(
            provider=FakeProvider(*batch_answers(segments)),
            settings=settings_for(),
            checkpoint_store=store,
        )
        service.reconstruct(session, project_id=project_id)

    saved = {
        c.chunk_index: c
        for c in store.load_for_project(project_id)
        if c.purpose == DOCUMENT_STAGE1_PURPOSE
    }
    mine = fingerprint_inputs(planned[0].segments)
    # The same batch index, a different batch: not reusable.
    assert not saved[0].reusable_for(
        fingerprint=fingerprint_inputs(planned[1].segments),
        prompt_version=DOCUMENT_STAGE1_PROMPT_VERSION,
    )
    # A changed prompt is refused too, and the planner version is pinned.
    assert not saved[0].reusable_for(
        fingerprint=mine,
        prompt_version=DOCUMENT_STAGE1_PROMPT_VERSION + 1,
    )
    # And the gap this closed: the same ids with edited text.
    assert not saved[0].reusable_for(
        fingerprint=fingerprint_inputs(
            [s.model_copy(update={"text": "rewritten"}) for s in planned[0].segments]
        ),
        prompt_version=DOCUMENT_STAGE1_PROMPT_VERSION,
    )
    assert saved[0].reusable_for(fingerprint=mine, prompt_version=DOCUMENT_STAGE1_PROMPT_VERSION)


def test_the_run_summary_reports_coverage_and_conflicts(
    factory: sessionmaker[Session], seeded: tuple[uuid.UUID, list[Any]]
) -> None:
    project_id, segments = seeded
    planned = plan_document_batches(segments, max_segments=60, max_chars=24_000, overlap=2)

    with factory() as session:
        service = FlowReconstructionService(
            provider=FakeProvider(*batch_answers(segments)),
            settings=settings_for(),
            checkpoint_store=CheckpointStore(factory),
        )
        service.reconstruct(session, project_id=project_id)
        # The summary is written on the reconstruction's own session, which
        # `app.api.v1.flow` commits on success. Committing here is what makes
        # this test the production lifecycle rather than half of it.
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
        summary = (run.input_summary or {}).get("document_batching")

    assert summary is not None
    assert summary["batch_count"] == len(planned)
    assert summary["segments_planned"] == len(segments)
    assert summary["max_batch_segments"] <= 60
    assert summary["merge_conflicts"] == []


def test_a_batched_document_that_describes_nothing_is_refused(
    factory: sessionmaker[Session], seeded: tuple[uuid.UUID, list[Any]]
) -> None:
    """The floor is checked on the union, and never satisfied by invention."""
    project_id, segments = seeded
    answers = batch_answers(segments)
    skeletons = []
    for answer in answers[:-1]:
        bare = {**answer}
        bare["screens"] = [{**bare["screens"][0], "elements": [], "actions": []}]
        skeletons.append(bare)

    with factory() as session:
        service = FlowReconstructionService(
            provider=FakeProvider(*skeletons, answers[-1]),
            settings=settings_for(),
            checkpoint_store=CheckpointStore(factory),
        )
        with pytest.raises(LLMError) as exc:
            service.reconstruct(session, project_id=project_id)

    assert "describes no elements or actions" in exc.value.message
    assert exc.value.details["batch_count"] == len(skeletons)


# --- short-input compatibility -------------------------------------------------


def test_a_document_at_the_bound_is_still_one_call(factory: sessionmaker[Session]) -> None:
    """At or below the bound nothing changed, which the PDF regressions need."""
    segments = doc_segments(60)
    assert len(plan_document_batches(segments, max_segments=60, max_chars=24_000)) == 1
    # And the service takes the single-call branch, which is what the existing
    # 32-segment PDF tests in tests/test_flow_document_path.py pin.
    settings = settings_for()
    assert settings.flow_document_batch_max_segments == 60
    assert len(segments) <= settings.flow_document_batch_max_segments
