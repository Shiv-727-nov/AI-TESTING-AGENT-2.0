"""Bounded screen batching and the coverage ledger (F2, batch 1).

Pure: no provider, no browser, no database. Every fixture is synthetic and
generic — screens, controls, verbs and counts only. Nothing keys on a real
application, a URL pattern, a page name or a workflow.

What these pin:

* **totality** — every screen lands in exactly one batch and every recorded
  segment lands in exactly one screen's set, at any capture size;
* **boundedness in all three dimensions** — a batch is closed by whichever of
  the segment bound, the char bound and the element bound the next screen would
  breach, so none of a capture of many tiny screens, one of few enormous
  screens, or one of few but densely populated screens escapes;
* **a screen is never split**, and an oversized screen becomes its own batch
  rather than making a batch unbounded;
* **a group is never split** when an oversized screen's stage-1b call is divided;
* **order** — screens keep their recorded order, so chronology survives;
* **determinism** — the same capture and bounds always plan the same batches,
  which is what makes a batch index a safe checkpoint identity.
"""

import pytest

from app.flow.batching import (
    DEFAULT_BATCH_MAX_ELEMENTS,
    DEFAULT_BATCH_MAX_SEGMENTS,
    CoverageLedger,
    plan_group_batches,
    plan_screen_batches,
)
from app.flow.completeness import SourceEvidence
from tests.test_flow_evidence_aggregation import Walk


def walk_of(screens: int, controls: int = 2, repeats: int = 2) -> Walk:
    """A generic capture: `screens` screens, each used the same way."""
    walk = Walk()
    roles = ["button", "textbox", "link", "checkbox"]
    for index in range(screens):
        path = f"/s{index}"
        walk.screen(path, [(roles[j % len(roles)], f"c{j}") for j in range(controls)])
        for j in range(controls):
            role = roles[j % len(roles)]
            verb = "fill" if role == "textbox" else "check" if role == "checkbox" else "click"
            walk.act(path, verb, role, f"c{j}", times=repeats)
        if index:
            walk.nav(f"/s{index - 1}", path, None)
    return walk


def plan(walk: Walk, **kwargs: int) -> list:
    return plan_screen_batches(walk.evidence(), walk.segments(), **kwargs)


# --- totality ------------------------------------------------------------------


@pytest.mark.parametrize("screens", [1, 2, 7, 40, 120])
def test_every_screen_lands_in_exactly_one_batch(screens: int) -> None:
    walk = walk_of(screens)
    batches = plan(walk)
    placed = [key for batch in batches for key in batch.screen_keys]

    assert sorted(placed) == sorted(walk.evidence().screens)
    assert len(placed) == len(set(placed)), "no screen is planned twice"


@pytest.mark.parametrize("screens", [1, 7, 40, 120])
def test_every_recorded_segment_lands_in_exactly_one_batch(screens: int) -> None:
    walk = walk_of(screens)
    evidence = walk.evidence()
    batches = plan(walk)
    placed = [s for batch in batches for s in batch.segment_ids]

    assert len(placed) == len(set(placed)), "no segment is planned twice"
    recorded = set(evidence.observed)
    assert set(placed) == recorded, "every observed segment is planned, and only those"


def test_a_capture_with_no_screens_plans_nothing() -> None:
    assert plan_screen_batches(SourceEvidence(), []) == []


# --- boundedness ---------------------------------------------------------------


def test_no_batch_exceeds_the_segment_bound() -> None:
    walk = walk_of(60)
    for batch in plan(walk, max_segments=20, max_chars=10**9):
        if not batch.oversized:
            assert batch.segment_count <= 20, batch.index


#: Every bound at once, for a test whose premise is "nothing bounds this".
UNBOUNDED = {"max_segments": 10**6, "max_chars": 10**9, "max_elements": 10**6}


def test_the_char_bound_closes_a_batch_the_segment_bound_would_not() -> None:
    """Different failures, so each bound has to bite independently."""
    walk = walk_of(40)
    loose = plan(walk, **UNBOUNDED)
    tight = plan(walk, **{**UNBOUNDED, "max_chars": 2_000})

    assert len(loose) == 1, "nothing bounds it"
    assert len(tight) > 1, "the char bound alone split it"


def test_the_segment_bound_closes_a_batch_the_char_bound_would_not() -> None:
    walk = walk_of(40)
    loose = plan(walk, **UNBOUNDED)
    tight = plan(walk, **{**UNBOUNDED, "max_segments": 8})

    assert len(loose) == 1
    assert len(tight) > 1


def test_the_element_bound_closes_a_batch_the_other_two_would_not() -> None:
    """The third dimension, and the one a real capture was refused on.

    Four screens of twenty controls each: a trivial catalogue by segment count
    and by characters, and eighty elements for stage 1 to write. The first two
    bounds cannot see that, which is exactly how a 108-segment capture came to
    be asked for 384 fully-cited elements in one call.
    """
    walk = Walk()
    for index in range(4):
        path = f"/dense{index}"
        walk.screen(path, [("button", f"b{j}") for j in range(20)])
        walk.act(path, "click", "button", "b0")

    loose = plan(walk, **UNBOUNDED)
    tight = plan(walk, **{**UNBOUNDED, "max_elements": 20})

    assert len(loose) == 1, "neither the segment nor the char bound bites"
    assert len(tight) == 4, "the element bound alone split it, one screen each"
    assert [batch.element_demand for batch in tight] == [20, 20, 20, 20]


def test_no_batch_exceeds_the_element_bound_unless_one_screen_does() -> None:
    """A screen is never split, so only a single dense screen may exceed it."""
    walk = Walk()
    walk.screen("/huge", [("button", f"b{j}") for j in range(70)])
    walk.act("/huge", "click", "button", "b0")
    for index in range(6):
        path = f"/s{index}"
        walk.screen(path, [("button", f"c{j}") for j in range(9)])
        walk.act(path, "click", "button", "c0")

    batches = plan(walk, max_segments=10**6, max_chars=10**9, max_elements=30)

    for batch in batches:
        assert batch.element_demand <= 30 or batch.oversized, batch.index
    oversized = [batch for batch in batches if batch.oversized]
    assert [batch.screen_keys for batch in oversized] == [("huge",)]
    assert oversized[0].element_demand == 70, "answered whole, and marked as such"


def test_the_element_demand_a_batch_reports_is_its_screens_control_count() -> None:
    walk = walk_of(6, controls=4)
    evidence = walk.evidence()
    recorded = {key: count for key, count, _ in evidence.screen_requirements()}
    batches = plan(walk, max_segments=10**6, max_chars=10**9, max_elements=8)

    for batch in batches:
        assert batch.element_demand == sum(recorded[key] for key in batch.screen_keys)
    assert sum(batch.element_demand for batch in batches) == sum(recorded.values())


def test_the_default_element_bound_leaves_an_ordinary_capture_whole() -> None:
    """The bound is a working batch size, not a new refusal for normal input."""
    walk = walk_of(8, controls=4)
    assert sum(count for _, count, _ in walk.evidence().screen_requirements()) <= (
        DEFAULT_BATCH_MAX_ELEMENTS
    )

    assert len(plan(walk, max_segments=10**6, max_chars=10**9)) == 1


@pytest.mark.parametrize("bad", [0, -1])
def test_a_non_positive_bound_is_a_caller_bug(bad: int) -> None:
    walk = walk_of(2)
    with pytest.raises(ValueError):
        plan(walk, max_segments=bad)
    with pytest.raises(ValueError):
        plan(walk, max_chars=bad)
    with pytest.raises(ValueError):
        plan(walk, max_elements=bad)


# --- a screen is never split ---------------------------------------------------


def test_a_screen_is_never_split_across_batches() -> None:
    walk = walk_of(30, controls=3, repeats=3)
    evidence = walk.evidence()
    batches = plan(walk, max_segments=15, max_chars=10**9)
    owner = {segment_id: key for key, ids in evidence.screens.items() for segment_id in ids}
    owner.update(evidence.interactions)

    for batch in batches:
        keys = {owner[s] for s in batch.segment_ids if s in owner}
        assert keys <= set(batch.screen_keys), batch.index


def test_an_oversized_screen_becomes_its_own_batch() -> None:
    """One screen bigger than a whole batch cannot share one."""
    walk = Walk().screen("/big", [("button", "Go")])
    walk.act("/big", "click", "button", "Go", times=200)
    walk.nav("/big", "/small", None)
    walk.screen("/small", [("button", "Ok")])
    walk.act("/small", "click", "button", "Ok")

    batches = plan(walk, max_segments=30, max_chars=10**9)
    oversized = [b for b in batches if b.oversized]

    assert len(oversized) == 1
    assert oversized[0].screen_keys == ("big",)
    assert oversized[0].segment_count > 30, "it is over the bound, and marked as such"


def test_an_oversized_screen_does_not_disturb_its_neighbours() -> None:
    walk = Walk().screen("/a", [("button", "A")]).act("/a", "click", "button", "A")
    walk.screen("/big", [("button", "B")]).act("/big", "click", "button", "B", times=100)
    walk.screen("/c", [("button", "C")]).act("/c", "click", "button", "C")

    batches = plan(walk, max_segments=20, max_chars=10**9)
    keys = [b.screen_keys for b in batches]

    assert ("big",) in keys
    assert any("a" in k for k in keys) and any("c" in k for k in keys)
    assert sum(1 for b in batches if b.oversized) == 1


def test_a_small_capture_is_one_batch() -> None:
    """The common case must not become several calls for no reason."""
    walk = walk_of(3)
    batches = plan(walk)

    assert len(batches) == 1
    assert not batches[0].oversized
    assert batches[0].segment_count <= DEFAULT_BATCH_MAX_SEGMENTS


# --- order, neighbours, determinism --------------------------------------------


def test_screens_keep_their_recorded_order() -> None:
    walk = walk_of(25)
    recorded = list(walk.evidence().screens)
    planned = [
        key for batch in plan(walk, max_segments=12, max_chars=10**9) for key in batch.screen_keys
    ]

    assert planned == recorded, "chronology survives batching"


def test_batch_indexes_are_contiguous_from_zero() -> None:
    batches = plan(walk_of(40), max_segments=12, max_chars=10**9)
    assert [b.index for b in batches] == list(range(len(batches)))


def test_a_batch_names_the_boundary_screens_either_side() -> None:
    """Identity only - what a transition leaving the batch needs to name."""
    batches = plan(walk_of(30), max_segments=12, max_chars=10**9)
    assert len(batches) >= 3

    first, middle, last = batches[0], batches[1], batches[-1]
    assert first.neighbour_keys == (batches[1].screen_keys[0],)
    assert batches[0].screen_keys[-1] in middle.neighbour_keys
    assert batches[2].screen_keys[0] in middle.neighbour_keys
    assert last.neighbour_keys == (batches[-2].screen_keys[-1],)


def test_a_neighbour_is_named_but_its_segments_are_not_resent() -> None:
    batches = plan(walk_of(30), max_segments=12, max_chars=10**9)
    evidence = walk_of(30).evidence()

    for batch in batches:
        for key in batch.neighbour_keys:
            assert key not in batch.screen_keys
            # None of the neighbour's own segments are in this batch.
            assert not (set(evidence.screens.get(key, ())) & set(batch.segment_ids))


def test_planning_is_deterministic() -> None:
    walk = walk_of(40)
    first = plan(walk, max_segments=12, max_chars=10**9)
    second = plan(walk, max_segments=12, max_chars=10**9)

    assert first == second


def test_planning_does_not_branch_on_scale() -> None:
    """A big capture is planned by the same rule as a small one."""
    small = plan(walk_of(4), max_segments=10, max_chars=10**9)
    large = plan(walk_of(400), max_segments=10, max_chars=10**9)

    assert all(b.segment_count <= 10 or b.oversized for b in small + large)
    assert [b.index for b in large] == list(range(len(large)))


# --- group batching for an oversized screen ------------------------------------


def oversized_screen() -> Walk:
    walk = Walk().screen("/big", [("button", "A"), ("button", "B"), ("textbox", "C")])
    walk.act("/big", "click", "button", "A", times=80)
    walk.act("/big", "click", "button", "B", times=60)
    walk.act("/big", "fill", "textbox", "C", times=40)
    return walk


def test_group_batches_never_split_a_group() -> None:
    walk = oversized_screen()
    evidence = walk.evidence()
    texts = {s.segment_id: len(s.text) for s in walk.segments()}
    batches = plan_group_batches(
        "big", evidence.interaction_groups, texts, max_segments=100, max_chars=10**9
    )

    for batch in batches:
        for group in batch.groups:
            assert set(group.segment_ids) <= set(batch.segment_ids), group.target_name


def test_every_group_and_segment_appears_in_exactly_one_group_batch() -> None:
    walk = oversized_screen()
    evidence = walk.evidence()
    texts = {s.segment_id: len(s.text) for s in walk.segments()}
    batches = plan_group_batches(
        "big", evidence.interaction_groups, texts, max_segments=100, max_chars=10**9
    )

    placed_groups = [g for b in batches for g in b.groups]
    placed_ids = [s for b in batches for s in b.segment_ids]
    assert len(placed_groups) == len(evidence.interaction_groups)
    assert len(placed_ids) == len(set(placed_ids))
    assert set(placed_ids) == set(evidence.interactions)


def test_a_group_larger_than_the_bound_still_gets_its_own_batch() -> None:
    """The smallest indivisible unit there is; the alternative is unbounded."""
    walk = Walk().screen("/big", [("button", "A")])
    walk.act("/big", "click", "button", "A", times=300)
    evidence = walk.evidence()
    texts = {s.segment_id: len(s.text) for s in walk.segments()}

    batches = plan_group_batches(
        "big", evidence.interaction_groups, texts, max_segments=50, max_chars=10**9
    )
    assert len(batches) == 1
    assert batches[0].segment_count == 300, "reported, not silently trimmed"


def test_group_batches_respect_the_char_bound_too() -> None:
    walk = oversized_screen()
    evidence = walk.evidence()
    texts = {s.segment_id: len(s.text) for s in walk.segments()}

    loose = plan_group_batches(
        "big", evidence.interaction_groups, texts, max_segments=10**6, max_chars=10**9
    )
    tight = plan_group_batches(
        "big", evidence.interaction_groups, texts, max_segments=10**6, max_chars=3_000
    )
    assert len(loose) == 1
    assert len(tight) > 1


def test_group_batch_indexes_are_contiguous() -> None:
    walk = oversized_screen()
    texts = {s.segment_id: len(s.text) for s in walk.segments()}
    batches = plan_group_batches(
        "big", walk.evidence().interaction_groups, texts, max_segments=100, max_chars=10**9
    )
    assert [b.index for b in batches] == list(range(len(batches)))


@pytest.mark.parametrize("bad", [0, -1])
def test_a_non_positive_group_bound_is_a_caller_bug(bad: int) -> None:
    with pytest.raises(ValueError):
        plan_group_batches("k", (), {}, max_segments=bad)
    with pytest.raises(ValueError):
        plan_group_batches("k", (), {}, max_chars=bad)


# --- the coverage ledger -------------------------------------------------------


def test_the_ledger_maps_every_planned_segment_to_its_batch() -> None:
    walk = walk_of(20)
    batches = plan(walk, max_segments=12, max_chars=10**9)
    ledger = CoverageLedger.from_batches(batches)

    assert ledger.planned() == frozenset(walk.evidence().observed)
    for batch in batches:
        for segment_id in batch.segment_ids:
            assert batch.index in ledger.batches[segment_id]


def test_the_ledger_reports_a_segment_no_batch_covers() -> None:
    """Caught before any provider call, which is the point of planning first."""
    walk = walk_of(5)
    ledger = CoverageLedger.from_batches(plan(walk))

    assert ledger.unplanned(walk.evidence().observed) == ()
    assert ledger.unplanned([*walk.evidence().observed, "seg_000000_9999"]) == ("seg_000000_9999",)


def test_the_ledger_reports_a_segment_no_claim_cites() -> None:
    walk = walk_of(4)
    evidence = walk.evidence()
    ledger = CoverageLedger.from_batches(plan(walk))
    expected = sorted(evidence.interactions)

    assert ledger.uncited(expected) == tuple(expected), "nothing cited yet"
    for segment_id in expected:
        ledger.record_claim(segment_id, "action-1")
    assert ledger.uncited(expected) == ()


def test_recording_a_claim_twice_is_idempotent() -> None:
    ledger = CoverageLedger()
    ledger.record_claim("seg_a_0001", "action-1")
    ledger.record_claim("seg_a_0001", "action-1")
    ledger.record_claim("seg_a_0001", "action-2")

    assert ledger.claims["seg_a_0001"] == ("action-1", "action-2")


def test_the_ledger_summary_carries_counts_not_ids() -> None:
    """Stored diagnostics state that coverage was complete, not every ID."""
    walk = walk_of(10)
    ledger = CoverageLedger.from_batches(plan(walk, max_segments=12, max_chars=10**9))
    summary = ledger.to_summary()

    assert summary["segments_planned"] == len(walk.evidence().observed)
    assert summary["batch_count"] >= 1
    assert not any("seg_" in str(value) for value in summary.values())


# --- scale ---------------------------------------------------------------------


def test_a_capture_well_over_the_segment_cap_plans_cleanly() -> None:
    """1,200 observations: every batch bounded, nothing lost, order kept."""
    walk = walk_of(200, controls=2, repeats=2)
    evidence = walk.evidence()
    assert len(walk.segments()) > 400, "this is the case the old path refused"

    batches = plan(walk)
    placed = [s for b in batches for s in b.segment_ids]

    assert set(placed) == set(evidence.observed)
    assert len(placed) == len(set(placed))
    assert all(b.segment_count <= DEFAULT_BATCH_MAX_SEGMENTS for b in batches if not b.oversized)
    assert [key for b in batches for key in b.screen_keys] == list(evidence.screens)
    assert max(b.segment_count for b in batches) <= max(
        DEFAULT_BATCH_MAX_SEGMENTS,
        max(len(ids) for ids in evidence.screens.values()),
    ) or any(b.oversized for b in batches)
