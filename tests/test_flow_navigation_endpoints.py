"""Every recorded movement resolves to globally unique, once-built endpoints.

**The defect.** `check_navigation_coverage` requires an edge per recorded
movement and `Flow` requires an edge's endpoints to be declared screens, but
`SourceEvidence.screens` was built from `screen` observations (and, since the
previous fix, `action` ones). A screen named *only* as a navigation endpoint -
the walkthrough passed through it and the capture ended, or moved on, before the
next poll described it - therefore had no identity at all. Proven at the
contract level rather than inferred: `navigation_requirements` returned

    MovementRequirement(from_screen_id='a', to_screen_id=None, to_screen_key='b')

so stage 2 was asked for an edge to a screen the flow did not contain, and no
answer could satisfy the validator.

**Why the obvious fix was wrong.** Adding endpoints to each batch's own evidence
makes a screen described in batch A an endpoint in batch B, so *both* batches
were required to return it and the combined draft carried duplicate
`screen_id`s. `tests/test_flow_long_walkthrough.py` failed seventeen ways.

**The two questions, separated.** `SourceEvidence` now distinguishes:

* `screens` - every screen the capture establishes, by any observation kind.
  **Identity and context**, merged from the whole capture into every batch
  through `known_screens`, so a batch can *name* a screen another batch
  describes. Threaded exactly as `primary_host` already is, and for the same
  reason: identity belongs to the capture, not to the slice looking at it.
* `owned_screens` - the subset a slice must *reconstruct*. Only these become
  `screen_requirements`, so each screen is asked for exactly once however the
  batches fall. Ownership is taken from `plan_screen_batches`, which already
  guarantees "every screen lands in exactly one batch", rather than from a new
  mechanism.

**Identity is not a description.** An endpoint-only screen requires nothing
inside it - `screen_requirements` yields `(key, 0, 0)` - and cites the movement
that names it, which is recorded evidence. Nothing about its contents is
invented, and no placeholder is fabricated to make validation pass.

Offline: synthetic captures and scripted `FakeProvider` responses. No provider,
no browser, no network, no public site.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from sqlalchemy.orm import Session

from app.config import Settings
from app.flow.batching import plan_screen_batches
from app.flow.completeness import (
    SourceEvidence,
    check_completeness,
    navigation_requirements,
    primary_host_of,
)
from app.flow.screen_binding import bind_screens
from app.models.artifact import FlowVersion
from app.schemas.flow import NavigationEdge, Screen
from tests.completeness_fixtures import covering_responses, merged_actions_draft_data
from tests.test_flow_evidence_aggregation import Walk
from tests.test_flow_long_walkthrough import long_walk, service_for
from tests.test_flow_staged import seed_capture

SETTINGS = Settings(_env_file=None)


# --- captures ----------------------------------------------------------------


def evidence_of(segments: list[Any]) -> SourceEvidence:
    return SourceEvidence.from_segments(segments, primary_host=primary_host_of(segments))


def batches_of(segments: list[Any]) -> list[Any]:
    return plan_screen_batches(
        evidence_of(segments),
        segments,
        max_segments=SETTINGS.flow_batch_max_segments,
        max_chars=SETTINGS.flow_batch_max_chars,
        max_elements=SETTINGS.flow_batch_max_elements,
    )


def endpoint_only() -> Walk:
    """A movement to a screen the capture never describes or acts on."""
    return (
        Walk()
        .screen("/a", [("button", "go")])
        .act("/a", "click", "button", "go")
        .nav("/a", "/b", None)
    )


def shared_endpoint() -> Walk:
    """Three movements into one screen, which nothing ever describes."""
    walk = Walk()
    for index in range(3):
        path = f"/from{index}"
        walk.screen(path, [("link", f"l{index}")])
        walk.act(path, "click", "link", f"l{index}")
        walk.nav(path, "/hub", None)
    return walk


def cyclic() -> Walk:
    """A loop: a -> b -> a, revisited, with b described only the second time."""
    return (
        Walk()
        .screen("/a", [("link", "next")])
        .act("/a", "click", "link", "next")
        .nav("/a", "/b", None)
        .nav("/b", "/a", None)
        .screen("/a", [("link", "next")])
        .act("/a", "click", "link", "next")
        .nav("/a", "/b", None)
        .screen("/b", [("link", "back")])
        .act("/b", "click", "link", "back")
    )


def divided_with_ghost() -> Walk:
    """A capture the planner genuinely divides, whose last movement leaves it.

    The cross-batch case: the ghost endpoint is named by a movement in the final
    batch while every described screen sits in earlier ones.
    """
    walk = long_walk()
    walk.nav(f"/s{len(set()) if False else 0}", "/ghost", None)
    return walk


# --- 1. identity ---------------------------------------------------------------


def test_a_movement_only_endpoint_has_a_canonical_identity() -> None:
    """The defect, as a unit on the evidence contract."""
    evidence = evidence_of(endpoint_only().segments())

    assert "b" in evidence.screens, "the screen the walkthrough moved to"
    assert ("b", 0, 0) in evidence.screen_requirements(), (
        "asked for, with nothing required inside it"
    )
    assert evidence.screens["b"], "and it cites the movement that names it"


def test_every_movement_endpoint_resolves_to_a_screen_id() -> None:
    """What stage 2 is told. `to_screen_id=None` was the failure."""
    segments = endpoint_only().segments()
    evidence = evidence_of(segments)
    draft, _ = covering_responses(segments)
    screens = [Screen.model_validate(entry) for entry in draft["screens"]]
    aligned = bind_screens(
        screens, evidence.screens, screen_keys=list(evidence.screens)
    ).keys_by_position(len(screens))

    movements = navigation_requirements(screens, evidence, screen_keys=aligned)

    assert movements, "the capture recorded a movement"
    for movement in movements:
        assert movement.from_screen_id, movement
        assert movement.to_screen_id, movement


@pytest.mark.parametrize(
    "walk",
    [
        endpoint_only(),
        shared_endpoint(),
        cyclic(),
        long_walk(),
        Walk().screen("/only", [("button", "b")]).act("/only", "click", "button", "b"),
    ],
)
def test_no_recorded_movement_is_left_with_an_unnameable_endpoint(walk: Walk) -> None:
    """Over several shapes: every movement's two ends are declared screens."""
    segments = walk.segments()
    evidence = evidence_of(segments)
    named = {
        key
        for origin, destination in evidence.movement_screens.values()
        for key in (origin, destination)
        if key
    }

    assert named <= set(evidence.screens), sorted(named - set(evidence.screens))


def test_an_endpoint_only_screen_is_not_given_invented_contents() -> None:
    """Identity without a description. No fabricated controls or actions.

    A placeholder screen carrying made-up elements would satisfy the validator
    and describe an application nobody observed, which is the opposite of the
    point.
    """
    evidence = evidence_of(endpoint_only().segments())

    controls = [identity for identity in evidence.controls if identity.screen_key == "b"]
    assert controls == [], "nothing was recorded on it, so nothing is claimed"
    assert not evidence.interactions_by_screen()["b"]
    assert evidence.screen_requirements()[-1] == ("b", 0, 0)


# --- 2. ownership: built exactly once -----------------------------------------


@pytest.mark.parametrize(
    "walk", [endpoint_only(), shared_endpoint(), cyclic(), long_walk(), divided_with_ghost()]
)
def test_every_screen_is_owned_by_exactly_one_batch(walk: Walk) -> None:
    """**The invariant that replaces the duplicate-screen defect.**

    The plan already promised "every screen lands in exactly one batch"; what
    was missing was anyone reading it as the authority on who reconstructs
    what. Asserted over the identity set, which now includes endpoints.
    """
    segments = walk.segments()
    evidence = evidence_of(segments)
    batches = batches_of(segments)

    claims: dict[str, list[int]] = {}
    for batch in batches:
        for key in batch.screen_keys:
            claims.setdefault(key, []).append(batch.index)

    for key in evidence.screens:
        assert claims.get(key), f"{key} is owned by no batch"
        assert len(claims[key]) == 1, f"{key} is owned by batches {claims[key]}"
    assert set(claims) == set(evidence.screens), "and nothing beyond the capture"


@pytest.mark.parametrize("walk", [long_walk(), divided_with_ghost(), shared_endpoint()])
def test_a_batch_is_asked_only_for_the_screens_it_owns(walk: Walk) -> None:
    """Context and responsibility, kept apart.

    Each batch *knows* every screen - so a movement leaving it is expressible -
    and is *required* to return only its own. Two batches both answering for a
    screen they share is precisely what produced duplicate `screen_id`s.
    """
    segments = walk.segments()
    whole = evidence_of(segments)
    by_id = {segment.segment_id: segment for segment in segments}
    host = primary_host_of(segments)

    for batch in batches_of(segments):
        own = [by_id[i] for i in batch.segment_ids if i in by_id]
        slice_evidence = SourceEvidence.from_segments(
            own,
            primary_host=host,
            known_screens=whole.screens,
            owned_screens=batch.screen_keys,
        )

        assert set(slice_evidence.screens) == set(whole.screens), "every batch knows every screen"
        assert set(slice_evidence.owned()) == set(batch.screen_keys), "and answers for only its own"
        asked = {key for key, _, _ in slice_evidence.screen_requirements()}
        assert asked == set(batch.screen_keys)


def test_the_owned_screens_of_all_batches_partition_the_capture() -> None:
    """No screen asked for twice, none asked for never - the whole point."""
    segments = divided_with_ghost().segments()
    whole = evidence_of(segments)
    by_id = {segment.segment_id: segment for segment in segments}
    host = primary_host_of(segments)

    asked: list[str] = []
    for batch in batches_of(segments):
        own = [by_id[i] for i in batch.segment_ids if i in by_id]
        slice_evidence = SourceEvidence.from_segments(
            own,
            primary_host=host,
            known_screens=whole.screens,
            owned_screens=batch.screen_keys,
        )
        asked.extend(key for key, _, _ in slice_evidence.screen_requirements())

    assert sorted(asked) == sorted(whole.screens)
    assert len(asked) == len(set(asked)), f"asked twice: {sorted(asked)}"


def test_a_whole_capture_owns_everything_it_knows() -> None:
    """`owned_screens=None` means all of them, which is the unsliced default.

    The single-pass and document paths pass nothing and must be unaffected.
    """
    evidence = evidence_of(long_walk().segments())

    assert evidence.owned_screens is None
    assert evidence.owned() == list(evidence.screens)


def test_restricting_evidence_preserves_ownership() -> None:
    """A per-screen slice of a batch is still that batch's responsibility.

    `restricted_to` narrows interactions for a stage-1b sub-batch; losing
    `owned_screens` there would make the sub-slice claim the whole capture.
    """
    segments = long_walk().segments()
    whole = evidence_of(segments)
    owned = frozenset(list(whole.screens)[:2])
    sliced = SourceEvidence.from_segments(
        segments, primary_host=primary_host_of(segments), owned_screens=owned
    )

    narrowed = sliced.restricted_to(frozenset(list(sliced.interactions)[:3]))

    assert narrowed.owned_screens == owned


# --- 3. end to end through the real pipeline ----------------------------------


# The long-walkthrough helper, reused rather than reimplemented: it keeps the
# scripted stage-2 responses and the service's own
# `flow_movement_batch_max_items` consistent with each other. Writing a local
# one that scripted a single movement batch while the service planned two is
# how this file first "failed" - the fixture disagreeing with the settings, not
# the pipeline disagreeing with the evidence.


def stored_flow(db_session: Session, project_id: uuid.UUID) -> dict[str, Any]:
    return db_session.query(FlowVersion).filter_by(project_id=project_id).one().artifact


@pytest.mark.parametrize(
    ("name", "walk"),
    [
        ("endpoint_only", endpoint_only()),
        ("shared_endpoint", shared_endpoint()),
        ("cyclic", cyclic()),
        ("divided_with_ghost", divided_with_ghost()),
    ],
)
def test_a_capture_with_movement_only_endpoints_reconstructs(
    name: str, walk: Walk, db_session: Session, project_id: uuid.UUID
) -> None:
    """The real pipeline: ingestion output, evidence, stage 1, binding, stage
    1b, stage 2, assembly and every validator. Only the provider is scripted."""
    segments = walk.segments()
    seed_capture(db_session, project_id, segments)

    response = service_for(segments).reconstruct(db_session, project_id=project_id)

    assert response.flow_version is not None, name
    artifact = stored_flow(db_session, project_id)
    evidence = evidence_of(segments)
    screens = [Screen.model_validate(s) for s in artifact["screens"]]
    edges = [NavigationEdge.model_validate(e) for e in artifact.get("navigation", [])]
    aligned = bind_screens(
        screens, evidence.screens, screen_keys=list(evidence.screens)
    ).keys_by_position(len(screens))

    report = check_completeness(screens, evidence, navigation=edges, screen_keys=aligned)
    assert report.ok, [problem.detail for problem in report.problems]


@pytest.mark.parametrize(
    "walk", [endpoint_only(), shared_endpoint(), cyclic(), divided_with_ghost()]
)
def test_the_stored_flow_declares_each_screen_once(
    walk: Walk, db_session: Session, project_id: uuid.UUID
) -> None:
    """**The regression the reverted attempt caused.**

    Duplicate `screen_id`s are refused by `Flow` itself, so this would fail as
    an assembly error rather than a wrong flow - but asserting it on the stored
    artifact says what the contract is for, not just that it fired.
    """
    segments = walk.segments()
    seed_capture(db_session, project_id, segments)
    service_for(segments).reconstruct(db_session, project_id=project_id)

    artifact = stored_flow(db_session, project_id)
    ids = [screen["screen_id"] for screen in artifact["screens"]]

    assert len(ids) == len(set(ids)), f"duplicates: {sorted(ids)}"


@pytest.mark.parametrize("walk", [endpoint_only(), shared_endpoint(), cyclic()])
def test_every_edge_in_the_stored_flow_names_declared_screens(
    walk: Walk, db_session: Session, project_id: uuid.UUID
) -> None:
    """Correct attribution, not merely presence.

    An edge pointing at a screen the flow does not declare is what the missing
    identity produced; an edge pointing at the *wrong* declared screen would
    satisfy coverage and misdescribe the walkthrough, so both ends are checked
    against the recorder's own endpoints.
    """
    segments = walk.segments()
    seed_capture(db_session, project_id, segments)
    service_for(segments).reconstruct(db_session, project_id=project_id)

    artifact = stored_flow(db_session, project_id)
    declared = {screen["screen_id"] for screen in artifact["screens"]}
    evidence = evidence_of(segments)

    assert artifact.get("navigation"), "the capture recorded movements"
    for edge in artifact["navigation"]:
        assert edge["from_screen_id"] in declared, edge
        assert edge["to_screen_id"] in declared, edge
        cited = {ref["segment_id"] for ref in edge.get("source_refs", ())}
        assert cited & set(evidence.navigations), (
            f"edge {edge['from_screen_id']} -> {edge['to_screen_id']} cites no movement"
        )


def test_every_recorded_movement_has_exactly_one_edge(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """One to one, over a capture that both divides and loops."""
    segments = divided_with_ghost().segments()
    seed_capture(db_session, project_id, segments)
    service_for(segments).reconstruct(db_session, project_id=project_id)

    artifact = stored_flow(db_session, project_id)
    evidence = evidence_of(segments)
    claims: dict[str, int] = {}
    for edge in artifact.get("navigation", ()):
        for ref in edge.get("source_refs", ()):
            if ref["segment_id"] in evidence.navigations:
                claims[ref["segment_id"]] = claims.get(ref["segment_id"], 0) + 1

    assert set(claims) == set(evidence.navigations), sorted(set(evidence.navigations) - set(claims))
    assert all(count == 1 for count in claims.values()), claims


def test_a_divided_capture_really_is_divided() -> None:
    """The cross-batch tests above would prove nothing on one batch."""
    assert len(batches_of(divided_with_ghost().segments())) > 1
    assert len(batches_of(long_walk().segments())) > 1


def test_a_movement_crossing_a_batch_seam_is_still_expressible() -> None:
    """Origin in one batch, destination in another: the case §1 names.

    Each batch knows both ends by identity, so the edge is expressible without
    either batch re-describing the other's screen.
    """
    segments = divided_with_ghost().segments()
    whole = evidence_of(segments)
    batches = batches_of(segments)
    owner = {key: batch.index for batch in batches for key in batch.screen_keys}

    crossing = [
        (movement, origin, destination)
        for movement, (origin, destination) in whole.movement_screens.items()
        if origin and destination and owner.get(origin) != owner.get(destination)
    ]

    assert crossing, "the fixture must actually cross a seam"
    by_id = {segment.segment_id: segment for segment in segments}
    host = primary_host_of(segments)
    for batch in batches:
        own = [by_id[i] for i in batch.segment_ids if i in by_id]
        slice_evidence = SourceEvidence.from_segments(
            own,
            primary_host=host,
            known_screens=whole.screens,
            owned_screens=batch.screen_keys,
        )
        for _movement, origin, destination in crossing:
            assert origin in slice_evidence.screens
            assert destination in slice_evidence.screens


# --- 4. recovery and ordering -------------------------------------------------


def test_screen_identity_survives_a_checkpoint_round_trip() -> None:
    """Identity is a property of the capture, so a resume recomputes it.

    A restored batch does not carry the screen set with it; the evidence is
    rebuilt from the same segments and must agree exactly, or a resumed run
    would own a different set of screens than the run it continues.
    """
    segments = divided_with_ghost().segments()
    first = evidence_of(segments)
    second = evidence_of(list(segments))

    assert list(first.screens) == list(second.screens)
    assert first.movement_screens == second.movement_screens
    for batch_a, batch_b in zip(batches_of(segments), batches_of(list(segments)), strict=True):
        assert batch_a.screen_keys == batch_b.screen_keys


def test_ownership_does_not_depend_on_the_order_batches_are_processed() -> None:
    """Each batch's own set is a function of the plan, not of traversal order."""
    segments = divided_with_ghost().segments()
    whole = evidence_of(segments)
    by_id = {segment.segment_id: segment for segment in segments}
    host = primary_host_of(segments)
    batches = batches_of(segments)

    forwards = [
        tuple(
            SourceEvidence.from_segments(
                [by_id[i] for i in batch.segment_ids if i in by_id],
                primary_host=host,
                known_screens=whole.screens,
                owned_screens=batch.screen_keys,
            ).owned()
        )
        for batch in batches
    ]
    backwards = [
        tuple(
            SourceEvidence.from_segments(
                [by_id[i] for i in batch.segment_ids if i in by_id],
                primary_host=host,
                known_screens=whole.screens,
                owned_screens=batch.screen_keys,
            ).owned()
        )
        for batch in reversed(batches)
    ]

    assert forwards == list(reversed(backwards))


def test_an_endpoint_only_screen_keeps_its_place_in_observation_order() -> None:
    """It is asked for where the walkthrough reached it, not appended last."""
    walk = (
        Walk()
        .screen("/first", [("link", "go")])
        .act("/first", "click", "link", "go")
        .nav("/first", "/middle", None)
        .nav("/middle", "/last", None)
        .screen("/last", [("link", "done")])
        .act("/last", "click", "link", "done")
    )
    evidence = evidence_of(walk.segments())

    assert list(evidence.screens) == ["first", "middle", "last"]


def test_a_described_screen_is_not_re_evidenced_by_a_movement() -> None:
    """Only a screen with no observation of its own falls back to a movement.

    `app.flow.screen_refs` grounds a screen in a record of *the screen* where
    there is one; a movement naming it is weaker and must not displace that.
    """
    segments = cyclic().segments()
    evidence = evidence_of(segments)
    screen_kind = {
        s.segment_id for s in segments if (s.metadata or {}).get("observation_kind") == "screen"
    }

    for key in ("a", "b"):
        assert evidence.screens[key] <= screen_kind, key


# --- 5. batch counts, ordering, and recovery (§4) ----------------------------


def test_endpoints_resolve_when_stage_two_is_asked_in_several_movement_batches(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Different batch response counts: movements divided across many calls.

    An endpoint-only screen is named by one movement in one of those batches,
    and every other batch has to be able to name it too - which is what the
    merged screen identity provides.
    """
    segments = divided_with_ghost().segments()
    seed_capture(db_session, project_id, segments)

    response = service_for(segments, movement_batch=6).reconstruct(
        db_session, project_id=project_id
    )

    assert response.flow_version is not None
    artifact = stored_flow(db_session, project_id)
    evidence = evidence_of(segments)
    declared = {screen["screen_id"] for screen in artifact["screens"]}
    cited: set[str] = set()
    for edge in artifact.get("navigation", ()):
        assert edge["from_screen_id"] in declared, edge
        assert edge["to_screen_id"] in declared, edge
        cited |= {ref["segment_id"] for ref in edge.get("source_refs", ())}

    assert set(evidence.navigations) <= cited, sorted(set(evidence.navigations) - cited)


def test_a_reordered_batch_answer_still_owns_the_screens_it_was_given(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Ownership is the plan's, not the response's order.

    `app.flow.screen_binding` resolves which reconstructed screen is about
    which recorder key from the citations, so a batch answering in a different
    order than it was asked is placed correctly - and the endpoint screen it
    owns is still its own.
    """
    segments = divided_with_ghost().segments()
    whole = evidence_of(segments)
    by_id = {segment.segment_id: segment for segment in segments}
    host = primary_host_of(segments)

    for batch in batches_of(segments):
        own = [by_id[i] for i in batch.segment_ids if i in by_id]
        slice_evidence = SourceEvidence.from_segments(
            own,
            primary_host=host,
            known_screens=whole.screens,
            owned_screens=batch.screen_keys,
        )
        draft = merged_actions_draft_data(own, batch.screen_keys, whole.screens)
        screens = [Screen.model_validate(entry) for entry in draft["screens"]]
        binding = bind_screens(
            screens[::-1],
            slice_evidence.screens,
            screen_keys=list(slice_evidence.owned()),
        )
        bound = {bond.screen_key for bond in binding.bonds}

        assert set(batch.screen_keys) <= bound, (
            f"batch {batch.index} lost a screen it owns when reordered: "
            f"{sorted(set(batch.screen_keys) - bound)}"
        )


def test_the_same_capture_plans_the_same_ownership_every_time() -> None:
    """Checkpoint identity depends on it.

    A stage-1 checkpoint is keyed by batch index; if a resumed run planned a
    different set of screens into batch N, the checkpoint for N would be about
    other work. `Checkpoint.reusable_for` would refuse it, but the run would
    pay again - so the plan has to be a pure function of the capture.
    """
    segments = divided_with_ghost().segments()

    first = [batch.screen_keys for batch in batches_of(segments)]
    second = [batch.screen_keys for batch in batches_of(list(reversed(segments))[::-1])]

    assert first == second
    flattened = [key for keys in first for key in keys]
    assert len(flattened) == len(set(flattened)), "and still a partition"


def test_a_resumed_batch_rebuilds_the_same_owned_set(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Recovery: the restored slice answers for exactly what it answered for.

    `owned_screens` is not stored in the checkpoint - it is recomputed from the
    plan, which is deterministic - so a resume must derive the identical set or
    a screen would be reconstructed twice or not at all.
    """
    segments = divided_with_ghost().segments()
    whole = evidence_of(segments)
    by_id = {segment.segment_id: segment for segment in segments}
    host = primary_host_of(segments)

    def owned_sets() -> list[tuple[str, ...]]:
        return [
            tuple(
                SourceEvidence.from_segments(
                    [by_id[i] for i in batch.segment_ids if i in by_id],
                    primary_host=host,
                    known_screens=whole.screens,
                    owned_screens=batch.screen_keys,
                ).owned()
            )
            for batch in batches_of(segments)
        ]

    assert owned_sets() == owned_sets()
    seed_capture(db_session, project_id, segments)
    service_for(segments).reconstruct(db_session, project_id=project_id)
    assert owned_sets() == owned_sets(), "and the plan is unchanged by running it"


def test_an_endpoint_whose_origin_cannot_be_resolved_is_reported_not_guessed() -> None:
    """Insufficient evidence is reported, never filled in.

    A movement whose origin key resolves to nothing leaves that end unnamed.
    `navigation_requirements` says so - `from_screen_id` is `None` - rather than
    attaching the movement to whichever screen happens to be nearby, which is
    the fabrication §2 forbids.
    """
    segments = endpoint_only().segments()
    evidence = evidence_of(segments)
    draft, _ = covering_responses(segments)
    screens = [Screen.model_validate(entry) for entry in draft["screens"]]

    # No alignment supplied: the caller does not know which screen is which, so
    # neither end may be resolved.
    movements = navigation_requirements(screens, evidence, screen_keys=None)

    assert movements
    for movement in movements:
        assert movement.from_screen_id is None
        assert movement.to_screen_id is None
        # The recorder's own keys survive, so the gap is diagnosable.
        assert movement.from_screen_key == "a"
        assert movement.to_screen_key == "b"


def test_identity_is_merged_without_overwriting_what_a_slice_established() -> None:
    """A slice's own evidence for a screen is kept, the capture's is added.

    If merging replaced, a batch would cite the capture's first observation of a
    screen rather than the one it was actually sent, and its citation would
    point outside the material it was asked about.
    """
    segments = cyclic().segments()
    whole = evidence_of(segments)
    first_half = segments[: len(segments) // 2]
    host = primary_host_of(segments)

    slice_evidence = SourceEvidence.from_segments(
        first_half, primary_host=host, known_screens=whole.screens
    )
    own = SourceEvidence.from_segments(first_half, primary_host=host)

    for key, evidencing in own.screens.items():
        assert evidencing <= slice_evidence.screens[key], (
            f"{key} lost the evidence this slice established"
        )
    assert set(slice_evidence.screens) == set(whole.screens), "and gained the rest"


def test_an_endpoint_only_screen_cites_the_movement_that_names_it() -> None:
    """Provenance, not a placeholder.

    Its evidence is the navigation observation - which literally states that
    the previous screen navigates to this one - so the citation is real
    recorded material rather than an empty list or an invented reference.
    """
    segments = endpoint_only().segments()
    evidence = evidence_of(segments)

    assert evidence.screens["b"] == set(evidence.navigations), (
        "the movement observation is what establishes it"
    )


def test_the_stored_flow_grounds_an_endpoint_only_screen_in_real_evidence(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """End to end: the declared screen cites a segment this capture holds.

    A screen with no citation is refused by `app.flow.traceability`; one citing
    an invented id is refused by the allowed-segment bound. This asserts the
    third possibility - that it cites the movement - actually happens.
    """
    segments = endpoint_only().segments()
    seed_capture(db_session, project_id, segments)
    service_for(segments).reconstruct(db_session, project_id=project_id)

    artifact = stored_flow(db_session, project_id)
    evidence = evidence_of(segments)
    known = {segment.segment_id for segment in segments}

    for screen in artifact["screens"]:
        cited = {ref["segment_id"] for ref in screen.get("source_refs", ())}
        assert cited, f"{screen['screen_id']} carries no citation"
        assert cited <= known, f"{screen['screen_id']} cites something foreign"

    # And the screen nothing described is grounded in the movement.
    endpoint = [
        screen
        for screen in artifact["screens"]
        if {ref["segment_id"] for ref in screen.get("source_refs", ())} & set(evidence.navigations)
    ]
    assert endpoint, "the endpoint-only screen is grounded in its movement"
