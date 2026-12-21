"""Navigation identity and causality: one movement, one edge, its real cause.

The third failure of the DemoBlaze walkthrough (run `61f4483f`, stage 2):

    navigation[1] duplicated_navigation — the movement recorded in
    seg_147cb9_0006 is represented by 2 edges ([1, 2]).
    navigation[1] untriggered_navigation — ... was caused by the interaction
    recorded in seg_147cb9_0005 ... it names 'select_samsung_galaxy_s7'
    instead, which does not cite it.

Two diagnostics, one guess. The capture records a click on a product card's
`div` (`seg_147cb9_0004`) and a click on the link inside it
(`seg_147cb9_0005`) back to back, then one movement to `prod.html`
(`seg_147cb9_0006`) whose `trigger_index` is 5. Shown a request that listed no
movements and no action's citations, the model could not tell which of the two
interactions caused the movement and hedged - one edge per candidate.

The answer was in the capture the whole time, and
`check_navigation_coverage` was already using it. So:

* the stage-2 request states every recorded movement, its endpoints, the
  action the recorder attributes it to, and the segment to cite;
* `resolve_navigation` names that action where exactly one cites the trigger,
  and merges edges that represent one movement **identically**;
* edges that disagree about destination or cause are not merged, a movement
  whose cause nothing represents is `unresolved_causality`, and neither is
  resolved by guessing.

These tests work from the real capture and the real rejected edge list, and
pin the invariants that keep the three observation kinds apart: a control
needs an element of its own, an interaction may be merged into a shared
action, and a movement needs exactly one edge.
"""

import json
import uuid
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy.orm import Session

from app.config import Settings
from app.core.errors import CompletenessError
from app.flow.completeness import (
    SourceEvidence,
    actions_citing,
    check_navigation_coverage,
    check_representation_regression,
    navigation_requirements,
    represented_observations,
    resolve_navigation,
)
from app.flow.prompt import render_recorded_movements
from app.flow.service import FlowReconstructionService
from app.schemas.flow import NavigationEdge, Screen
from app.schemas.source import SourceSegment
from tests.fakes import FakeProvider
from tests.test_flow_service import versions_of
from tests.test_flow_walkthrough_screen_identity import (
    action as recorded_action,
)
from tests.test_flow_walkthrough_screen_identity import (
    capture_of,
    observation_segments,
    screen,
    seed_capture,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "walkthrough_omitted_controls"

MOVEMENT = "seg_147cb9_0006"
TRIGGER = "seg_147cb9_0005"
#: The interaction recorded immediately before the trigger, on the same screen:
#: the other half of one gesture on a product card, and what the model named.
DECOY = "seg_147cb9_0004"


def reported_segments() -> list[SourceSegment]:
    return [
        SourceSegment.model_validate(row)
        for row in json.loads((FIXTURES / "segments.json").read_text(encoding="utf-8"))
    ]


def reported_edges() -> list[NavigationEdge]:
    """The stage-2 answer the live run produced."""
    return [
        NavigationEdge.model_validate(row)
        for row in json.loads(
            (FIXTURES / "rejected_stage2_navigation.json").read_text(encoding="utf-8")
        )
    ]


def ref(segment_id: str, confidence: str = "explicit", reason: str | None = None) -> dict[str, str]:
    payload = {"segment_id": segment_id, "confidence": confidence}
    if confidence == "inferred":
        # The traceability contract requires a reason on an inferred reference,
        # and an edge inferring something from a nearby interaction is exactly
        # the kind of claim that has one.
        payload["inference_reason"] = reason or "Read from the interaction recorded alongside."
    return payload


def act(action_id: str, *segment_ids: str) -> dict[str, Any]:
    return {
        "action_id": action_id,
        "description": f"The user performs {action_id}",
        "source_refs": [ref(segment_id) for segment_id in segment_ids],
    }


def screen_of(screen_id: str, cites: str, *actions: dict[str, Any]) -> Screen:
    return Screen.model_validate(
        {
            "screen_id": screen_id,
            "name": screen_id,
            "source_refs": [ref(cites)],
            "actions": list(actions),
        }
    )


def reported_screens() -> list[Screen]:
    """The three screens of the capture, with one action per interaction.

    In the recorded screen order, which is the alignment every stage of the
    pipeline uses: `home`, `prod.html`, `cart.html`.
    """
    return [
        screen_of(
            "home",
            "seg_147cb9_0000",
            act("click_home_link", "seg_147cb9_0001"),
            act("select_samsung_galaxy_s7", DECOY),
            act("click_link_item", TRIGGER),
        ),
        screen_of(
            "prod.html",
            "seg_147cb9_0007",
            act("add-to-cart", "seg_147cb9_0008"),
            act("view-cart", "seg_147cb9_0021"),
        ),
        screen_of("cart.html", "seg_147cb9_0023"),
    ]


SCREEN_KEYS = ["home", "prod.html", "cart.html"]


def movement(
    index: int, from_url: str, to_url: str, *, trigger: int | None = None
) -> dict[str, Any]:
    """A recorded navigation observation, in the capture's own shape."""
    from app.ingestion.walkthrough import screen_key_for

    return {
        "index": index,
        "kind": "navigation",
        "from_url": from_url,
        "to_url": to_url,
        "from_screen_key": screen_key_for(from_url),
        "to_screen_key": screen_key_for(to_url),
        "trigger_index": trigger,
    }


def edge(
    from_screen: str,
    to_screen: str,
    action_id: str | None,
    *refs: tuple[str, str],
) -> NavigationEdge:
    """An edge citing `(segment_id, confidence)` pairs."""
    return NavigationEdge.model_validate(
        {
            "from_screen_id": from_screen,
            "to_screen_id": to_screen,
            "action_id": action_id,
            "source_refs": [ref(segment_id, confidence) for segment_id, confidence in refs],
        }
    )


# --- 1. the reported failure, from the run's own record -----------------------


def test_the_capture_records_which_interaction_caused_the_movement() -> None:
    """Step one: the answer the model guessed at was in the evidence.

    Two interactions on the same screen, one movement, and `trigger_index`
    naming which of the two caused it. The decoy is a real interaction and a
    real action - it simply did not cause this movement.
    """
    evidence = SourceEvidence.from_segments(reported_segments())

    assert evidence.navigations[MOVEMENT] == TRIGGER
    assert DECOY in evidence.interactions
    assert evidence.interactions[DECOY] == evidence.interactions[TRIGGER] == "home"
    assert evidence.movement_screens[MOVEMENT] == ("home", "prod.html")
    assert actions_citing(reported_screens(), TRIGGER, screen_id="home") == ["click_link_item"]
    assert actions_citing(reported_screens(), DECOY, screen_id="home") == [
        "select_samsung_galaxy_s7"
    ]


def test_the_recorded_answer_reproduces_both_reported_diagnostics() -> None:
    """The two problems the UI showed, from the real edge list."""
    evidence = SourceEvidence.from_segments(reported_segments())

    problems = check_navigation_coverage(reported_screens(), reported_edges(), evidence)

    assert [(problem.path, problem.kind.value) for problem in problems] == [
        ("navigation[1]", "duplicated_navigation"),
        ("navigation[1]", "untriggered_navigation"),
    ]
    assert problems[0].segment_ids == (MOVEMENT,)
    assert problems[1].segment_ids == (TRIGGER, MOVEMENT)
    # The improved diagnostic names the action that *does* cite the trigger, so
    # the fix is stated rather than left to be searched for.
    assert "'click_link_item'" in problems[1].detail


def test_resolution_names_the_recorded_cause_and_merges_the_duplicate() -> None:
    """The fix on the answer that failed, with nothing invented or lost.

    Five edges become four: the cause comes from the record, which makes the
    two edges identical, and identical edges for one movement merge into one
    carrying every citation they made between them - including the decoy's,
    which stays as the inferred reference it was.
    """
    evidence = SourceEvidence.from_segments(reported_segments())
    screens = reported_screens()

    resolved, adjustments = resolve_navigation(reported_edges(), screens, evidence)

    assert check_navigation_coverage(screens, resolved, evidence) == []
    assert len(resolved) == 4, "one edge per recorded movement"
    merged = next(e for e in resolved if MOVEMENT in {r.segment_id for r in e.source_refs})
    assert merged.action_id == "click_link_item"
    assert merged.from_screen_id == "home" and merged.to_screen_id == "prod.html"
    assert {r.segment_id for r in merged.source_refs} == {DECOY, TRIGGER, MOVEMENT}
    assert {r.segment_id: r.confidence.value for r in merged.source_refs}[DECOY] == "inferred"

    assert [adjustment.kind for adjustment in adjustments] == ["cause_named", "edges_merged"]
    assert all(adjustment.movement == MOVEMENT for adjustment in adjustments)
    assert TRIGGER in adjustments[0].detail and "click_link_item" in adjustments[0].detail


def test_the_other_three_movements_are_untouched() -> None:
    """Only the edge that was wrong changes; the rest are the same objects."""
    evidence = SourceEvidence.from_segments(reported_segments())
    original = reported_edges()

    resolved, _ = resolve_navigation(original, reported_screens(), evidence)

    assert resolved[0] is original[0]
    assert resolved[2] is original[3]
    assert resolved[3] is original[4]


# --- 2. what must not be merged or renamed -----------------------------------


def test_two_edges_disagreeing_about_the_destination_are_not_merged() -> None:
    """Different claims about one movement are a question for a human.

    One recorded movement cannot arrive at two screens. Merging would pick a
    destination the evidence does not support, so both edges are kept and the
    duplicate is reported.
    """
    evidence = SourceEvidence.from_segments(reported_segments())
    screens = reported_screens()
    edges = [
        edge("home", "prod.html", "click_link_item", (MOVEMENT, "explicit")),
        edge("home", "cart.html", "click_link_item", (MOVEMENT, "explicit")),
    ]

    resolved, adjustments = resolve_navigation(edges, screens, evidence)

    assert resolved == edges, "nothing merged, nothing renamed"
    assert adjustments == []
    kinds = [
        problem.kind.value for problem in check_navigation_coverage(screens, resolved, evidence)
    ]
    assert "duplicated_navigation" in kinds


def test_two_edges_disagreeing_about_the_cause_are_resolved_not_guessed() -> None:
    """Both are made to name the recorded cause, and then they are one edge.

    The disagreement is not resolved by preferring one answer: it is resolved
    by the record, which names a third thing if need be. Were the trigger cited
    by two actions, neither edge would be touched.
    """
    evidence = SourceEvidence.from_segments(reported_segments())
    screens = reported_screens()
    edges = [
        edge("home", "prod.html", "select_samsung_galaxy_s7", (MOVEMENT, "explicit")),
        edge("home", "prod.html", "click_home_link", (MOVEMENT, "explicit")),
    ]

    resolved, adjustments = resolve_navigation(edges, screens, evidence)

    assert len(resolved) == 1
    assert resolved[0].action_id == "click_link_item"
    assert [adjustment.kind for adjustment in adjustments] == [
        "cause_named",
        "cause_named",
        "edges_merged",
    ]


def test_an_ambiguous_cause_is_never_chosen() -> None:
    """Two actions citing the trigger: the flow decides, not this module.

    Merging is legal for actions, so two actions may both cite one
    interaction. Which of them the edge should name is then a real question
    about the flow's own structure, and the answer is left alone and reported.
    """
    evidence = SourceEvidence.from_segments(reported_segments())
    screens = [
        screen_of(
            "home",
            "seg_147cb9_0000",
            act("click_home_link", "seg_147cb9_0001"),
            act("select_samsung_galaxy_s7", DECOY),
            act("click_link_item", TRIGGER),
            act("open_product", TRIGGER, DECOY),
        ),
        *reported_screens()[1:],
    ]
    assert len(actions_citing(screens, TRIGGER, screen_id="home")) == 2
    given = edge("home", "prod.html", "select_samsung_galaxy_s7", (MOVEMENT, "explicit"))

    resolved, adjustments = resolve_navigation([given], screens, evidence)

    assert resolved == [given] and adjustments == []
    problem = next(
        p
        for p in check_navigation_coverage(screens, resolved, evidence)
        if p.kind.value == "untriggered_navigation"
    )
    assert "'click_link_item', 'open_product'" in problem.detail, "both named, neither chosen"


def test_a_movement_no_action_represents_is_unresolved_not_invented() -> None:
    """The honest outcome, and a different repair from naming the wrong action.

    Nothing on the from-screen cites the interaction the recorder blames, so
    there is no action to name. The diagnostic says to declare one rather than
    inventing a cause.
    """
    evidence = SourceEvidence.from_segments(reported_segments())
    screens = [
        screen_of("home", "seg_147cb9_0000", act("click_home_link", "seg_147cb9_0001")),
        *reported_screens()[1:],
    ]
    given = edge("home", "prod.html", "click_home_link", (MOVEMENT, "explicit"))

    resolved, adjustments = resolve_navigation([given], screens, evidence)

    assert resolved == [given] and adjustments == []
    problem = next(
        p
        for p in check_navigation_coverage(screens, resolved, evidence)
        if p.kind.value == "unresolved_causality"
    )
    assert TRIGGER in problem.detail
    assert "no action on screen 'home' cites that segment" in problem.detail
    assert "Declare an action on that screen citing the interaction" in problem.detail


def test_a_movement_the_recorder_attributes_to_nothing_stays_null() -> None:
    """An automatic redirect has no cause to name, and none is invented."""
    segments = observation_segments(
        capture_of(
            screen(0, "http://site.test/", controls=[("button", "Go")]),
            movement(1, "http://site.test/", "http://site.test/landing"),
            screen(2, "http://site.test/landing", controls=[("button", "Next")]),
        )
    )
    evidence = SourceEvidence.from_segments(segments)
    recorded = next(iter(evidence.navigations))
    assert evidence.navigations[recorded] is None
    screens = [
        screen_of("home", segments[0].segment_id),
        screen_of("landing", segments[2].segment_id),
    ]
    given = edge("home", "landing", None, (recorded, "explicit"))

    resolved, adjustments = resolve_navigation([given], screens, evidence)

    assert resolved == [given] and adjustments == []
    assert check_navigation_coverage(screens, resolved, evidence) == []


def test_an_edge_citing_two_movements_is_left_for_a_human() -> None:
    """Which movement's cause would apply is unanswerable, so nothing is done."""
    evidence = SourceEvidence.from_segments(reported_segments())
    screens = reported_screens()
    given = edge(
        "home",
        "prod.html",
        "select_samsung_galaxy_s7",
        (MOVEMENT, "explicit"),
        ("seg_147cb9_0002", "explicit"),
    )

    resolved, adjustments = resolve_navigation([given], screens, evidence)

    assert resolved == [given] and adjustments == []


def test_an_edge_citing_no_recorded_movement_is_not_touched() -> None:
    """Resolution reads movements; an edge about something else is not its business."""
    evidence = SourceEvidence.from_segments(reported_segments())
    given = edge("home", "prod.html", "select_samsung_galaxy_s7", (DECOY, "explicit"))

    resolved, adjustments = resolve_navigation([given], reported_screens(), evidence)

    assert resolved == [given] and adjustments == []


def test_genuinely_distinct_movements_between_one_pair_of_screens_both_survive() -> None:
    """Identity is the observation, never the shape.

    The same page visited twice records two movements, and two edges with
    identical endpoints and cause are then two *different* claims. Grouping is
    by the movement each edge cites, so neither is mistaken for a duplicate of
    the other.
    """
    segments = observation_segments(
        capture_of(
            screen(0, "http://site.test/list", controls=[("link", "Open")]),
            recorded_action(1, "http://site.test/list", role="link", name="Open"),
            movement(2, "http://site.test/list", "http://site.test/item", trigger=1),
            screen(3, "http://site.test/item", controls=[("link", "Back")]),
            recorded_action(4, "http://site.test/item", role="link", name="Back"),
            movement(5, "http://site.test/item", "http://site.test/list", trigger=4),
            screen(6, "http://site.test/list", controls=[("link", "Open")]),
            recorded_action(7, "http://site.test/list", role="link", name="Open"),
            movement(8, "http://site.test/list", "http://site.test/item", trigger=7),
        )
    )
    evidence = SourceEvidence.from_segments(segments)
    first, second = segments[2].segment_id, segments[8].segment_id
    assert len(evidence.navigations) == 3

    screens = [
        screen_of(
            "list",
            segments[0].segment_id,
            act("open", segments[1].segment_id, segments[7].segment_id),
        ),
        screen_of("item", segments[3].segment_id, act("back", segments[4].segment_id)),
    ]
    edges = [
        edge("list", "item", "open", (first, "explicit")),
        edge("item", "list", "back", (segments[5].segment_id, "explicit")),
        edge("list", "item", "open", (second, "explicit")),
    ]

    resolved, adjustments = resolve_navigation(edges, screens, evidence)

    assert resolved == edges, "three movements, three edges, nothing merged"
    assert adjustments == []
    assert check_navigation_coverage(screens, resolved, evidence) == []


# --- 3. the request states what the check scores -----------------------------


def test_the_movement_checklist_names_the_cause_for_every_movement() -> None:
    """What the failing request left the model to work out for itself."""
    evidence = SourceEvidence.from_segments(reported_segments())

    movements = navigation_requirements(reported_screens(), evidence, screen_keys=SCREEN_KEYS)
    rendered = render_recorded_movements(movements)

    assert len(movements) == 4
    assert [m.movement for m in movements] == sorted(evidence.navigations)
    assert f"[{MOVEMENT}] home -> prod.html" in rendered
    assert f"caused by the interaction in {TRIGGER}" in rendered
    assert "the action citing that interaction is `click_link_item`" in rendered
    assert f"cite {MOVEMENT} in this edge's `source_refs`" in rendered
    # The decoy is never offered as a cause for this movement.
    assert "select_samsung_galaxy_s7" not in rendered


def test_the_checklist_maps_a_folded_screen_key_to_the_declared_screen() -> None:
    """`index.html` folded into `home`, so the movement starts at that screen.

    The recorder keyed the origin of this movement `index.html`; the flow
    declares one screen for the page. The checklist names the flow's screen,
    not the raw key, because that is what the edge has to say.
    """
    evidence = SourceEvidence.from_segments(reported_segments())
    assert evidence.recorded_keys["home"] == ("home", "index.html")

    screens = [
        screen_of("store_front", "seg_147cb9_0000", act("click_link_item", TRIGGER)),
        screen_of("product", "seg_147cb9_0007"),
        screen_of("basket", "seg_147cb9_0023"),
    ]
    movements = navigation_requirements(screens, evidence, screen_keys=SCREEN_KEYS)

    movement = next(m for m in movements if m.movement == MOVEMENT)
    assert (movement.from_screen_key, movement.to_screen_key) == ("home", "prod.html")
    assert (movement.from_screen_id, movement.to_screen_id) == ("store_front", "product")
    assert f"[{MOVEMENT}] store_front -> product" in render_recorded_movements(movements)


@pytest.mark.parametrize(
    ("actions", "expected"),
    [
        ((), "which no action on that screen cites"),
        (("one",), "the action citing that interaction is `one`"),
        (("one", "two"), "name whichever of these actions represents it: `one`, `two`"),
    ],
)
def test_the_checklist_states_what_the_evidence_settles_and_no_more(
    actions: tuple[str, ...], expected: str
) -> None:
    """Three honest answers, never a fabricated one."""
    from app.flow.completeness import MovementRequirement

    rendered = render_recorded_movements(
        [
            MovementRequirement(
                movement="seg_a1b2c3_0004",
                from_screen_id="one_screen",
                to_screen_id="another",
                from_screen_key="one",
                to_screen_key="two",
                trigger="seg_a1b2c3_0003",
                actions=actions,
            )
        ]
    )

    assert expected in rendered


def test_a_movement_with_no_recorded_trigger_is_rendered_as_null() -> None:
    from app.flow.completeness import MovementRequirement

    rendered = render_recorded_movements(
        [
            MovementRequirement(
                movement="seg_a1b2c3_0004",
                from_screen_id="a",
                to_screen_id="b",
                from_screen_key="a",
                to_screen_key="b",
                trigger=None,
            )
        ]
    )

    assert "attributes this movement to no interaction, so its `action_id` is null" in rendered


# --- 4. the three observation kinds, counted by their own rules ---------------


def test_each_observation_kind_is_counted_by_its_own_rule() -> None:
    """A control, an interaction and a movement are not the same question.

    One element per control; one action may carry many interactions; one edge
    per movement. `represented_observations` keeps the three apart, which is
    what lets the regression guard below talk about all of them without
    flattening them into one notion of "covered".
    """
    evidence = SourceEvidence.from_segments(reported_segments())
    screens = reported_screens()

    represented = represented_observations(
        screens, evidence, navigation=reported_edges(), screen_keys=SCREEN_KEYS
    )

    assert represented["interactions"] >= {"seg_147cb9_0001", DECOY, TRIGGER}
    assert MOVEMENT in represented["movements"]
    assert set(represented) == {"controls", "interactions", "movements"}


def test_one_action_may_carry_two_interactions_and_both_count() -> None:
    """Merging is legal for interactions, unlike for controls and movements."""
    evidence = SourceEvidence.from_segments(reported_segments())
    screens = [
        screen_of("home", "seg_147cb9_0000", act("one_gesture", DECOY, TRIGGER)),
        *reported_screens()[1:],
    ]

    represented = represented_observations(screens, evidence, screen_keys=SCREEN_KEYS)

    assert {DECOY, TRIGGER} <= represented["interactions"]
    # And that merged action is a valid cause for the movement.
    assert actions_citing(screens, TRIGGER, screen_id="home") == ["one_gesture"]


# --- 5. a repair may not lose graph components -------------------------------


def test_a_repair_that_drops_a_movement_is_refused() -> None:
    """The regression guard, extended from controls to the whole graph."""
    evidence = SourceEvidence.from_segments(reported_segments())
    screens = reported_screens()
    before = reported_edges()
    after = [e for e in before if MOVEMENT not in {r.segment_id for r in e.source_refs}]

    problems = check_representation_regression(
        screens,
        screens,
        evidence,
        previous_navigation=before,
        navigation=after,
        screen_keys=SCREEN_KEYS,
    )

    assert [problem.kind.value for problem in problems] == ["regressed_representation"]
    assert problems[0].path == "navigation"
    assert problems[0].segment_ids == (MOVEMENT,)
    assert "was represented by the previous attempt" in problems[0].detail


def test_a_repair_that_drops_an_interaction_is_refused() -> None:
    """An action's citation is evidence too, and may not be traded away."""
    evidence = SourceEvidence.from_segments(reported_segments())
    before = reported_screens()
    after = [
        screen_of(
            "home",
            "seg_147cb9_0000",
            act("click_home_link", "seg_147cb9_0001"),
            act("click_link_item", TRIGGER),
        ),
        *before[1:],
    ]

    problems = check_representation_regression(before, after, evidence, screen_keys=SCREEN_KEYS)

    assert [problem.segment_ids for problem in problems] == [(DECOY,)]
    assert "interaction" in problems[0].detail


def test_a_repair_that_adds_without_dropping_is_accepted() -> None:
    """The intended correction raises nothing."""
    evidence = SourceEvidence.from_segments(reported_segments())
    screens = reported_screens()
    resolved, _ = resolve_navigation(reported_edges(), screens, evidence)

    assert (
        check_representation_regression(
            screens,
            screens,
            evidence,
            previous_navigation=reported_edges(),
            navigation=resolved,
            screen_keys=SCREEN_KEYS,
        )
        == []
    ), "a merge keeps the movement it represents"


# --- 6. stability -------------------------------------------------------------


def test_resolution_is_idempotent_and_stable_across_runs() -> None:
    """Twice is once, and the same input always gives the same answer."""
    evidence = SourceEvidence.from_segments(reported_segments())
    screens = reported_screens()

    once, first = resolve_navigation(reported_edges(), screens, evidence)
    twice, second = resolve_navigation(once, screens, evidence)
    again, third = resolve_navigation(reported_edges(), screens, evidence)

    assert twice == once and second == []
    assert again == once
    assert [a.to_dict() for a in third] == [a.to_dict() for a in first]
    assert resolve_navigation([], screens, evidence) == ([], [])


# --- 7. through the service ---------------------------------------------------


def two_candidate_capture() -> dict[str, Any]:
    """The reported shape, generically: two interactions, then one movement.

    A click on a card and a click on the link inside it, recorded back to back,
    followed by a movement the recorder attributes to the second.
    """
    return capture_of(
        screen(0, "http://site.test/list", controls=[("link", "Card"), ("link", "Open")]),
        recorded_action(1, "http://site.test/list", role="link", name="Card"),
        recorded_action(2, "http://site.test/list", role="link", name="Open"),
        movement(3, "http://site.test/list", "http://site.test/item", trigger=2),
        screen(4, "http://site.test/item", controls=[("button", "Buy")]),
    )


@pytest.fixture
def two_candidate_project(
    db_session: Session, project_id: uuid.UUID
) -> tuple[uuid.UUID, list[str]]:
    return project_id, seed_capture(db_session, project_id, two_candidate_capture())


def service_with(*responses: object, attempts: int = 0) -> FlowReconstructionService:
    return FlowReconstructionService(
        provider=FakeProvider(*responses),
        settings=Settings(
            _env_file=None, flow_staged_generation=True, flow_repair_attempts=attempts
        ),
    )


def staged_responses(segment_ids: list[str]) -> list[Any]:
    """A draft, its per-screen actions, and the hedged navigation plan."""
    listing, card_click, open_click, recorded, item_listing = segment_ids
    draft = {
        "schema_version": 1,
        "name": "Catalogue",
        "entry_screen_id": "list_screen",
        "source_refs": [ref(listing)],
        "screens": [
            {
                "screen_id": "list_screen",
                "name": "List",
                "source_refs": [ref(listing)],
                "elements": [
                    {
                        "element_id": "card",
                        "label": "Card",
                        "element_type": "link",
                        "source_refs": [ref(listing)],
                    },
                    {
                        "element_id": "open",
                        "label": "Open",
                        "element_type": "link",
                        "source_refs": [ref(listing)],
                    },
                ],
                "actions": [],
            },
            {
                "screen_id": "item_screen",
                "name": "Item",
                "source_refs": [ref(item_listing)],
                "elements": [
                    {
                        "element_id": "buy",
                        "label": "Buy",
                        "element_type": "button",
                        "source_refs": [ref(item_listing)],
                    }
                ],
                "actions": [],
            },
        ],
    }
    actions = {
        "actions": [
            {
                "action_id": "click-card",
                "description": "The user clicks the card",
                "element_id": "card",
                "source_refs": [ref(card_click)],
            },
            {
                "action_id": "click-open",
                "description": "The user clicks Open",
                "element_id": "open",
                "source_refs": [ref(open_click)],
            },
        ]
    }
    # The hedge: one edge per candidate interaction, both citing the movement.
    navigation = {
        "navigation": [
            {
                "from_screen_id": "list_screen",
                "to_screen_id": "item_screen",
                "action_id": "click-card",
                "source_refs": [ref(card_click, "inferred"), ref(recorded)],
            },
            {
                "from_screen_id": "list_screen",
                "to_screen_id": "item_screen",
                "action_id": "click-open",
                "source_refs": [ref(recorded)],
            },
        ]
    }
    return [draft, actions, navigation]


def test_a_hedged_navigation_plan_is_resolved_end_to_end(
    db_session: Session, two_candidate_project: tuple[uuid.UUID, list[str]]
) -> None:
    """The reported shape through the real service, at a repair budget of zero.

    One edge is stored, naming the action the recorder attributes the movement
    to, carrying both edges' citations; the run reports what it settled; and no
    repair round is spent.
    """
    project_id, segment_ids = two_candidate_project
    _, card_click, _, recorded, _ = segment_ids
    service = service_with(*staged_responses(segment_ids))

    result = service.reconstruct(db_session, project_id=project_id)

    assert result.status.value == "succeeded"
    stored = versions_of(db_session, project_id)[0].artifact
    assert len(stored["navigation"]) == 1
    only = stored["navigation"][0]
    assert only["action_id"] == "click-open", "the recorded cause, not the first guess"
    assert {r["segment_id"] for r in only["source_refs"]} == {card_click, recorded}, (
        "every citation both edges made is kept"
    )
    assert [call.purpose for call in service.provider.calls] == [  # type: ignore[attr-defined]
        "flow_reconstruction_stage1",
        "flow_reconstruction_stage1_actions",
        "flow_reconstruction_stage2",
    ]


def test_the_run_reports_what_it_settled_about_navigation(
    db_session: Session, two_candidate_project: tuple[uuid.UUID, list[str]]
) -> None:
    """Not a silent rewrite: the run says which movement and which cause."""
    from app.models import ProcessingRun

    project_id, segment_ids = two_candidate_project
    _, _, open_click, recorded, _ = segment_ids

    result = service_with(*staged_responses(segment_ids)).reconstruct(
        db_session, project_id=project_id
    )

    run = db_session.get(ProcessingRun, result.processing_run_id)
    reported = run.input_summary["navigation_resolved"]
    assert [entry["kind"] for entry in reported] == ["cause_named", "edges_merged"]
    assert all(entry["movement"] == recorded for entry in reported)
    assert open_click in reported[0]["detail"]


def test_the_stage_two_request_names_the_recorded_cause(
    db_session: Session, two_candidate_project: tuple[uuid.UUID, list[str]]
) -> None:
    """And it is the second interaction, not the first, that is offered."""
    project_id, segment_ids = two_candidate_project
    _, card_click, open_click, recorded, _ = segment_ids
    service = service_with(*staged_responses(segment_ids))

    service.reconstruct(db_session, project_id=project_id)

    request = service.provider.calls[-1].prompt  # type: ignore[attr-defined]
    assert f"[{recorded}] list_screen -> item_screen" in request
    assert f"caused by the interaction in {open_click}" in request
    assert "the action citing that interaction is `click-open`" in request
    assert f"caused by the interaction in {card_click}" not in request


def test_a_plan_whose_edges_disagree_still_fails_with_diagnostics(
    db_session: Session, two_candidate_project: tuple[uuid.UUID, list[str]]
) -> None:
    """Resolution is not a way past the gates it runs before.

    Two edges for one movement with different destinations cannot both be
    true, nothing merges them, and the run fails naming the movement.
    """
    project_id, segment_ids = two_candidate_project
    _, _, _, recorded, _ = segment_ids
    draft, actions, _ = staged_responses(segment_ids)
    conflicting = {
        "navigation": [
            {
                "from_screen_id": "list_screen",
                "to_screen_id": "item_screen",
                "action_id": "click-open",
                "source_refs": [ref(recorded)],
            },
            {
                "from_screen_id": "list_screen",
                "to_screen_id": "list_screen",
                "action_id": "click-open",
                "source_refs": [ref(recorded)],
            },
        ]
    }
    service = service_with(draft, actions, conflicting)

    with pytest.raises(CompletenessError) as exc:
        service.reconstruct(db_session, project_id=project_id)

    assert exc.value.details["problem_kinds"] == {"duplicated_navigation": 1}
    problem = exc.value.details["problems"][0]
    assert problem["segment_ids"] == [recorded]
    assert versions_of(db_session, project_id) == []
