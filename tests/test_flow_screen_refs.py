"""A screen's own citation: recovered where evidence allows, refused where not.

**The run this is written from.** A two-batch walkthrough reconstruction on
2026-10-25 (`6824faa4-…`) had both stage-1 calls succeed and was then refused:

    screens[0] — screen carries no source_refs        (missing_refs)

The captured draft shows what the screen actually held: **64 elements citing
five valid segments**, two actions citing two more, and an empty
`source_refs` of its own. The answer was grounded; the field was missing. And
it was missing because the schema permitted it — `SourceRefs` carries
`default_factory=list`, so `source_refs` was absent from the `required` array
the provider was sent and a constrained decoder was free to omit it. That is
the mechanism `app.testgen.schemas.GeneratedQATestCase` records on the
test-generation side, and `ObservedScreen` had already closed the same hole
for `elements` and `actions`.

So the fix is in two halves and these tests cover both:

* the schema asks for the field (`ObservedScreen.source_refs`);
* `app.flow.screen_refs` grounds a screen that still arrives without one, from
  the observation that records it or, failing that, from its own children.

The negative cases matter as much as the positive ones. A recovery that can
invent a citation is worse than the failure it replaces, so there is a test
for every way this could manufacture evidence: foreign ids, a neighbour's
refs, the whole catalogue, a placeholder. Each must not happen.

Offline: synthetic flows and the real schema models. No provider, no browser.
"""

from typing import Any

import pytest

from app.flow.screen_refs import DERIVED_FROM_CHILDREN, ground_screen_refs
from app.flow.staged import ObservedScreen
from app.llm.gemini import gemini_response_schema
from app.schemas.flow import Screen

ALLOWED = ("seg_abc123_0001", "seg_abc123_0002", "seg_abc123_0003", "seg_abc123_0004")


def ref(segment_id: str, confidence: str = "explicit") -> dict[str, Any]:
    return {"segment_id": segment_id, "confidence": confidence}


def screen(
    screen_id: str,
    *,
    refs: list[str] | None = None,
    element_refs: list[str] | None = None,
    action_refs: list[str] | None = None,
) -> Screen:
    elements = [
        {
            "element_id": f"el-{index}",
            "label": f"Field {index}",
            "element_type": "textbox",
            "source_refs": [ref(segment)],
        }
        for index, segment in enumerate(element_refs or [])
    ]
    actions = [
        {
            "action_id": f"act-{index}",
            "description": f"Does something {index}",
            "source_refs": [ref(segment)],
        }
        for index, segment in enumerate(action_refs or [])
    ]
    return Screen.model_validate(
        {
            "screen_id": screen_id,
            "name": screen_id.replace("-", " ").title(),
            "elements": elements,
            "actions": actions,
            "source_refs": [ref(segment) for segment in (refs or [])],
        }
    )


# --- 1. the schema asks for the field ------------------------------------------


def test_the_sent_schema_requires_a_screen_to_carry_its_evidence() -> None:
    """The half that stops the omission happening at all."""
    sent = gemini_response_schema(ObservedScreen)

    assert "source_refs" in sent["required"]
    # Required, not bounded: an empty list must still parse, so the gate can
    # report `missing_refs` per screen instead of a parse error naming none.
    assert "minItems" not in str(sent["properties"]["source_refs"])


def test_the_base_contract_is_unchanged_for_stored_artifacts() -> None:
    """Only the *generation* contract tightened; stored flows still read back."""
    stored = Screen.model_validate(
        {"screen_id": "s1", "name": "S1", "source_refs": [ref(ALLOWED[0])]}
    )
    assert stored.source_refs

    # A historical screen with no citation still parses through the base model,
    # which is what keeps existing flow versions readable.
    assert Screen.model_validate({"screen_id": "s2", "name": "S2"}).source_refs == []


# --- 2. recovery from the record of the screen ---------------------------------


def test_a_screen_is_grounded_by_the_observation_that_recorded_it() -> None:
    """The strongest source: the segment that *is* the record of the screen."""
    screens = [screen("product-page", element_refs=[ALLOWED[1]])]

    grounded, notes = ground_screen_refs(
        screens,
        screen_keys=["product"],
        observations={"product": [ALLOWED[0]]},
        allowed=ALLOWED,
    )

    assert [r.segment_id for r in grounded[0].source_refs] == [ALLOWED[0]]
    assert grounded[0].source_refs[0].confidence.value == "explicit", "it was observed"
    assert notes[0].source == "observation"


def test_an_observation_outside_the_catalogue_is_not_cited() -> None:
    screens = [screen("product-page", element_refs=[ALLOWED[1]])]

    grounded, notes = ground_screen_refs(
        screens,
        screen_keys=["product"],
        observations={"product": ["seg_other0_0001"]},
        allowed=ALLOWED,
    )

    assert [r.segment_id for r in grounded[0].source_refs] == [ALLOWED[1]]
    assert notes[0].source == "children", "it fell back rather than citing a foreign id"


# --- 3. recovery from the screen's own contents --------------------------------


def test_a_screen_is_grounded_from_its_own_children_and_marked_inferred() -> None:
    """The reported failure's shape: cited children, uncited screen."""
    screens = [
        screen("product-page", element_refs=[ALLOWED[0], ALLOWED[1]], action_refs=[ALLOWED[2]])
    ]

    grounded, notes = ground_screen_refs(screens, allowed=ALLOWED)

    cited = [r.segment_id for r in grounded[0].source_refs]
    assert cited == [ALLOWED[0], ALLOWED[1], ALLOWED[2]]
    assert all(r.confidence.value == "inferred" for r in grounded[0].source_refs)
    assert all(r.inference_reason == DERIVED_FROM_CHILDREN for r in grounded[0].source_refs)
    assert notes[0].source == "children"


def test_derived_references_are_deduplicated_deterministically() -> None:
    screens = [
        screen(
            "product-page",
            element_refs=[ALLOWED[0], ALLOWED[0], ALLOWED[1]],
            action_refs=[ALLOWED[0]],
        )
    ]

    first, _ = ground_screen_refs(screens, allowed=ALLOWED)
    again, _ = ground_screen_refs(screens, allowed=ALLOWED)

    assert [r.segment_id for r in first[0].source_refs] == [ALLOWED[0], ALLOWED[1]]
    assert [r.segment_id for r in first[0].source_refs] == [
        r.segment_id for r in again[0].source_refs
    ]


# --- 4. what recovery must never do ---------------------------------------------


def test_a_screen_with_nothing_to_cite_is_left_ungrounded() -> None:
    """An ungrounded screen is a real failure; the validator must still see it."""
    screens = [screen("mystery-page")]

    grounded, notes = ground_screen_refs(screens, allowed=ALLOWED)

    assert grounded[0].source_refs == []
    assert notes == (), "nothing was recovered, and nothing was invented"


def test_a_foreign_child_reference_is_never_promoted() -> None:
    screens = [screen("product-page", element_refs=["seg_other0_0009"])]

    grounded, notes = ground_screen_refs(screens, allowed=ALLOWED)

    assert grounded[0].source_refs == []
    assert notes == ()


def test_a_neighbours_references_are_never_borrowed() -> None:
    screens = [
        screen("first", refs=[ALLOWED[0]], element_refs=[ALLOWED[0]]),
        screen("second"),
    ]

    grounded, _ = ground_screen_refs(screens, allowed=ALLOWED)

    assert [r.segment_id for r in grounded[0].source_refs] == [ALLOWED[0]]
    assert grounded[1].source_refs == [], "the second screen stays ungrounded"


def test_the_whole_catalogue_is_never_assigned() -> None:
    screens = [screen("product-page", element_refs=[ALLOWED[0]])]

    grounded, _ = ground_screen_refs(screens, allowed=ALLOWED)

    assert len(grounded[0].source_refs) == 1, "only what its own children cite"


def test_a_screen_that_already_cites_is_untouched() -> None:
    original = screen("product-page", refs=[ALLOWED[0]], element_refs=[ALLOWED[1]])

    grounded, notes = ground_screen_refs([original], allowed=ALLOWED)

    assert [r.segment_id for r in grounded[0].source_refs] == [ALLOWED[0]]
    assert notes == ()


# --- 5. every screen, not only the first -----------------------------------------


@pytest.mark.parametrize("position", [0, 1, 2])
def test_any_position_is_recovered_not_only_the_first(position: int) -> None:
    """The reported index was `screens[0]`; that is where it happened, not a rule."""
    screens = [
        screen(f"screen-{index}", refs=[ALLOWED[0]], element_refs=[ALLOWED[1]])
        for index in range(3)
    ]
    screens[position] = screen(f"screen-{position}", element_refs=[ALLOWED[2]])

    grounded, notes = ground_screen_refs(screens, allowed=ALLOWED)

    assert [r.segment_id for r in grounded[position].source_refs] == [ALLOWED[2]]
    assert [note.index for note in notes] == [position]


def test_several_ungrounded_screens_are_all_recovered() -> None:
    screens = [
        screen("a", element_refs=[ALLOWED[0]]),
        screen("b", refs=[ALLOWED[1]]),
        screen("c", action_refs=[ALLOWED[2]]),
    ]

    grounded, notes = ground_screen_refs(screens, allowed=ALLOWED)

    assert [r.segment_id for r in grounded[0].source_refs] == [ALLOWED[0]]
    assert [r.segment_id for r in grounded[1].source_refs] == [ALLOWED[1]]
    assert [r.segment_id for r in grounded[2].source_refs] == [ALLOWED[2]]
    assert [note.index for note in notes] == [0, 2]


def test_a_repeated_observation_contributes_every_record_of_the_screen() -> None:
    """One screen visited twice has two records, and both are evidence of it."""
    screens = [screen("product-page", element_refs=[ALLOWED[3]])]

    grounded, _ = ground_screen_refs(
        screens,
        screen_keys=["product"],
        observations={"product": [ALLOWED[1], ALLOWED[0]]},
        allowed=ALLOWED,
    )

    assert [r.segment_id for r in grounded[0].source_refs] == [ALLOWED[0], ALLOWED[1]]


def test_positions_without_a_key_still_fall_back_to_children() -> None:
    """A draft with more screens than keys is not a reason to lose a citation."""
    screens = [
        screen("a", element_refs=[ALLOWED[0]]),
        screen("b", element_refs=[ALLOWED[1]]),
    ]

    grounded, notes = ground_screen_refs(
        screens,
        screen_keys=["only-one"],
        observations={"only-one": [ALLOWED[2]]},
        allowed=ALLOWED,
    )

    assert [r.segment_id for r in grounded[0].source_refs] == [ALLOWED[2]]
    assert [r.segment_id for r in grounded[1].source_refs] == [ALLOWED[1]]
    assert [note.source for note in notes] == ["observation", "children"]


# --- 6. the captured failure, replayed -------------------------------------------


def test_the_recorded_failure_is_recovered_and_revalidates() -> None:
    """The real draft from run 6824faa4, reduced to its reported shape.

    Sixty-four elements are not needed to reproduce it; what matters is that
    the screen cites nothing and its children cite valid segments, which is
    exactly what the capture shows.
    """
    from app.core.errors import TraceabilityError
    from app.flow.staged import FlowDraft
    from app.flow.traceability import Origin, validate_traceability

    data = {
        "schema_version": 1,
        "name": "Reconstructed flow",
        "screens": [
            {
                "screen_id": "product-page",
                "name": "Product page",
                "elements": [
                    {
                        "element_id": f"el-{i}",
                        "label": f"Control {i}",
                        "element_type": "button",
                        "source_refs": [ref(ALLOWED[i % 3])],
                    }
                    for i in range(6)
                ],
                "actions": [],
                "source_refs": [],
            }
        ],
        "source_refs": [ref(ALLOWED[0])],
    }
    draft = FlowDraft.model_validate(data)

    with pytest.raises(TraceabilityError) as exc:
        validate_traceability(draft.to_flow(), set(ALLOWED), origin=Origin.AI_GENERATED)
    assert exc.value.details["problems"][0]["kind"] == "missing_refs"

    screens, notes = ground_screen_refs(draft.screens, allowed=ALLOWED)
    repaired = FlowDraft.model_validate(draft.model_copy(update={"screens": screens}).model_dump())
    report = validate_traceability(repaired.to_flow(), set(ALLOWED), origin=Origin.AI_GENERATED)

    assert report.ok
    assert notes[0].source == "children"
    assert len(notes[0].segment_ids) == 3
