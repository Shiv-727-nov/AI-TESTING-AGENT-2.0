"""An edge may only cite an action of *its own* from-screen.

Pinned on a real failure that the previous navigation fix did not cover. That
fix split navigation into its own stage and constrained `action_id` to the IDs
the draft declared — but `app.flow.staged.FlowDraft.action_ids()` flattens them
across every screen, and its docstring said why:

    "Flattened across screens because that is the granularity a JSON Schema
     `enum` can express."

That premise was wrong, and the run proved the gap:

    HTTP 502 — staged output did not assemble into a valid flow
    purpose: flow_transcript_navigation
    navigation[5].action_id 'change_address' does not match any action on
    screen 'review_order_screen'

`change_address` was a real action on a real screen — the address screen — so
every ID in the flat enum was legal and constrained decoding had no reason to
refuse it. Only `Flow._check_references` could catch it, after the call was paid
for.

A `oneOf` over one variant per screen *does* express the relationship. Each
variant pins `from_screen_id` to a single screen and narrows `action_id` to that
screen's own actions — null-only for a screen with no actions. The validator
stays as the second line of defence.

No provider is called and no key is read.
"""

import uuid
from typing import Any

import pytest
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.core.errors import LLMError
from app.flow.prompt import (
    TRANSCRIPT_NAVIGATION_PROMPT_VERSION,
    TRANSCRIPT_NAVIGATION_SYSTEM_PROMPT,
    render_declared_screens,
)
from app.flow.service import TRANSCRIPT_NAVIGATION_PURPOSE
from app.flow.staged import FlowDraft, build_navigation_model
from app.flow.transcript import build_transcript_navigation_model
from app.llm.gemini import gemini_response_schema
from app.models import FlowVersion
from app.schemas.flow import Flow, NavigationEdge
from tests.test_flow_transcript import (
    calls_of,
    chunk_segments,
    english_segments,
    seed_transcript,
    stored_flow,
    transcript_service,
)
from tests.transcript_flow_fixtures import (
    ENGLISH_FINDINGS,
    batch_for,
    empty_batch,
    merged_evidence,
    navigation_for,
    ref,
)

# --- the exact case -----------------------------------------------------------------

#: The two screens and their real owners, as the run had them. `change_address`
#: belongs to the address screen; the failing edge left `review_order_screen`.
ADDRESS_SCREEN = "address_screen"
REVIEW_SCREEN = "review_order_screen"
EMPTY_SCREEN = "confirmation_screen"

CHANGE_ADDRESS = "change_address"
SUBMIT_ADDRESS = "submit_address"
APPLY_COUPON = "apply_coupon"

SEG = "seg_3baa5a_0015"


def action(action_id: str, description: str) -> dict[str, Any]:
    return {
        "action_id": action_id,
        "description": description,
        "source_refs": [ref(SEG)],
    }


def draft_data() -> dict[str, Any]:
    """Three screens: one with two actions, one with one, one with none."""
    return {
        "schema_version": 1,
        "name": "ShopSphere Flow",
        "entry_screen_id": ADDRESS_SCREEN,
        "screens": [
            {
                "screen_id": ADDRESS_SCREEN,
                "name": "Checkout: Address",
                "actions": [
                    action(CHANGE_ADDRESS, "Change the delivery address."),
                    action(SUBMIT_ADDRESS, "Submit the address."),
                ],
                "source_refs": [ref(SEG)],
            },
            {
                "screen_id": REVIEW_SCREEN,
                "name": "Review Order",
                "actions": [action(APPLY_COUPON, "Apply a coupon code.")],
                "source_refs": [ref(SEG)],
            },
            {
                "screen_id": EMPTY_SCREEN,
                "name": "Order Confirmation",
                "source_refs": [ref(SEG)],
            },
        ],
        "source_refs": [ref(SEG)],
    }


def the_draft() -> FlowDraft:
    return FlowDraft.model_validate(draft_data())


def edge(
    from_screen: str,
    to_screen: str,
    action_id: str | None = None,
    *,
    segment_id: str = SEG,
) -> dict[str, Any]:
    """One edge. `segment_id` is overridable so an end-to-end test can cite a
    segment that actually belongs to the seeded document."""
    return {
        "from_screen_id": from_screen,
        "to_screen_id": to_screen,
        "action_id": action_id,
        "source_refs": [ref(segment_id)],
    }


#: `navigation[5]` from the real run: the review screen citing the address
#: screen's action.
FAILING_EDGE = edge(REVIEW_SCREEN, ADDRESS_SCREEN, CHANGE_ADDRESS)


# --- 1. which screen owned it, and why the old schema allowed it ---------------------


def test_change_address_belongs_to_the_address_screen_not_the_review_screen() -> None:
    """The ownership the error message was complaining about."""
    by_screen = the_draft().actions_by_screen()

    assert by_screen[ADDRESS_SCREEN] == [CHANGE_ADDRESS, SUBMIT_ADDRESS]
    assert by_screen[REVIEW_SCREEN] == [APPLY_COUPON]
    assert by_screen[EMPTY_SCREEN] == []
    assert CHANGE_ADDRESS not in by_screen[REVIEW_SCREEN]


def test_the_previous_schema_pooled_actions_across_every_screen() -> None:
    """Why it was representable: one global enum, so every ID was legal.

    `build_navigation_model` is the walkthrough path's builder and is unchanged;
    this asserts the limitation it still has, which is why the transcript path
    needed its own.
    """
    draft = the_draft()
    pooled = build_navigation_model(draft.screen_ids(), draft.action_ids())

    sent = gemini_response_schema(pooled)["$defs"]["DeclaredNavigationEdge"]
    assert sent["properties"]["action_id"]["anyOf"][0]["enum"] == [
        CHANGE_ADDRESS,
        SUBMIT_ADDRESS,
        APPLY_COUPON,
    ], "one pool for every screen"

    # And so the failing edge validated cleanly.
    pooled.model_validate({"navigation": [FAILING_EDGE]})


# --- 2. the regression --------------------------------------------------------------


def test_an_action_from_another_screen_is_unrepresentable() -> None:
    """The exact failure, now rejected at the structured-output boundary."""
    model = build_transcript_navigation_model(the_draft().screens)

    with pytest.raises(ValidationError) as exc:
        model.model_validate({"navigation": [FAILING_EDGE]})

    assert CHANGE_ADDRESS in str(exc.value)


def test_the_schema_scopes_each_variant_to_one_screens_actions() -> None:
    """The mechanism: one `oneOf` branch per screen, each with its own enum."""
    model = build_transcript_navigation_model(the_draft().screens)
    sent = gemini_response_schema(model)

    variants = {
        definition["properties"]["from_screen_id"]["enum"][0]: definition["properties"]
        for name, definition in sent["$defs"].items()
        if name.startswith("NavigationFrom_")
    }
    assert set(variants) == {ADDRESS_SCREEN, REVIEW_SCREEN, EMPTY_SCREEN}

    assert variants[ADDRESS_SCREEN]["action_id"]["anyOf"][0]["enum"] == [
        CHANGE_ADDRESS,
        SUBMIT_ADDRESS,
    ]
    assert variants[REVIEW_SCREEN]["action_id"]["anyOf"][0]["enum"] == [APPLY_COUPON]
    assert variants[EMPTY_SCREEN]["action_id"] == {
        "title": "Action Id",
        "type": "null",
    }, "a screen with no actions can only use null"

    # The edges are a closed choice between those variants. Sent as `anyOf`:
    # `app.llm.gemini._reduce` rewrites the `oneOf` Pydantic emits for a
    # discriminated union, because `google.genai.types.Schema` has an `any_of`
    # field and no `one_of` and refuses the latter. The variants are mutually
    # exclusive by their pinned `from_screen_id`, so the choice is unchanged.
    assert len(sent["properties"]["navigation"]["items"]["anyOf"]) == 3
    assert "oneOf" not in sent["properties"]["navigation"]["items"]


def test_the_mapping_is_exact_for_every_screen() -> None:
    """Asserted against the draft rather than against a hand-written list."""
    draft = the_draft()
    model = build_transcript_navigation_model(draft.screens)
    sent = gemini_response_schema(model)

    for name, definition in sent["$defs"].items():
        if not name.startswith("NavigationFrom_"):
            continue
        screen_id = definition["properties"]["from_screen_id"]["enum"][0]
        expected = draft.actions_by_screen()[screen_id]
        found = definition["properties"]["action_id"]
        if expected:
            assert found["anyOf"][0]["enum"] == expected, screen_id
        else:
            assert found["type"] == "null", screen_id


def test_the_correct_screens_own_action_is_accepted() -> None:
    """The constraint must not make legal edges unrepresentable."""
    model = build_transcript_navigation_model(the_draft().screens)

    plan = model.model_validate(
        {
            "navigation": [
                edge(ADDRESS_SCREEN, REVIEW_SCREEN, SUBMIT_ADDRESS),
                edge(REVIEW_SCREEN, EMPTY_SCREEN, APPLY_COUPON),
            ]
        }
    )

    assert [e.action_id for e in plan.navigation] == [SUBMIT_ADDRESS, APPLY_COUPON]


def test_a_null_action_is_accepted_from_any_screen() -> None:
    """An automatic redirect has no trigger, from a screen with actions or without."""
    model = build_transcript_navigation_model(the_draft().screens)

    plan = model.model_validate(
        {
            "navigation": [
                edge(ADDRESS_SCREEN, REVIEW_SCREEN, None),
                edge(EMPTY_SCREEN, ADDRESS_SCREEN, None),
            ]
        }
    )

    assert all(e.action_id is None for e in plan.navigation)


def test_a_screen_with_no_actions_cannot_cite_any_action() -> None:
    """Null-only, which is the strictly honest constraint."""
    model = build_transcript_navigation_model(the_draft().screens)

    for borrowed in (CHANGE_ADDRESS, SUBMIT_ADDRESS, APPLY_COUPON):
        with pytest.raises(ValidationError):
            model.model_validate({"navigation": [edge(EMPTY_SCREEN, ADDRESS_SCREEN, borrowed)]})


def test_an_action_that_no_screen_declared_is_still_unrepresentable() -> None:
    """The previous regression stays fixed: an invented ID is refused too."""
    model = build_transcript_navigation_model(the_draft().screens)

    with pytest.raises(ValidationError):
        model.model_validate(
            {"navigation": [edge(ADDRESS_SCREEN, REVIEW_SCREEN, "invented-action")]}
        )


def test_an_undeclared_screen_is_still_unrepresentable() -> None:
    model = build_transcript_navigation_model(the_draft().screens)

    with pytest.raises(ValidationError):
        model.model_validate({"navigation": [edge("ghost_screen", ADDRESS_SCREEN, None)]})
    with pytest.raises(ValidationError):
        model.model_validate({"navigation": [edge(ADDRESS_SCREEN, "ghost_screen", None)]})


# --- 3. shape and edge cases ---------------------------------------------------------


def test_one_screen_needs_no_discriminator() -> None:
    """A single-screen draft still builds, and still scopes its actions."""
    single = [FlowDraft.model_validate(draft_data()).screens[0]]
    model = build_transcript_navigation_model(single)

    model.model_validate({"navigation": [edge(ADDRESS_SCREEN, ADDRESS_SCREEN, CHANGE_ADDRESS)]})
    with pytest.raises(ValidationError):
        model.model_validate({"navigation": [edge(ADDRESS_SCREEN, ADDRESS_SCREEN, APPLY_COUPON)]})


def test_no_screens_is_a_caller_bug() -> None:
    with pytest.raises(ValueError, match="no declared screens"):
        build_transcript_navigation_model([])


def test_two_screens_may_share_an_action_id() -> None:
    """`action_id` is unique only within a screen, so the same name may recur."""
    data = draft_data()
    data["screens"][1]["actions"] = [action(SUBMIT_ADDRESS, "Confirm the order.")]
    model = build_transcript_navigation_model(FlowDraft.model_validate(data).screens)

    model.model_validate({"navigation": [edge(ADDRESS_SCREEN, REVIEW_SCREEN, SUBMIT_ADDRESS)]})
    model.model_validate({"navigation": [edge(REVIEW_SCREEN, EMPTY_SCREEN, SUBMIT_ADDRESS)]})
    with pytest.raises(ValidationError):
        model.model_validate({"navigation": [edge(REVIEW_SCREEN, EMPTY_SCREEN, CHANGE_ADDRESS)]})


def test_the_narrowed_types_do_not_leak_into_the_stored_artifact() -> None:
    """`assemble_flow` re-validates edges as the plain contract."""
    from app.flow.staged import assemble_flow

    draft = the_draft()
    model = build_transcript_navigation_model(draft.screens)
    plan = model.model_validate(
        {"navigation": [edge(ADDRESS_SCREEN, REVIEW_SCREEN, SUBMIT_ADDRESS)]}
    )

    flow = assemble_flow(draft, plan)

    assert type(flow.navigation[0]) is NavigationEdge
    assert flow.navigation[0].action_id == SUBMIT_ADDRESS
    assert [r.segment_id for r in flow.navigation[0].source_refs] == [SEG]


# --- 4. the validator is still the second defence -----------------------------------


def test_the_cross_reference_validator_still_rejects_the_failing_edge() -> None:
    """Defence in depth: the schema prevents it, `Flow` still refuses it.

    This is the check that caught the real failure. It must keep working for
    anything that reaches `Flow` by another route — a hand-built artifact, a
    provider that ignored the narrowing, a future caller.
    """
    data = draft_data()
    flow_data = {**data, "navigation": [FAILING_EDGE], "rules": []}

    with pytest.raises(ValidationError, match="does not match any action on screen"):
        Flow.model_validate(flow_data)


def test_the_validator_accepts_the_same_edge_from_its_owning_screen() -> None:
    data = draft_data()
    flow_data = {
        **data,
        "navigation": [edge(ADDRESS_SCREEN, REVIEW_SCREEN, CHANGE_ADDRESS)],
        "rules": [],
    }

    flow = Flow.model_validate(flow_data)

    assert flow.navigation[0].action_id == CHANGE_ADDRESS


# --- 5. the prompt ------------------------------------------------------------------


def test_the_catalogue_groups_actions_under_their_owning_screen() -> None:
    """Not a flat list: ownership has to be visible, which is question 7's point."""
    rendered = render_declared_screens(the_draft().screens)

    assert f"actions available to an edge leaving {ADDRESS_SCREEN}" in rendered
    assert f"actions available to an edge leaving {REVIEW_SCREEN}" in rendered
    assert "no actions declared on this screen" in rendered

    # `change_address` must appear under the address screen and nowhere near the
    # review screen's heading.
    address_block = rendered.split(f"[{REVIEW_SCREEN}]")[0]
    review_block = rendered.split(f"[{REVIEW_SCREEN}]")[1]
    assert CHANGE_ADDRESS in address_block
    assert CHANGE_ADDRESS not in review_block


def test_the_prompt_forbids_borrowing_another_screens_action() -> None:
    prompt = TRANSCRIPT_NAVIGATION_SYSTEM_PROMPT

    assert TRANSCRIPT_NAVIGATION_PROMPT_VERSION >= 2
    assert "belongs to exactly one screen" in prompt
    assert "Borrowing a neighbouring screen's action" in prompt


# --- 6. the whole path, offline ------------------------------------------------------


def transcript_setup(
    db_session: Session, project_id: uuid.UUID
) -> tuple[list[Any], dict[str, Any], list[str]]:
    """A one-chunk run whose draft has two screens with different actions."""
    segments = english_segments()
    seed_transcript(db_session, project_id, segments)
    chunks = chunk_segments(segments)
    first_ids = [s.segment_id for s in chunks[0].segments]
    batches = [
        batch_for(first_ids, ENGLISH_FINDINGS[:3]) if index == 0 else empty_batch()
        for index, _ in enumerate(chunks)
    ]
    evidence = merged_evidence(batches)

    draft = {
        "schema_version": 1,
        "name": "ShopSphere Flow",
        "entry_screen_id": ADDRESS_SCREEN,
        "screens": [
            {
                "screen_id": ADDRESS_SCREEN,
                "name": "Checkout: Address",
                "actions": [
                    {
                        "action_id": CHANGE_ADDRESS,
                        "description": "Change the delivery address.",
                        "source_refs": [ref(first_ids[0])],
                    }
                ],
                "source_refs": [ref(first_ids[0])],
            },
            {
                "screen_id": REVIEW_SCREEN,
                "name": "Review Order",
                "source_refs": [ref(first_ids[1])],
            },
        ],
        "rules": [
            {
                "rule_id": f"rule-{item.evidence_id}",
                "description": item.normalized_statement,
                "source_refs": [ref(s) for s in sorted(item.segment_ids)],
            }
            for item in evidence
        ],
        "source_refs": [ref(first_ids[0])],
    }
    return batches, draft, first_ids


def test_the_stage_is_given_the_screen_scoped_schema(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Wired: the schema the navigation call requests is the scoped one."""
    batches, draft, first_ids = transcript_setup(db_session, project_id)
    service = transcript_service(
        *batches,
        draft,
        navigation_for(
            [edge(ADDRESS_SCREEN, REVIEW_SCREEN, CHANGE_ADDRESS, segment_id=first_ids[0])]
        ),
        attempts=0,
    )

    result = service.reconstruct(db_session, project_id=project_id)

    navigation = calls_of(service)[-1]
    assert navigation.purpose == TRANSCRIPT_NAVIGATION_PURPOSE
    variants = {
        definition["properties"]["from_screen_id"]["enum"][0]: definition["properties"]["action_id"]
        for name, definition in gemini_response_schema(navigation.schema)["$defs"].items()
        if name.startswith("NavigationFrom_")
    }
    assert variants[ADDRESS_SCREEN]["anyOf"][0]["enum"] == [CHANGE_ADDRESS]
    assert variants[REVIEW_SCREEN]["type"] == "null", "review declared no actions"

    flow = stored_flow(db_session, result)
    assert flow.navigation[0].action_id == CHANGE_ADDRESS
    assert [r.segment_id for r in flow.navigation[0].source_refs] == [first_ids[0]]
    assert result.traceability.ok is True


def test_the_borrowed_action_fails_the_run_without_an_automatic_repair(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """If it arrives anyway it is rejected at the seam, and nothing more is bought.

    With `flow_repair_attempts=0` the failure propagates instead of paying for
    another generation — which is what kept the real failure to one paid call.
    """
    batches, draft, first_ids = transcript_setup(db_session, project_id)
    service = transcript_service(
        *batches,
        draft,
        navigation_for(
            [edge(REVIEW_SCREEN, ADDRESS_SCREEN, CHANGE_ADDRESS, segment_id=first_ids[0])]
        ),
        attempts=0,
    )

    with pytest.raises(LLMError) as exc:
        service.reconstruct(db_session, project_id=project_id)

    assert "did not validate against the requested schema" in str(exc.value)
    purposes = [c.purpose for c in calls_of(service)]
    assert purposes.count(TRANSCRIPT_NAVIGATION_PURPOSE) == 1, "no repair was bought"
    assert db_session.query(FlowVersion).count() == 0, "nothing persisted"
