"""Canonical action IDs, then navigation constrained to them.

Pinned on a real failure. A controlled English transcript run through Vertex AI
succeeded at the provider — 6,010 in, 4,468 out, `stop_reason: STOP` — and the
application then rejected the output:

    navigation[5].action_id 'change-address'
    does not match any action on screen 'checkout-delivery'

The capture shows exactly what happened. The model declared **seven screens with
zero actions between them**, correctly left `action_id` null on five of six
edges, and on the sixth reached for a semantically plausible name instead:
`change-address`, a concept the conversation genuinely contains ("can they
change the address without losing the cart?") but which was never declared as an
`Action`.

Nothing at the provider could have stopped it. The transcript path asked for a
whole `Flow` in one call, and in the static `Flow` schema
`NavigationEdge.action_id` is a plain nullable string — JSON Schema cannot say
"must be one of the action IDs you declare elsewhere in this same document". The
cross-reference rule existed only in the Pydantic validator, i.e. *after* the
call was paid for.

So the stage is split: screens/elements/actions/rules first, then navigation
against `build_navigation_model`, whose enums are built from the IDs the first
stage actually produced. The rule moves from "checked afterwards" to
"unrepresentable".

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
    FlowPromptContext,
    build_transcript_navigation_prompt,
    render_declared_screens,
)
from app.flow.service import (
    TRANSCRIPT_EXTRACT_PURPOSE,
    TRANSCRIPT_FLOW_PURPOSE,
    TRANSCRIPT_NAVIGATION_PURPOSE,
    TRANSCRIPT_NAVIGATION_REPAIR_PURPOSE,
)
from app.flow.staged import FlowDraft, assemble_flow, build_navigation_model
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
    draft_for,
    empty_batch,
    merged_evidence,
    navigation_for,
    ref,
    transcript_navigation,
)

# --- the exact failing shape, reproduced ------------------------------------------

#: The screens the real run declared, in its own order.
FAILING_SCREENS: tuple[str, ...] = (
    "product-detail",
    "checkout-address",
    "checkout-delivery",
    "checkout-review",
    "checkout-payment",
    "checkout-confirmation",
    "email-verification",
)

#: The reference it invented, on the screen it invented it for.
HALLUCINATED_ACTION_ID = "change-address"
HALLUCINATED_FROM_SCREEN = "checkout-delivery"


def failing_edge(segment_id: str = "seg_x_0001") -> dict[str, Any]:
    """`navigation[5]` from the real run, verbatim in shape."""
    return {
        "from_screen_id": HALLUCINATED_FROM_SCREEN,
        "to_screen_id": "checkout-address",
        "action_id": HALLUCINATED_ACTION_ID,
        "source_refs": [ref(segment_id)],
    }


def test_the_static_flow_schema_could_not_have_prevented_it() -> None:
    """Why this was a schema problem and not a prompting one.

    `action_id` reaches the provider as `string | null`. Constrained decoding was
    free to emit anything, so the invented reference was never a deviation from
    the schema it was given — which is why no amount of prompt text could have
    been relied on to stop it.
    """
    action_id = gemini_response_schema(Flow)["$defs"]["NavigationEdge"]["properties"]["action_id"]

    assert action_id["anyOf"] == [{"type": "string"}, {"type": "null"}]
    assert "enum" not in str(action_id), "nothing constrains it to declared actions"


def test_the_invented_reference_is_unrepresentable_with_no_declared_actions() -> None:
    """The regression, at the schema: zero actions means `action_id` is null-only.

    This is the real run's situation exactly — seven screens, no actions — and in
    it `change-address` is not a value the model can return.
    """
    model = build_navigation_model(FAILING_SCREENS, [])

    sent = gemini_response_schema(model)["$defs"]["DeclaredNavigationEdge"]["properties"]
    assert sent["action_id"] == {"title": "Action Id", "type": "null"}, (
        "with nothing legal to cite, the only legal value is null"
    )

    with pytest.raises(ValidationError) as exc:
        model.model_validate({"navigation": [failing_edge()]})
    assert "none_required" in str(exc.value)


def test_an_undeclared_reference_is_unrepresentable_even_when_actions_exist() -> None:
    """An enum of the real IDs, so a plausible-sounding name is still refused."""
    model = build_navigation_model(FAILING_SCREENS, ["submit-address", "select-delivery-method"])

    sent = gemini_response_schema(model)["$defs"]["DeclaredNavigationEdge"]["properties"]
    assert sent["action_id"]["anyOf"][0]["enum"] == [
        "submit-address",
        "select-delivery-method",
    ]

    with pytest.raises(ValidationError):
        model.model_validate({"navigation": [failing_edge()]})


def test_an_undeclared_screen_is_unrepresentable_too() -> None:
    """The same mechanism covers `from_screen_id` and `to_screen_id`."""
    model = build_navigation_model(FAILING_SCREENS, [])

    with pytest.raises(ValidationError):
        model.model_validate(
            {
                "navigation": [
                    {
                        "from_screen_id": "checkout-delivery",
                        "to_screen_id": "invented-screen",
                        "action_id": None,
                        "source_refs": [ref("seg_x_0001")],
                    }
                ]
            }
        )


def test_valid_navigation_still_works() -> None:
    """The constraint must not make legal edges unrepresentable."""
    model = build_navigation_model(FAILING_SCREENS, ["submit-address"])

    plan = model.model_validate(
        {
            "navigation": [
                {
                    "from_screen_id": "checkout-address",
                    "to_screen_id": "checkout-delivery",
                    "action_id": "submit-address",
                    "source_refs": [ref("seg_x_0001")],
                },
                {
                    "from_screen_id": "checkout-delivery",
                    "to_screen_id": "checkout-review",
                    "action_id": None,
                    "condition": "Delivery method selected.",
                    "source_refs": [ref("seg_x_0002")],
                },
            ]
        }
    )

    assert len(plan.navigation) == 2
    assert plan.navigation[0].action_id == "submit-address"
    assert plan.navigation[1].action_id is None, "a null trigger is still legal"
    assert plan.navigation[1].condition == "Delivery method selected."


def test_the_narrowed_types_do_not_leak_into_the_stored_artifact() -> None:
    """`assemble_flow` re-validates edges as the plain contract."""
    model = build_navigation_model(("a", "b"), ["go"])
    plan = model.model_validate(
        {
            "navigation": [
                {
                    "from_screen_id": "a",
                    "to_screen_id": "b",
                    "action_id": "go",
                    "source_refs": [ref("seg_x_0001")],
                }
            ]
        }
    )
    draft = FlowDraft.model_validate(
        {
            "schema_version": 1,
            "name": "f",
            "entry_screen_id": "a",
            "screens": [
                {
                    "screen_id": "a",
                    "name": "A",
                    "actions": [
                        {
                            "action_id": "go",
                            "description": "Go to B.",
                            "source_refs": [ref("seg_x_0001")],
                        }
                    ],
                    "source_refs": [ref("seg_x_0001")],
                },
                {"screen_id": "b", "name": "B", "source_refs": [ref("seg_x_0002")]},
            ],
            "source_refs": [ref("seg_x_0001")],
        }
    )

    flow = assemble_flow(draft, plan)

    assert type(flow.navigation[0]) is NavigationEdge
    assert flow.navigation[0].action_id == "go"


# --- the validator is still there --------------------------------------------------


def test_the_cross_reference_validator_is_not_weakened() -> None:
    """Defence in depth: the schema prevents it, the contract still rejects it.

    The narrowed schema is what stops the model producing the value; this is what
    stops anything else — a hand-built artifact, a future caller, a provider that
    ignored the narrowing — persisting it.
    """
    with pytest.raises(ValidationError, match="does not match any action on screen"):
        Flow.model_validate(
            {
                "schema_version": 1,
                "name": "f",
                "entry_screen_id": HALLUCINATED_FROM_SCREEN,
                "screens": [
                    {
                        "screen_id": HALLUCINATED_FROM_SCREEN,
                        "name": "Checkout: Delivery",
                        "source_refs": [ref("seg_x_0001")],
                    },
                    {
                        "screen_id": "checkout-address",
                        "name": "Checkout: Address",
                        "source_refs": [ref("seg_x_0002")],
                    },
                ],
                "navigation": [failing_edge()],
                "source_refs": [ref("seg_x_0001")],
            }
        )


# --- the prompt the navigation stage reads -----------------------------------------


def test_the_catalogue_names_every_declared_action_and_flags_the_empty_screens() -> None:
    """A screen with no actions says so, because that is the case that went wrong."""
    draft = FlowDraft.model_validate(
        {
            "schema_version": 1,
            "name": "f",
            "screens": [
                {
                    "screen_id": "checkout-address",
                    "name": "Checkout: Address",
                    "actions": [
                        {
                            "action_id": "submit-address",
                            "description": "Submit the address.",
                            "source_refs": [ref("seg_x_0001")],
                        }
                    ],
                    "source_refs": [ref("seg_x_0001")],
                },
                {
                    "screen_id": HALLUCINATED_FROM_SCREEN,
                    "name": "Checkout: Delivery",
                    "source_refs": [ref("seg_x_0002")],
                },
            ],
            "source_refs": [ref("seg_x_0001")],
        }
    )

    rendered = render_declared_screens(draft.screens)

    assert "action_id: submit-address" in rendered
    assert "no actions declared" in rendered
    assert HALLUCINATED_ACTION_ID not in rendered


def test_the_navigation_prompt_carries_the_catalogue_and_not_the_segments() -> None:
    """It picks IDs from a closed list; it does not re-read the transcript."""
    segments = english_segments()
    evidence = merged_evidence([batch_for([s.segment_id for s in segments], ENGLISH_FINDINGS[:3])])
    draft = FlowDraft.model_validate(draft_for(evidence))

    prompt = build_transcript_navigation_prompt(
        FlowPromptContext(project_name="p"),
        evidence,
        screens=draft.screens,
        segment_ids=[s.segment_id for s in segments],
    )

    assert prompt.prompt_version == TRANSCRIPT_NAVIGATION_PROMPT_VERSION
    assert "SCREENS AND THEIR DECLARED ACTIONS" in prompt.user
    for screen in draft.screens:
        assert screen.screen_id in prompt.user
    assert "action_id" in prompt.system
    assert "leave" in prompt.system and "null" in prompt.system


# --- the whole path, end to end ----------------------------------------------------


def transcript_run(
    db_session: Session,
    project_id: uuid.UUID,
    *,
    navigation: dict[str, Any] | None = None,
) -> tuple[Any, Any, list[Any]]:
    """A one-chunk transcript run with a scripted draft and navigation."""
    segments = english_segments()
    seed_transcript(db_session, project_id, segments)
    chunks = chunk_segments(segments)
    batches = [
        batch_for([s.segment_id for s in chunk.segments], ENGLISH_FINDINGS[:3])
        if index == 0
        else empty_batch()
        for index, chunk in enumerate(chunks)
    ]
    evidence = merged_evidence(batches)
    draft = draft_for(evidence)
    service = transcript_service(*batches, draft, navigation or navigation_for(), attempts=0)
    result = service.reconstruct(db_session, project_id=project_id)
    return service, result, evidence


def test_the_navigation_stage_sees_only_the_ids_the_draft_declared(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """The canonical IDs are generated once and handed forward."""
    service, _, evidence = transcript_run(db_session, project_id)

    calls = calls_of(service)
    synthesis, navigation = calls[-2], calls[-1]
    assert synthesis.purpose == TRANSCRIPT_FLOW_PURPOSE
    assert navigation.purpose == TRANSCRIPT_NAVIGATION_PURPOSE

    # The schema is narrowed per screen, not globally: one variant per declared
    # screen, each pinned to that screen.
    sent = gemini_response_schema(navigation.schema)
    declared = {s["screen_id"] for s in draft_for(evidence)["screens"]}
    variants = [
        definition
        for name, definition in sent["$defs"].items()
        if name.startswith("NavigationFrom_")
    ]
    pinned = {variant["properties"]["from_screen_id"]["enum"][0] for variant in variants}
    assert pinned == declared, "one variant per screen the draft declared"
    for variant in variants:
        assert len(variant["properties"]["from_screen_id"]["enum"]) == 1


def test_the_first_stage_is_never_asked_for_navigation(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Omitting the field is what stops edges being volunteered too early."""
    service, _, _ = transcript_run(db_session, project_id)

    synthesis = calls_of(service)[-2]
    assert synthesis.schema is FlowDraft
    assert "navigation" not in gemini_response_schema(FlowDraft)["properties"]
    assert "You do **not** write navigation here" in synthesis.system


def test_a_valid_edge_reaches_the_stored_flow_with_its_citation(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Traceability is unchanged: the edge keeps its `seg_...` reference."""
    segments = english_segments()
    seed_transcript(db_session, project_id, segments)
    chunks = chunk_segments(segments)
    batches = [
        batch_for([s.segment_id for s in chunk.segments], ENGLISH_FINDINGS[:3])
        if index == 0
        else empty_batch()
        for index, chunk in enumerate(chunks)
    ]
    evidence = merged_evidence(batches)
    draft = draft_for(evidence)
    screen_ids = [s["screen_id"] for s in draft["screens"]]
    cited = segments[0].segment_id
    edge = transcript_navigation(screen_ids[0], screen_ids[-1], cited)
    service = transcript_service(*batches, draft, navigation_for([edge]), attempts=0)

    result = service.reconstruct(db_session, project_id=project_id)

    flow = stored_flow(db_session, result)
    assert len(flow.navigation) == 1
    stored = flow.navigation[0]
    assert (stored.from_screen_id, stored.to_screen_id) == (screen_ids[0], screen_ids[-1])
    assert [r.segment_id for r in stored.source_refs] == [cited]
    assert result.traceability.ok is True


def test_a_hallucinated_reference_is_rejected_without_an_automatic_repair(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """If it somehow arrives anyway, the run fails safely and buys nothing more.

    The rejection now happens at the *seam* rather than in the contract: the
    narrowed schema is what the provider was asked for, so output carrying
    `change-address` does not validate against it and never becomes a
    `NavigationPlan` at all. That is one layer earlier than the real failure,
    which got as far as `Flow`'s cross-reference validator.

    With `flow_repair_attempts=0` the failure then propagates instead of buying
    another generation — which is what kept the real failure to a single paid
    call, and what must stay true for the next live test.
    """
    segments = english_segments()
    seed_transcript(db_session, project_id, segments)
    chunks = chunk_segments(segments)
    batches = [
        batch_for([s.segment_id for s in chunk.segments], ENGLISH_FINDINGS[:3])
        if index == 0
        else empty_batch()
        for index, chunk in enumerate(chunks)
    ]
    evidence = merged_evidence(batches)
    draft = draft_for(evidence)
    rogue = {
        "from_screen_id": draft["screens"][0]["screen_id"],
        "to_screen_id": draft["screens"][-1]["screen_id"],
        "action_id": HALLUCINATED_ACTION_ID,
        "source_refs": [ref(segments[0].segment_id)],
    }
    service = transcript_service(*batches, draft, navigation_for([rogue]), attempts=0)

    with pytest.raises(LLMError) as exc:
        service.reconstruct(db_session, project_id=project_id)

    # Rejected by the schema the stage asked for, before any artifact existed.
    assert isinstance(exc.value, LLMError)
    assert "did not validate against the requested schema" in str(exc.value)

    # And not repaired: no extra call was made after the navigation one.
    purposes = [c.purpose for c in calls_of(service)]
    assert purposes[-1] == TRANSCRIPT_NAVIGATION_PURPOSE
    assert purposes.count(TRANSCRIPT_NAVIGATION_PURPOSE) == 1
    assert TRANSCRIPT_NAVIGATION_REPAIR_PURPOSE not in purposes

    # Nothing was persisted.
    assert db_session.query(FlowVersion).count() == 0


def test_transcript_reconstruction_is_otherwise_intact(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Screens, actions, rules, citations and the extraction stages all survive."""
    service, result, _ = transcript_run(db_session, project_id)

    flow = stored_flow(db_session, result)
    assert flow.screens, "screens still reach the artifact"
    assert result.traceability.ok is True
    cited = {r.segment_id for r in flow.iter_source_refs()}
    assert cited, "every claim still carries its seg_... references"
    purposes = [c.purpose for c in calls_of(service)]
    assert purposes[0] == TRANSCRIPT_EXTRACT_PURPOSE
    assert purposes.count(TRANSCRIPT_FLOW_PURPOSE) == 1
    assert purposes.count(TRANSCRIPT_NAVIGATION_PURPOSE) == 1
