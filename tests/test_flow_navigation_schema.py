"""Navigation schema selection, across application sizes and failure modes.

Offline throughout. Schemas are built by the real builders and reduced by the
real `gemini_response_schema`, so every measurement describes a request that
would actually be posted — but nothing is posted and no provider is constructed.

The matrix is parameterized on `SIZES` rather than written around CampusOne:
screen count alone does not determine schema complexity, so the fixtures vary
screens, actions per screen and total transitions independently.
"""

import json
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from app.core.errors import LLMError
from app.diagnostics import diagnose
from app.flow.navigation_schema import (
    PROFILE_DETAIL_KEY,
    STRATEGY_DETAIL_KEY,
    NavigationStrategy,
    build_compact_navigation_model,
    plan_navigation_schema,
    run_with_schema_fallback,
)
from app.flow.staged import (
    NavigationPlan,
    assemble_flow,
    build_navigation_model,
    build_scoped_navigation_model,
)
from app.llm.base import REPAIRABLE_OUTPUT
from app.llm.gemini import gemini_response_schema
from app.llm.request_guard import (
    SCHEMA_BUDGETS,
    SchemaBudget,
    profile_response_schema,
    schema_budget_for,
)
from app.schemas.flow import Screen
from tests.factories import explicit

MODEL = "gemini-3-flash-preview"
SEG = "seg_c9376b_0001"


# --- fixtures: application sizes ---------------------------------------------------


def make_screens(count: int, *, actions_each: int = 2, prefix: str = "screen") -> list[Screen]:
    """`count` screens, each declaring `actions_each` uniquely named actions.

    Action IDs are namespaced per screen so a cross-screen citation is always a
    detectable error rather than an accidental collision.
    """
    return [
        Screen.model_validate(
            {
                "screen_id": f"{prefix}-{i:03d}",
                "name": f"Screen {i}",
                "actions": [
                    {
                        "action_id": f"{prefix}-{i:03d}-act-{j}",
                        "description": "generated",
                        "source_refs": [explicit(SEG)],
                    }
                    for j in range(actions_each)
                ],
                "source_refs": [explicit(SEG)],
            }
        )
        for i in range(count)
    ]


#: (label, screens, actions per screen). Deliberately varies both dimensions:
#: `wide-shallow` and `narrow-deep` have the *same* total action count and very
#: different screen counts, which is the case a screen-count rule gets wrong.
SIZES: list[tuple[str, int, int]] = [
    ("tiny", 1, 1),
    ("small", 3, 2),
    ("civicdesk-like", 9, 3),
    ("medium", 14, 2),
    ("campusone-like", 21, 2),
    ("wide-shallow", 30, 1),
    ("narrow-deep", 6, 5),
    ("large", 45, 3),
    ("very-large", 90, 2),
]

SIZE_IDS = [label for label, _, _ in SIZES]


@pytest.fixture(params=SIZES, ids=SIZE_IDS)
def sized_screens(request: pytest.FixtureRequest) -> list[Screen]:
    _, count, actions_each = request.param
    return make_screens(count, actions_each=actions_each)


def reduced(model: type[BaseModel]) -> dict[str, Any]:
    return gemini_response_schema(model)


def measure(model: type[BaseModel]) -> Any:
    return profile_response_schema(reduced(model))


# --- the compact schema is smaller, and stays smaller ----------------------------


def test_compact_is_smaller_than_scoped_at_every_size(sized_screens: list[Screen]) -> None:
    """Across the whole matrix, not just at 21 screens."""
    scoped = measure(build_scoped_navigation_model(sized_screens, require_source_refs=True))
    compact = measure(build_compact_navigation_model(sized_screens, require_source_refs=True))

    assert compact.byte_size <= scoped.byte_size
    assert compact.any_of_count <= scoped.any_of_count
    assert compact.enum_count <= scoped.enum_count


def test_compact_structure_is_constant_in_the_number_of_screens() -> None:
    """The scalability property, stated as a test rather than as a claim.

    The compact schema's *structure* does not grow with the flow's width — only
    its enum values do. That is what makes it safe for an application size this
    deployment has never seen.
    """
    profiles = [
        measure(build_compact_navigation_model(make_screens(n), require_source_refs=True))
        for n in (1, 9, 21, 45, 90, 200)
    ]

    assert len({p.any_of_count for p in profiles}) == 1, "branch count must not grow"
    assert len({p.enum_count for p in profiles}) == 1, "enum count must not grow"
    assert len({p.defs_count for p in profiles}) == 1
    assert len({p.max_depth for p in profiles}) == 1
    # Byte size does grow, because the enums list real IDs — but far slower than
    # the scoped schema, which adds structure per screen.
    scoped_200 = measure(build_scoped_navigation_model(make_screens(200), require_source_refs=True))
    assert profiles[-1].byte_size < scoped_200.byte_size / 10


def test_the_campusone_measurement_is_reduced_as_reported() -> None:
    """The headline numbers, pinned so the reported improvement cannot drift."""
    from tests.test_llm_request_guard import CAMPUSONE_SHAPE, screens_from

    screens = screens_from(CAMPUSONE_SHAPE)
    scoped = measure(build_scoped_navigation_model(screens, require_source_refs=True))
    compact = measure(build_compact_navigation_model(screens, require_source_refs=True))

    assert (scoped.byte_size, scoped.any_of_count, scoped.enum_count) == (28_594, 44, 64)
    assert compact.byte_size < 4_000
    assert compact.any_of_count <= 4
    assert compact.enum_count <= 6


def test_screen_count_alone_does_not_determine_complexity() -> None:
    """Why the strategy is chosen by measurement and not by a screen threshold.

    **Nine screens either way, and a different strategy.** Action density moves
    the serialized size independently of the branch count, so at the boundary
    the same screen count lands on both sides of it. A rule like "use compact
    above 20 screens" would get both of these wrong — one by sending a schema
    past what has been observed, the other by giving up the free decode-time
    guarantee it could have kept.
    """
    sparse = make_screens(9, actions_each=1)
    dense = make_screens(9, actions_each=2)

    sparse_profile = measure(build_scoped_navigation_model(sparse, require_source_refs=True))
    dense_profile = measure(build_scoped_navigation_model(dense, require_source_refs=True))

    assert sparse_profile.any_of_count == dense_profile.any_of_count, "branches follow screens"
    assert dense_profile.byte_size > sparse_profile.byte_size, "bytes follow action density"

    sparse_plan = plan_navigation_schema(sparse, require_source_refs=True, model_name=MODEL)
    dense_plan = plan_navigation_schema(dense, require_source_refs=True, model_name=MODEL)

    assert sparse_plan.primary.strategy is NavigationStrategy.SCOPED
    assert dense_plan.primary.strategy is NavigationStrategy.COMPACT


# --- strategy selection ----------------------------------------------------------


def test_a_small_flow_keeps_the_scoped_schema() -> None:
    """The stronger decode-time guarantee is kept whenever it is affordable."""
    plan = plan_navigation_schema(make_screens(5), require_source_refs=True, model_name=MODEL)

    assert plan.primary.strategy is NavigationStrategy.SCOPED
    assert plan.primary.within_budget
    assert "decode-time guarantee" in plan.reason


def test_a_campusone_sized_flow_switches_to_compact() -> None:
    from tests.test_llm_request_guard import CAMPUSONE_SHAPE, screens_from

    plan = plan_navigation_schema(
        screens_from(CAMPUSONE_SHAPE), require_source_refs=True, model_name=MODEL
    )

    assert plan.primary.strategy is NavigationStrategy.COMPACT
    assert plan.primary.within_budget, "the compact schema fits the observed bounds"
    assert "past an observed-safe bound" in plan.reason


def test_a_civicdesk_sized_flow_keeps_the_scoped_schema() -> None:
    """The control: the run the provider actually accepted must not change."""
    from tests.test_llm_request_guard import CIVICDESK_SHAPE, screens_from

    plan = plan_navigation_schema(
        screens_from(CIVICDESK_SHAPE), require_source_refs=True, model_name=MODEL
    )

    assert plan.primary.strategy is NavigationStrategy.SCOPED


def test_every_size_produces_a_usable_plan(sized_screens: list[Screen]) -> None:
    """No size in the matrix leaves the planner without something to send."""
    plan = plan_navigation_schema(sized_screens, require_source_refs=True, model_name=MODEL)

    assert plan.primary.model is not None
    assert issubclass(plan.primary.model, NavigationPlan)
    assert plan.reason
    json.dumps(plan.to_metrics()), "metrics must be JSON-safe for telemetry"


def test_a_very_large_flow_reports_that_compact_may_also_be_refused() -> None:
    """Honesty about the limit of the remedy.

    At some width even the compact schema's enums exceed what has been
    observed. The planner still sends the smaller candidate, and says that it
    may be refused rather than implying it is known to be acceptable.
    """
    plan = plan_navigation_schema(
        make_screens(400, actions_each=3), require_source_refs=True, model_name=MODEL
    )

    assert plan.primary.strategy is NavigationStrategy.COMPACT
    assert not plan.primary.within_budget
    assert "may also be refused" in plan.reason
    assert plan.fallback is None, "there is no smaller alternative to offer"


def test_a_forced_strategy_is_honoured_and_still_measured() -> None:
    screens = make_screens(5)

    forced = plan_navigation_schema(
        screens, require_source_refs=True, model_name=MODEL, force=NavigationStrategy.COMPACT
    )

    assert forced.primary.strategy is NavigationStrategy.COMPACT
    assert forced.primary.profile.byte_size > 0, "forcing does not skip measurement"
    assert "explicitly" in forced.reason


# --- provider capability extension point -----------------------------------------


def test_an_unknown_model_gets_the_generic_observations() -> None:
    assert schema_budget_for("some-future-model") is SCHEMA_BUDGETS[None]
    assert schema_budget_for(None) is SCHEMA_BUDGETS[None]


def test_a_per_model_budget_changes_the_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    """The extension point works without touching this module's logic.

    A model recorded as accepting more keeps the scoped schema at a size where
    the generic observations would have switched away from it.
    """
    from tests.test_llm_request_guard import CAMPUSONE_SHAPE, screens_from

    screens = screens_from(CAMPUSONE_SHAPE)
    assert (
        plan_navigation_schema(
            screens, require_source_refs=True, model_name="roomy-model"
        ).primary.strategy
        is NavigationStrategy.COMPACT
    )

    monkeypatch.setitem(
        SCHEMA_BUDGETS,
        "roomy-model",
        SchemaBudget(
            max_byte_size=100_000,
            max_any_of_count=200,
            max_enum_count=200,
            max_depth=40,
            notes=("hypothetical model with recorded headroom",),
        ),
    )

    plan = plan_navigation_schema(screens, require_source_refs=True, model_name="roomy-model")
    assert plan.primary.strategy is NavigationStrategy.SCOPED
    assert "hypothetical model with recorded headroom" in plan.budget_notes


def test_the_budget_notes_distinguish_observation_from_documentation() -> None:
    """`SchemaBudget` must not read as a vendor limit."""
    notes = " ".join(schema_budget_for(MODEL).notes).lower()

    assert "recorded provider success" in notes
    assert "not a measured limit" in notes


# --- bounded recovery from provider rejection ------------------------------------


def schema_rejection(field: str = "generation_config.response_json_schema") -> LLMError:
    """A 400 naming a request field, in the shape `app.llm.gemini` produces."""
    return LLMError(
        "provider rejected the request (400)",
        details={
            "provider": "gemini",
            "status_code": 400,
            "status": "INVALID_ARGUMENT",
            "provider_message": "the response schema is not supported",
            "field_violations": [{"field": field, "description": "unsupported"}],
        },
    )


def test_a_schema_rejection_falls_back_once_and_never_resends() -> None:
    """The core recovery contract: a different schema, exactly one retry."""
    plan = plan_navigation_schema(make_screens(5), require_source_refs=True, model_name=MODEL)
    assert plan.primary.strategy is NavigationStrategy.SCOPED

    sent: list[type[BaseModel]] = []

    def call(schema: type[BaseModel]) -> str:
        sent.append(schema)
        if len(sent) == 1:
            raise schema_rejection()
        return "ok"

    assert run_with_schema_fallback(plan, call) == "ok"
    assert len(sent) == 2
    assert sent[0] is not sent[1], "an unchanged request must never be resent"
    assert sent[1] is plan.fallback.model


def test_recovery_is_bounded_when_the_fallback_is_also_refused() -> None:
    plan = plan_navigation_schema(make_screens(5), require_source_refs=True, model_name=MODEL)
    attempts: list[str] = []

    def call(schema: type[BaseModel]) -> str:
        attempts.append(schema.__name__)
        raise schema_rejection()

    with pytest.raises(LLMError):
        run_with_schema_fallback(plan, call)

    assert len(attempts) == 2, "two attempts, then it propagates"


def test_a_compact_primary_has_no_fallback_to_spend() -> None:
    """Nothing is retried when there is no different schema to send."""
    from tests.test_llm_request_guard import CAMPUSONE_SHAPE, screens_from

    plan = plan_navigation_schema(
        screens_from(CAMPUSONE_SHAPE), require_source_refs=True, model_name=MODEL
    )
    calls: list[str] = []

    def call(schema: type[BaseModel]) -> str:
        calls.append(schema.__name__)
        raise schema_rejection()

    with pytest.raises(LLMError):
        run_with_schema_fallback(plan, call)

    assert len(calls) == 1


@pytest.mark.parametrize(
    "exc",
    [
        pytest.param(
            LLMError("rate limited", details={"status_code": 429, "status": "RESOURCE_EXHAUSTED"}),
            id="rate-limit",
        ),
        pytest.param(LLMError("truncated", details={"stop_reason": "MAX_TOKENS"}), id="truncation"),
        pytest.param(
            LLMError(
                "bad output",
                details={
                    "output_problems": [{"path": "navigation.0", "msg": "x"}],
                    REPAIRABLE_OUTPUT: True,
                },
                raw_output="{",
            ),
            id="repairable-output",
        ),
        pytest.param(
            LLMError("credentials", details={"status_code": 403, "status": "PERMISSION_DENIED"}),
            id="credentials",
        ),
    ],
)
def test_only_a_schema_shaped_rejection_triggers_a_fallback(exc: LLMError) -> None:
    """Not every failure is a schema problem, and most are not.

    A rate limit, a truncation, bad output and a credential rejection each have
    their own handling; swapping the schema would address none of them and would
    spend a call proving it.
    """
    plan = plan_navigation_schema(make_screens(5), require_source_refs=True, model_name=MODEL)
    calls: list[str] = []

    def call(schema: type[BaseModel]) -> str:
        calls.append(schema.__name__)
        raise exc

    with pytest.raises(LLMError):
        run_with_schema_fallback(plan, call)

    assert len(calls) == 1, "no fallback for a non-schema failure"


def test_a_400_naming_another_field_does_not_trigger_a_fallback() -> None:
    """Not every HTTP 400 is a schema-complexity problem."""
    plan = plan_navigation_schema(make_screens(5), require_source_refs=True, model_name=MODEL)
    calls: list[str] = []

    def call(schema: type[BaseModel]) -> str:
        calls.append(schema.__name__)
        raise schema_rejection(field="generation_config.temperature")

    with pytest.raises(LLMError):
        run_with_schema_fallback(plan, call)

    assert len(calls) == 1


def test_a_400_naming_no_field_still_falls_back() -> None:
    """The actual CampusOne case: the provider named nothing.

    With no field violation there is no evidence against the schema being the
    cause, and a compact alternative is cheap, so it is worth one attempt.
    """
    plan = plan_navigation_schema(make_screens(5), require_source_refs=True, model_name=MODEL)
    calls: list[str] = []

    def call(schema: type[BaseModel]) -> str:
        calls.append(schema.__name__)
        if len(calls) == 1:
            raise LLMError(
                "provider rejected the request (400)",
                details={"status_code": 400, "status": "INVALID_ARGUMENT"},
            )
        return "ok"

    assert run_with_schema_fallback(plan, call) == "ok"
    assert len(calls) == 2


# --- diagnostics persistence ------------------------------------------------------


def test_the_strategy_and_measurement_reach_the_sanitized_diagnostic() -> None:
    """Requirement: the selected strategy must be observable after a failure."""
    plan = plan_navigation_schema(make_screens(5), require_source_refs=True, model_name=MODEL)

    def call(schema: type[BaseModel]) -> str:
        raise schema_rejection()

    with pytest.raises(LLMError) as caught:
        run_with_schema_fallback(plan, call)

    details = caught.value.details
    assert details[STRATEGY_DETAIL_KEY] == NavigationStrategy.COMPACT, "the one actually sent"
    assert details[PROFILE_DETAIL_KEY]["any_of_count"] > 0

    evidence = diagnose(caught.value).to_ui_payload()["evidence"]
    assert evidence["navigation_schema_strategy"] == "compact"
    assert evidence["navigation_schema_profile"]["byte_size"] > 0
    assert "reason" in evidence["navigation_schema_profile"]


def test_the_stamped_diagnostic_carries_no_source_text() -> None:
    """The measurement is counts and a strategy name — nothing from a document."""
    plan = plan_navigation_schema(make_screens(5), require_source_refs=True, model_name=MODEL)

    def call(schema: type[BaseModel]) -> str:
        raise schema_rejection()

    with pytest.raises(LLMError) as caught:
        run_with_schema_fallback(plan, call)

    blob = json.dumps(diagnose(caught.value).to_ui_payload())
    assert SEG not in blob, "no segment id"
    assert "screen-00" not in blob, "no screen id"


def test_an_existing_strategy_detail_is_not_overwritten() -> None:
    plan = plan_navigation_schema(make_screens(5), require_source_refs=True, model_name=MODEL)

    def call(schema: type[BaseModel]) -> str:
        exc = schema_rejection()
        exc.details[STRATEGY_DETAIL_KEY] = "set-by-a-caller-that-knows-more"
        raise exc

    with pytest.raises(LLMError) as caught:
        run_with_schema_fallback(plan, call)

    assert caught.value.details[STRATEGY_DETAIL_KEY] == "set-by-a-caller-that-knows-more"


# --- semantics preserved under the compact schema --------------------------------


def flow_from(plan_json: dict[str, Any], screens: list[Screen], model: type[BaseModel]) -> Any:
    """Parse against the response schema, then assemble, as the service does."""
    from app.flow.staged import FlowDraft

    parsed = model.model_validate(plan_json)
    draft = FlowDraft.model_validate(
        {
            "name": "Generated",
            "screens": [s.model_dump(mode="json") for s in screens],
            "source_refs": [explicit(SEG)],
        }
    )
    return assemble_flow(draft, parsed)


def valid_edge(screens: list[Screen]) -> dict[str, Any]:
    return {
        "from_screen_id": screens[0].screen_id,
        "to_screen_id": screens[1].screen_id,
        "action_id": screens[0].actions[0].action_id,
        "source_refs": [explicit(SEG)],
    }


def test_a_valid_plan_assembles_under_the_compact_schema() -> None:
    screens = make_screens(3)
    model = build_compact_navigation_model(screens, require_source_refs=True)

    flow = flow_from({"navigation": [valid_edge(screens)]}, screens, model)

    edge = flow.navigation[0]
    assert edge.from_screen_id == "screen-000"
    assert edge.to_screen_id == "screen-001"
    assert edge.action_id == "screen-000-act-0"
    assert [ref.segment_id for ref in edge.source_refs] == [SEG]


def test_an_unknown_screen_id_is_rejected_not_silently_accepted() -> None:
    """Caught by the response schema's own enum, before parsing completes."""
    screens = make_screens(3)
    model = build_compact_navigation_model(screens, require_source_refs=True)
    edge = valid_edge(screens) | {"to_screen_id": "screen-does-not-exist"}

    with pytest.raises(ValidationError) as caught:
        model.model_validate({"navigation": [edge]})

    assert "to_screen_id" in str(caught.value)


def test_a_cross_screen_action_is_rejected_by_the_domain_contract() -> None:
    """The one guarantee compact mode moves, and where it moves to.

    The enum admits the ID — it is a real action — so the response parses. The
    refusal comes from `Flow._check_references`, after parsing, naming the
    offending edge. That is the deliberate trade, and it must not be silent.
    """
    screens = make_screens(3)
    model = build_compact_navigation_model(screens, require_source_refs=True)
    stolen = screens[2].actions[0].action_id
    edge = valid_edge(screens) | {"action_id": stolen}

    model.model_validate({"navigation": [edge]})  # the schema permits it

    with pytest.raises(ValidationError) as caught:
        flow_from({"navigation": [edge]}, screens, model)

    message = str(caught.value)
    assert "does not match any action" in message
    assert stolen in message
    assert screens[0].screen_id in message


def test_the_scoped_schema_still_refuses_that_same_edge_at_decode_time() -> None:
    """The control, so the difference between the two is pinned, not assumed."""
    screens = make_screens(3)
    scoped = build_scoped_navigation_model(screens, require_source_refs=True)
    edge = valid_edge(screens) | {"action_id": screens[2].actions[0].action_id}

    with pytest.raises(ValidationError):
        scoped.model_validate({"navigation": [edge]})


def test_missing_source_refs_are_refused_under_the_compact_schema() -> None:
    screens = make_screens(3)
    model = build_compact_navigation_model(screens, require_source_refs=True)
    edge = {k: v for k, v in valid_edge(screens).items() if k != "source_refs"}

    with pytest.raises(ValidationError) as caught:
        model.model_validate({"navigation": [edge]})

    assert "source_refs" in str(caught.value)


def test_empty_source_refs_are_refused_under_the_compact_schema() -> None:
    """`min_length=1`: present-but-empty is the shape a real run came back with."""
    screens = make_screens(3)
    model = build_compact_navigation_model(screens, require_source_refs=True)

    with pytest.raises(ValidationError):
        model.model_validate({"navigation": [valid_edge(screens) | {"source_refs": []}]})


def test_source_refs_are_required_in_the_posted_schema() -> None:
    """The half that reaches the decoder: `required`, not just parse-time."""
    screens = make_screens(3)
    schema = reduced(build_compact_navigation_model(screens, require_source_refs=True))

    assert "source_refs" in json.dumps(schema)
    edge_defs = [
        node
        for node in schema.get("$defs", {}).values()
        if isinstance(node, dict) and "source_refs" in (node.get("properties") or {})
    ]
    assert edge_defs, "the edge definition was not found"
    assert all("source_refs" in node.get("required", []) for node in edge_defs)


def test_source_refs_stay_optional_when_not_required() -> None:
    """The transcript path's default must not be tightened by this module."""
    screens = make_screens(3)
    model = build_compact_navigation_model(screens, require_source_refs=False)

    parsed = model.model_validate(
        {"navigation": [{k: v for k, v in valid_edge(screens).items() if k != "source_refs"}]}
    )
    assert parsed.navigation[0].source_refs == []


def test_seg_citations_survive_assembly_unaltered() -> None:
    """Traceability: the exact `seg_*` strings must reach the stored flow."""
    screens = make_screens(3)
    model = build_compact_navigation_model(screens, require_source_refs=True)
    others = ["seg_c9376b_0022", "seg_c9376b_0023"]
    edge = valid_edge(screens) | {"source_refs": [explicit(s) for s in others]}

    flow = flow_from({"navigation": [edge]}, screens, model)

    assert [ref.segment_id for ref in flow.navigation[0].source_refs] == others
    assert set(others) <= flow.referenced_segment_ids()


def test_screen_names_and_ids_are_untouched_by_the_schema_choice() -> None:
    """The compact schema constrains navigation only; screens pass through."""
    screens = make_screens(3)
    model = build_compact_navigation_model(screens, require_source_refs=True)

    flow = flow_from({"navigation": [valid_edge(screens)]}, screens, model)

    assert [s.screen_id for s in flow.screens] == ["screen-000", "screen-001", "screen-002"]
    assert [s.name for s in flow.screens] == ["Screen 0", "Screen 1", "Screen 2"]


def test_a_malformed_plan_is_refused() -> None:
    screens = make_screens(3)
    model = build_compact_navigation_model(screens, require_source_refs=True)

    with pytest.raises(ValidationError):
        model.model_validate({"navigation": [{"from_screen_id": screens[0].screen_id}]})


def test_a_screenless_flow_is_a_caller_bug_in_both_builders() -> None:
    with pytest.raises(ValueError, match="no declared screens"):
        build_compact_navigation_model([], require_source_refs=True)
    with pytest.raises(ValueError, match="no declared screens"):
        build_scoped_navigation_model([], require_source_refs=True)


def test_a_flow_with_no_actions_anywhere_allows_only_a_null_action() -> None:
    """Strictly honest: there is nothing legal to cite."""
    screens = make_screens(3, actions_each=0)
    model = build_compact_navigation_model(screens, require_source_refs=True)
    # Built inline rather than through `valid_edge`, which cites an action:
    # there is no action to cite here, which is the whole point.
    edge = {
        "from_screen_id": screens[0].screen_id,
        "to_screen_id": screens[1].screen_id,
        "source_refs": [explicit(SEG)],
    }

    parsed = model.model_validate({"navigation": [edge | {"action_id": None}]})
    assert parsed.navigation[0].action_id is None

    with pytest.raises(ValidationError):
        model.model_validate({"navigation": [edge | {"action_id": "invented"}]})


def test_duplicate_screen_ids_collapse_the_same_way_in_both_builders() -> None:
    """First occurrence wins, so a comparison of the two is like for like."""
    screens = make_screens(3) + make_screens(3)

    compact = reduced(build_compact_navigation_model(screens, require_source_refs=True))
    scoped = reduced(build_scoped_navigation_model(screens, require_source_refs=True))

    # Each builder sees six screens and must describe three.
    screen_enums = [
        node["enum"] for node in _walk_dicts(compact) if "screen-000" in (node.get("enum") or [])
    ]
    assert screen_enums, "no screen enum found"
    for values in screen_enums:
        assert values == ["screen-000", "screen-001", "screen-002"]

    # The scoped builder collapses to three variants, not six.
    assert measure(build_scoped_navigation_model(screens, require_source_refs=True)) == measure(
        build_scoped_navigation_model(make_screens(3), require_source_refs=True)
    )
    assert "screen-000" in json.dumps(scoped)


def _walk_dicts(node: Any) -> Any:
    if isinstance(node, dict):
        yield node
        for value in node.values():
            yield from _walk_dicts(value)
    elif isinstance(node, list):
        for item in node:
            yield from _walk_dicts(item)


# --- the other two pipelines are untouched ---------------------------------------


def test_the_walkthrough_navigation_schema_is_byte_identical() -> None:
    """The Playwright path uses `build_navigation_model` and must not move."""
    screens = make_screens(21)
    screen_ids = [s.screen_id for s in screens]
    action_ids = [a.action_id for s in screens for a in s.actions]

    before = json.dumps(reduced(build_navigation_model(screen_ids, action_ids)), sort_keys=True)
    plan_navigation_schema(screens, require_source_refs=True, model_name=MODEL)
    after = json.dumps(reduced(build_navigation_model(screen_ids, action_ids)), sort_keys=True)

    assert before == after
    assert "CompactNavigationEdge" not in before


def test_the_transcript_navigation_schema_is_byte_identical() -> None:
    """`build_transcript_navigation_model` is the scoped builder, defaulted off.

    This module adds a caller; it changes no default, so the transcript
    request's bytes must be exactly what they were.
    """
    from app.flow.transcript import build_transcript_navigation_model

    screens = make_screens(21)
    transcript = json.dumps(reduced(build_transcript_navigation_model(screens)), sort_keys=True)
    scoped_default = json.dumps(
        reduced(build_scoped_navigation_model(screens, require_source_refs=False)), sort_keys=True
    )

    assert transcript == scoped_default, "the transcript request changed"
    # And it is NOT the document path's variant: evidence stays optional here
    # until the transcript path is migrated deliberately.
    scoped_sourced = json.dumps(
        reduced(build_scoped_navigation_model(screens, require_source_refs=True)), sort_keys=True
    )
    assert transcript != scoped_sourced
    assert "CompactNavigationEdge" not in transcript


def test_the_scoped_builder_itself_is_unchanged() -> None:
    """Nothing in this work rewrote the existing builder."""
    from tests.test_llm_request_guard import CIVICDESK_SHAPE, screens_from

    profile = measure(
        build_scoped_navigation_model(screens_from(CIVICDESK_SHAPE), require_source_refs=True)
    )

    assert (profile.byte_size, profile.any_of_count, profile.enum_count) == (10_775, 20, 28)
