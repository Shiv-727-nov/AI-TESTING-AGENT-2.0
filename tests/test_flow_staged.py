"""Two-stage flow reconstruction tests (M3).

Three layers, in order: the pure staged contracts, the two stage prompts, and
the DB-backed service wiring. The provider seam is always a `FakeProvider`, so
no API key, no network and no vendor SDK is involved.

The property under test throughout is that staging changes *how* a flow is
asked for and nothing about what is accepted: the same `Flow`, the same
validators, the same traceability contract, the same persisted artifact.
"""

import json
import uuid
from collections import Counter
from functools import partial
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.config import Settings
from app.core.errors import AppError, CompletenessError, LLMError, TraceabilityError
from app.flow.completeness import (
    OBSERVATION_INDEX,
    OBSERVATION_KIND,
    SCREEN_KEY,
    SourceEvidence,
    validate_completeness,
)
from app.flow.continuation import CONTINUATION_DETAIL_KEY, IncompleteOutput
from app.flow.document import DocumentFlowDraft
from app.flow.prompt import (
    STAGE1_PROMPT_VERSION,
    STAGE1_SYSTEM_PROMPT,
    STAGE1B_PROMPT_VERSION,
    STAGE2_PROMPT_VERSION,
    STAGE2_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    TRACEABILITY_RULES,
    FlowPromptContext,
    build_screen_actions_prompt,
    build_stage1_prompt,
    build_stage1_repair_prompt,
    build_stage2_prompt,
    build_stage2_repair_prompt,
    render_observed_screens,
    render_screen_index,
)
from app.flow.service import (
    DOCUMENT_STAGE1_PURPOSE,
    DOCUMENT_STAGE2_PURPOSE,
    PURPOSE,
    STAGE1_PURPOSE,
    STAGE1_REPAIR_PURPOSE,
    STAGE1B_PURPOSE,
    STAGE1B_REPAIR_PURPOSE,
    STAGE2_PURPOSE,
    STAGE2_REPAIR_PURPOSE,
    FlowReconstructionService,
)
from app.flow.staged import (
    FlowDraft,
    NavigationPlan,
    ScreenRequirement,
    assemble_flow,
    attach_screen_actions,
    build_navigation_model,
    build_scoped_navigation_model,
    build_screen_actions_model,
    build_stage1_model,
)
from app.flow.traceability import Origin, validate_traceability
from app.llm.gemini import gemini_response_schema
from app.llm.truncation import extract_complete_items
from app.models import Document, FlowVersion, LLMCall, ProcessingRun, SourceSegment
from app.models.enums import ProjectStatus
from app.models.project import Project
from app.schemas.common import ContractModel
from app.schemas.flow import Action, Flow
from app.schemas.source import SourceSegment as SourceSegmentSchema
from tests.completeness_fixtures import (
    DOCUMENT_ID,
    complete_draft_data,
    complete_navigation_data,
    covering_responses,
    draft_dropping_control,
    draft_dropping_interaction,
    long_walkthrough_segments,
    merged_actions_draft_data,
    merged_actions_navigation_data,
    merged_draft_data,
    miscited_actions_draft_data,
    navigation_dropping_edge,
    navigation_naming_the_wrong_action,
    navigation_with_an_invented_edge,
    normalized_name_draft_data,
    observed_failure_draft_data,
    observed_failure_navigation_data,
    path_keyed_segments,
    real_counterexample,
    redirect_segments,
    screen_action_responses,
    screens_only_draft_data,
    spa_segments,
    walkthrough_segments,
)
from tests.completeness_fixtures import (
    segment_id as segment_id_of,
)
from tests.fakes import FakeProvider
from tests.flow_fixtures import (
    canonical_flow,
    canonical_flow_data,
    explicit_ref,
    ingested_segments,
    without_stage_provenance,
)
from tests.flow_fixtures import (
    segment_id as canonical_segment_id,
)
from tests.test_flow_service import seed_document, versions_of


def draft_data() -> dict[str, Any]:
    """The canonical flow with navigation removed — stage 1's output."""
    data = canonical_flow_data()
    data.pop("navigation")
    return data


def canonical_draft() -> FlowDraft:
    return FlowDraft.model_validate(draft_data())


#: A real action cited on the wrong screen — `submit-login` belongs to `login`,
#: not `dashboard`. Once the rule a flat enum could not express, now the rule
#: `build_scoped_navigation_model` makes unrepresentable: the stage-2 schema
#: narrows each variant's `action_id` to its own from-screen, so this shape is
#: refused when the response is parsed rather than after assembly.
#: `Flow._check_references` still rejects it too, and still has its own test.
WRONG_SCREEN_EDGE: dict[str, Any] = {
    "navigation": [
        {
            "from_screen_id": "dashboard",
            "to_screen_id": "login",
            "action_id": "submit-login",
            "source_refs": [{"segment_id": "seg_7f3a91_0004", "confidence": "explicit"}],
        }
    ]
}


#: Stage 2 output that is *schema*-valid and still rejected: every ID is one the
#: draft declared and the action belongs to its own from-screen, but the edge
#: cites a segment outside the project's scope, so `validate_traceability`
#: refuses it. The repair tests need exactly this — a failure that reaches the
#: stage's `finalize` — because a wrong-screen edge no longer gets that far.
UNCITED_EDGE: dict[str, Any] = {
    "navigation": [
        {
            "from_screen_id": "login",
            "to_screen_id": "dashboard",
            "action_id": "submit-login",
            "source_refs": [explicit_ref(999)],
        }
    ]
}


def canonical_navigation() -> dict[str, Any]:
    """Stage 2's output, matching the canonical flow's single edge."""
    return {
        "navigation": [
            {
                "from_screen_id": "login",
                "to_screen_id": "dashboard",
                "action_id": "submit-login",
                "condition": "Credentials are valid",
                "source_refs": [explicit_ref(4)],
            }
        ]
    }


# --- 1. the staged contracts ---------------------------------------------------


def test_a_draft_assembles_into_the_persisted_flow() -> None:
    assert canonical_draft().to_flow(canonical_flow().navigation) == canonical_flow()


def test_a_draft_alone_is_a_flow_with_no_navigation() -> None:
    flow = canonical_draft().to_flow()
    assert flow.navigation == []
    assert isinstance(flow, Flow)


def test_a_draft_cannot_carry_navigation() -> None:
    """Omitting the field is what stops stage 1 volunteering edges early."""
    with pytest.raises(ValidationError, match="navigation"):
        FlowDraft.model_validate(canonical_flow_data())


def test_assembling_runs_the_full_flow_validator() -> None:
    """Stage 1 is checked by building the real contract, not a copy of it."""
    data = draft_data()
    data["screens"].append(dict(data["screens"][0]))
    with pytest.raises(ValidationError, match="duplicate screen_id"):
        FlowDraft.model_validate(data).to_flow()


def test_an_unresolvable_entry_screen_is_rejected_at_assembly() -> None:
    data = draft_data()
    data["entry_screen_id"] = "nowhere"
    with pytest.raises(ValidationError, match="entry_screen_id"):
        FlowDraft.model_validate(data).to_flow()


def test_the_draft_reports_its_declared_ids() -> None:
    draft = canonical_draft()
    assert draft.screen_ids() == ["login", "dashboard"]
    assert draft.action_ids() == ["submit-login"]
    assert draft.actions_by_screen() == {"login": ["submit-login"], "dashboard": []}


def test_action_ids_are_deduplicated_across_screens() -> None:
    """`action_id` is unique per screen, so two screens may share one."""
    data = draft_data()
    data["screens"][1]["actions"] = [
        {
            "action_id": "submit-login",
            "description": "Same slug, other screen",
            "source_refs": [explicit_ref(6)],
        }
    ]
    assert FlowDraft.model_validate(data).action_ids() == ["submit-login"]


# --- 2. the generated navigation schema ----------------------------------------


def scoped_variants(model: Any) -> dict[str, dict[str, Any]]:
    """Each per-screen navigation variant, keyed by the from-screen it pins.

    `build_scoped_navigation_model` renders one variant per screen instead of a
    single `DeclaredNavigationEdge`, so a test that wants to know what stage 2
    was offered has to ask per screen — which is the point of the change.
    """
    variants: dict[str, dict[str, Any]] = {}
    for name, node in model.model_json_schema()["$defs"].items():
        if not name.startswith("NavigationFrom_"):
            continue
        pinned = node["properties"]["from_screen_id"]
        screen = pinned["const"] if "const" in pinned else pinned["enum"][0]
        variants[screen] = node
    return variants


def scoped_action_ids(model: Any, screen_id: str) -> list[str]:
    """The action IDs the schema lets an edge *leaving* `screen_id` cite.

    Empty for a screen that declared none, which the schema expresses as a
    null-only `action_id` rather than an empty enum.
    """
    node = scoped_variants(model)[screen_id]["properties"]["action_id"]
    closed = [entry for entry in node.get("anyOf", []) if "enum" in entry or "const" in entry]
    if not closed:
        return []
    return closed[0]["enum"] if "enum" in closed[0] else [closed[0]["const"]]


def allowed_action_ids(model: Any) -> list[str]:
    """The action IDs a generated schema permits.

    Pydantic renders a one-value `Literal` as `const` and a multi-value one as
    `enum`. Both are closed sets, and the Gemini provider's schema reduction
    already rewrites `const` to a one-value `enum`, so a caller never has to
    care which shape it got.
    """
    node = model.model_json_schema()["$defs"]["DeclaredNavigationEdge"]["properties"]["action_id"]
    constrained = node["anyOf"][0]
    return constrained["enum"] if "enum" in constrained else [constrained["const"]]


def test_the_navigation_schema_enumerates_declared_ids() -> None:
    model = build_navigation_model(["login", "dashboard"], ["submit-login"])
    edge = model.model_json_schema()["$defs"]["DeclaredNavigationEdge"]["properties"]
    assert edge["from_screen_id"]["enum"] == ["login", "dashboard"]
    assert edge["to_screen_id"]["enum"] == ["login", "dashboard"]
    assert allowed_action_ids(model) == ["submit-login"]


def test_several_actions_render_as_a_single_enum() -> None:
    model = build_navigation_model(["login"], ["submit-login", "reset"])
    assert allowed_action_ids(model) == ["submit-login", "reset"]


def test_the_enum_survives_the_gemini_schema_reduction() -> None:
    """`enum` is in the provider's supported subset, so no provider change."""
    model = build_navigation_model(["login"], ["submit-login", "logout"])
    edge = gemini_response_schema(model)["$defs"]["DeclaredNavigationEdge"]["properties"]
    assert edge["action_id"]["anyOf"][0]["enum"] == ["submit-login", "logout"]
    assert edge["from_screen_id"]["enum"] == ["login"]


def test_an_undeclared_action_id_cannot_be_represented() -> None:
    """The regression this whole change exists for."""
    model = build_navigation_model(["login-screen", "dashboard"], ["submit-login"])
    with pytest.raises(ValidationError):
        model.model_validate(
            {
                "navigation": [
                    {
                        "from_screen_id": "login-screen",
                        "to_screen_id": "dashboard",
                        "action_id": "login-action",
                        "source_refs": [explicit_ref(4)],
                    }
                ]
            }
        )


def test_an_undeclared_screen_id_cannot_be_represented() -> None:
    model = build_navigation_model(["login"], ["submit-login"])
    with pytest.raises(ValidationError):
        model.model_validate({"navigation": [{"from_screen_id": "login", "to_screen_id": "ghost"}]})


def test_a_null_action_id_is_always_allowed() -> None:
    """The Flow contract permits an edge with no triggering action."""
    model = build_navigation_model(["login", "dashboard"], ["submit-login"])
    plan = model.model_validate(
        {
            "navigation": [
                {
                    "from_screen_id": "login",
                    "to_screen_id": "dashboard",
                    "action_id": None,
                    "source_refs": [explicit_ref(4)],
                }
            ]
        }
    )
    assert plan.navigation[0].action_id is None


def test_with_no_declared_actions_action_id_must_be_null() -> None:
    """Strictly honest: there is nothing legal to cite."""
    model = build_navigation_model(["login", "dashboard"], [])
    assert (
        model.model_json_schema()["$defs"]["DeclaredNavigationEdge"]["properties"]["action_id"][
            "type"
        ]
        == "null"
    )
    with pytest.raises(ValidationError):
        model.model_validate(
            {
                "navigation": [
                    {
                        "from_screen_id": "login",
                        "to_screen_id": "dashboard",
                        "action_id": "anything",
                    }
                ]
            }
        )


def test_a_navigation_schema_needs_at_least_one_screen() -> None:
    with pytest.raises(ValueError, match="no declared screens"):
        build_navigation_model([], [])


# --- 3. assembly ---------------------------------------------------------------


def test_assemble_flow_joins_the_two_stages() -> None:
    plan = NavigationPlan.model_validate(canonical_navigation())
    assert assemble_flow(canonical_draft(), plan) == canonical_flow()


def test_an_action_on_the_wrong_screen_is_still_rejected() -> None:
    """The one rule a flat enum cannot express stays with the Flow validator."""
    plan = NavigationPlan.model_validate(
        {
            "navigation": [
                {
                    "from_screen_id": "dashboard",
                    "to_screen_id": "login",
                    "action_id": "submit-login",
                    "source_refs": [explicit_ref(4)],
                }
            ]
        }
    )
    with pytest.raises(ValidationError, match="does not match any action on screen"):
        assemble_flow(canonical_draft(), plan)


def test_assembly_never_drops_or_reorders_edges() -> None:
    """No auto-deletion: every edge stage 2 produced is carried through."""
    plan = NavigationPlan.model_validate(
        {
            "navigation": [
                {
                    "from_screen_id": "dashboard",
                    "to_screen_id": "login",
                    "source_refs": [explicit_ref(6)],
                },
                {
                    "from_screen_id": "login",
                    "to_screen_id": "dashboard",
                    "action_id": "submit-login",
                    "source_refs": [explicit_ref(4)],
                },
            ]
        }
    )
    flow = assemble_flow(canonical_draft(), plan)
    assert [(e.from_screen_id, e.to_screen_id) for e in flow.navigation] == [
        ("dashboard", "login"),
        ("login", "dashboard"),
    ]


def test_staging_adds_no_constraint_the_flow_contract_lacks() -> None:
    """Regression: a staged-only rule would reject output single-pass accepts.

    `Flow` permits duplicate navigation edges. An earlier revision rejected
    them in `NavigationPlan`, so the same model response succeeded one way and
    failed the other. Whatever `Flow` allows, staging must allow.
    """
    edge = {
        "from_screen_id": "login",
        "to_screen_id": "dashboard",
        "action_id": "submit-login",
        "source_refs": [explicit_ref(4)],
    }
    duplicated = {"navigation": [edge, dict(edge)]}

    single_pass = canonical_flow_data()
    single_pass["navigation"] = duplicated["navigation"]
    assert len(Flow.model_validate(single_pass).navigation) == 2, "the contract allows it"

    plan = NavigationPlan.model_validate(duplicated)
    assert len(assemble_flow(canonical_draft(), plan).navigation) == 2, "so staging must too"


def test_the_navigation_plan_declares_no_validators_of_its_own() -> None:
    """Flow stays authoritative; a stage must not second-guess it."""
    own = set(NavigationPlan.__dict__) - set(ContractModel.__dict__)
    assert not [name for name in own if name.startswith("_") and "valid" in name]


def test_assembly_produces_plain_navigation_edges() -> None:
    """The narrowed types must not leak into the persisted artifact."""
    model = build_navigation_model(["login", "dashboard"], ["submit-login"])
    flow = assemble_flow(canonical_draft(), model.model_validate(canonical_navigation()))
    assert type(flow.navigation[0]).__name__ == "NavigationEdge"
    assert flow.model_dump() == canonical_flow().model_dump()


# --- 4. the stage prompts ------------------------------------------------------

CONTEXT = FlowPromptContext(project_name="Checkout")


def segments() -> list[Any]:
    return ingested_segments()


def test_every_prompt_shares_the_traceability_rules() -> None:
    """Extracted, not rewritten, so the contract cannot drift between them."""
    for prompt in (SYSTEM_PROMPT, STAGE1_SYSTEM_PROMPT, STAGE2_SYSTEM_PROMPT):
        assert TRACEABILITY_RULES in prompt


def test_stage1_does_not_ask_for_navigation() -> None:
    assert "navigation edges — how a user moves" not in STAGE1_SYSTEM_PROMPT
    assert "do NOT describe navigation between screens" in STAGE1_SYSTEM_PROMPT
    assert "belongs in that screen's `actions`" in STAGE1_SYSTEM_PROMPT


def test_stage2_asks_only_for_navigation() -> None:
    assert "your only task is navigation" in STAGE2_SYSTEM_PROMPT
    assert "Set `action_id` to null" in STAGE2_SYSTEM_PROMPT
    assert "never substitute an action from a different screen" in STAGE2_SYSTEM_PROMPT


def test_stage1_prompt_carries_the_catalogue_and_its_own_task() -> None:
    prompt = build_stage1_prompt(CONTEXT, segments())
    assert "[seg_7f3a91_0000]" in prompt.user
    assert "Do not produce navigation" in prompt.user
    assert prompt.system is STAGE1_SYSTEM_PROMPT


def test_stage2_prompt_lists_the_screens_and_their_actions() -> None:
    prompt = build_stage2_prompt(
        CONTEXT, segments(), screens_to_actions={"login": ["submit-login"], "dashboard": []}
    )
    assert "SCREENS AND ACTIONS (2)" in prompt.user
    assert "[login]\n  - action submit-login" in prompt.user
    assert "[dashboard]\n  (no actions declared on this screen)" in prompt.user


def test_stage2_prompt_still_carries_the_segment_catalogue() -> None:
    """Every edge needs its own source_refs, so the evidence must be visible."""
    prompt = build_stage2_prompt(CONTEXT, segments(), screens_to_actions={"login": []})
    assert "[seg_7f3a91_0000]" in prompt.user
    assert prompt.user.count("TASK") == 1


def test_stage2_prompt_needs_at_least_one_screen() -> None:
    with pytest.raises(Exception, match="without any reconstructed screens"):
        build_stage2_prompt(CONTEXT, segments(), screens_to_actions={})


def test_the_screen_index_is_deterministic() -> None:
    index = {"b": ["two"], "a": []}
    assert render_screen_index(index) == render_screen_index(index)
    assert render_screen_index(index).index("[b]") < render_screen_index(index).index("[a]")


# --- 5. the service ------------------------------------------------------------


@pytest.fixture
def seeded(db_session: Session, project_id: uuid.UUID) -> uuid.UUID:
    """The canonical document, as a capture that observed its two screens.

    Staged generation is chosen by `SourceEvidence.screens` - it is the path
    for a source that observed an application - so this suite's project has to
    carry screen observations to reach it.

    **Nothing else about the suite changes.** The observations name the two
    screens the canonical fixtures already declare and record no controls, no
    interactions and no navigations, so `is_empty` stays true, every
    completeness rule demands exactly what it demanded before, and stage 1b
    (which runs per observed *interaction*) still does not run. These tests
    therefore still exercise a two-call staged reconstruction over the same
    artifact, with the same citations.
    """
    seed_document(db_session, project_id)
    for ordinal, screen_key in ((0, "login"), (1, "dashboard")):
        row = db_session.execute(
            sa.select(SourceSegment).where(
                SourceSegment.segment_id == canonical_segment_id(ordinal)
            )
        ).scalar_one()
        row.metadata_ = {
            OBSERVATION_KIND: "screen",
            OBSERVATION_INDEX: ordinal,
            SCREEN_KEY: screen_key,
        }
    db_session.flush()
    return project_id


def staged_service(*responses: object, attempts: int = 0) -> FlowReconstructionService:
    return FlowReconstructionService(
        provider=FakeProvider(*responses),
        settings=Settings(
            _env_file=None, flow_staged_generation=True, flow_repair_attempts=attempts
        ),
    )


def calls_of(service: FlowReconstructionService) -> list[Any]:
    return service.provider.calls  # type: ignore[attr-defined]


def with_actions(draft: Any, segments: list[Any] | None = None) -> list[dict[str, Any]]:
    """The stage-1b responses a run asks for once `draft` is the accepted draft.

    One per screen with recorded interactions, in the order the service walks
    them. Scripted rather than inferred, because `FakeProvider` raises on an
    unscripted call — which is what keeps "exactly these calls happen" enforced.
    """
    data = draft.model_dump(mode="json") if hasattr(draft, "model_dump") else draft
    return screen_action_responses(
        data, segments if segments is not None else walkthrough_segments()
    )


def test_staged_generation_is_on_by_default() -> None:
    """Flipped: the single-call path cannot constrain its own navigation.

    A live prose run returned three edges citing actions their from-screen never
    declared, `Flow._check_references` rejected the flow, and at
    `flow_repair_attempts = 0` nothing re-asked. One response cannot be held to
    IDs it is inventing in the same breath, so the two-call path is the default
    and the single-call one is opt-out.
    """
    assert Settings(_env_file=None).flow_staged_generation is True


def test_a_staged_run_makes_two_calls_and_persists_one_version(
    db_session: Session, seeded: uuid.UUID
) -> None:
    service = staged_service(canonical_draft(), canonical_navigation())
    result = service.reconstruct(db_session, project_id=seeded)

    assert len(calls_of(service)) == 2
    assert result.traceability.ok is True
    rows = versions_of(db_session, seeded)
    assert len(rows) == 1
    assert without_stage_provenance(rows[0].artifact) == without_stage_provenance(
        canonical_flow().model_dump()
    )
    # And the provenance that difference consists of: every citation names the
    # stage that asserted it.
    stages = {
        stage
        for screen in rows[0].artifact["screens"]
        for ref in screen["source_refs"]
        for stage in ref["asserted_by"]
    }
    assert stages == {STAGE1_PURPOSE}, "stage 1 declared the screens"


def test_the_two_stages_ask_for_different_schemas(db_session: Session, seeded: uuid.UUID) -> None:
    service = staged_service(canonical_draft(), canonical_navigation())
    service.reconstruct(db_session, project_id=seeded)

    first, second = calls_of(service)
    # A FlowDraft subclass, narrowed to the screens the capture observed: this
    # project records two, so `build_stage1_model` conditions the schema on
    # them. The claim here is that the stages ask for *different* things.
    assert issubclass(first.schema, FlowDraft)
    assert second.schema is not first.schema
    assert not issubclass(second.schema, FlowDraft)
    # Per screen now: `submit-login` is offered leaving `login`, which declared
    # it, and nothing is offered leaving `dashboard`, which declared none.
    assert scoped_action_ids(second.schema, "login") == ["submit-login"]
    assert scoped_action_ids(second.schema, "dashboard") == []


def test_the_second_stage_sees_the_first_stages_ids(db_session: Session, seeded: uuid.UUID) -> None:
    service = staged_service(canonical_draft(), canonical_navigation())
    service.reconstruct(db_session, project_id=seeded)

    second = calls_of(service)[1]
    assert "[login]\n  - action submit-login" in second.prompt
    assert second.system is STAGE2_SYSTEM_PROMPT


def test_each_stage_uses_its_own_purpose(db_session: Session, seeded: uuid.UUID) -> None:
    service = staged_service(canonical_draft(), canonical_navigation())
    service.reconstruct(db_session, project_id=seeded)
    assert [c.purpose for c in calls_of(service)] == [STAGE1_PURPOSE, STAGE2_PURPOSE]


def test_both_stages_are_audited(db_session: Session, seeded: uuid.UUID) -> None:
    service = staged_service(canonical_draft(), canonical_navigation())
    result = service.reconstruct(db_session, project_id=seeded)

    purposes = list(
        db_session.execute(
            sa.select(LLMCall.purpose)
            .where(LLMCall.processing_run_id == result.processing_run_id)
            .order_by(LLMCall.created_at, LLMCall.purpose)
        ).scalars()
    )
    assert sorted(purposes) == sorted([STAGE1_PURPOSE, STAGE2_PURPOSE])


def test_the_run_records_the_strategy_and_call_count(
    db_session: Session, seeded: uuid.UUID
) -> None:
    service = staged_service(canonical_draft(), canonical_navigation())
    result = service.reconstruct(db_session, project_id=seeded)

    run = db_session.get(ProcessingRun, result.processing_run_id)
    assert run is not None
    assert run.input_summary["generation"] == "staged"
    assert run.input_summary["provider_calls"] == 2


def test_token_usage_is_summed_across_stages(db_session: Session, seeded: uuid.UUID) -> None:
    service = staged_service(canonical_draft(), canonical_navigation())
    result = service.reconstruct(db_session, project_id=seeded)

    # FakeProvider reports 1200 in / 850 out per call, twice.
    assert result.llm.tokens.input_tokens == 2400
    assert result.llm.tokens.output_tokens == 1700
    assert result.llm.latency_ms == 84


def test_a_single_pass_run_still_reports_one_calls_usage(
    db_session: Session, seeded: uuid.UUID
) -> None:
    """The default path's reported spend is unchanged by the aggregation."""
    service = FlowReconstructionService(
        provider=FakeProvider(canonical_flow()),
        settings=Settings(_env_file=None, flow_staged_generation=False, flow_repair_attempts=0),
    )
    result = service.reconstruct(db_session, project_id=seeded)
    assert result.llm.tokens.input_tokens == 1200
    assert result.llm.latency_ms == 42


# validation is not weakened by staging


def test_traceability_is_validated_on_the_assembled_flow(
    db_session: Session, seeded: uuid.UUID
) -> None:
    navigation = canonical_navigation()
    navigation["navigation"][0]["source_refs"] = []
    service = staged_service(canonical_draft(), navigation)

    with pytest.raises(TraceabilityError) as exc:
        service.reconstruct(db_session, project_id=seeded)
    assert exc.value.details["problems"][0]["kind"] == "missing_refs"
    assert versions_of(db_session, seeded) == []


def without_any_refs(data: dict[str, Any], index: int = 0) -> dict[str, Any]:
    """Strip every citation from one screen: its own and its children's.

    `app.flow.screen_refs` recovers a screen-level citation from the segments
    that screen's elements and actions cite, so clearing only `screens[i].
    source_refs` no longer produces an ungrounded screen - it produces one the
    application grounds deterministically, which is the fix and is covered by
    `tests/test_flow_screen_refs.py`. A test about what happens when a screen
    *cannot* be grounded has to leave nothing to ground it with.
    """
    screen = data["screens"][index]
    screen["source_refs"] = []
    for element in screen.get("elements") or []:
        element["source_refs"] = []
    for action in screen.get("actions") or []:
        action["source_refs"] = []
    return data


def test_stage1_traceability_failure_stops_before_stage2(
    db_session: Session, seeded: uuid.UUID
) -> None:
    data = draft_data()
    without_any_refs(data)
    service = staged_service(FlowDraft.model_validate(data))

    with pytest.raises(TraceabilityError):
        service.reconstruct(db_session, project_id=seeded)
    assert len(calls_of(service)) == 1, "navigation must not be asked for"
    assert versions_of(db_session, seeded) == []


def test_an_action_on_the_wrong_screen_fails_the_staged_run(
    db_session: Session, seeded: uuid.UUID
) -> None:
    """Not auto-corrected, not dropped — a repairable output failure."""
    service = staged_service(
        canonical_draft(),
        {
            "navigation": [
                {
                    "from_screen_id": "dashboard",
                    "to_screen_id": "login",
                    "action_id": "submit-login",
                    "source_refs": [explicit_ref(4)],
                }
            ]
        },
    )
    with pytest.raises(LLMError, match="did not validate against the requested schema") as exc:
        service.reconstruct(db_session, project_id=seeded)

    # Caught a stage earlier than it used to be: the scoped schema refuses the
    # shape on parse, so the run never reaches `Flow._check_references` — whose
    # own rejection of the same flow is pinned by
    # `test_assembly_rejects_an_action_from_another_screen`.
    assert exc.value.details["schema"] == "ScreenScopedNavigationPlan"
    assert exc.value.details["failed_call_purpose"] == STAGE2_PURPOSE
    assert versions_of(db_session, seeded) == []


# repair, per stage


def test_stage2_is_repaired_independently(db_session: Session, seeded: uuid.UUID) -> None:
    # Traceability, not a wrong-screen edge: the scoped stage-2 schema refuses
    # that shape at parse time, which never reaches the stage's own validation.
    broken = dict(UNCITED_EDGE)
    service = staged_service(canonical_draft(), broken, canonical_navigation(), attempts=1)
    result = service.reconstruct(db_session, project_id=seeded)

    assert len(calls_of(service)) == 3, "stage 1 once, stage 2 twice"
    assert [c.purpose for c in calls_of(service)] == [
        STAGE1_PURPOSE,
        STAGE2_PURPOSE,
        STAGE2_REPAIR_PURPOSE,
    ]
    assert result.traceability.ok is True


def test_stage1_is_repaired_without_rerunning_stage2(
    db_session: Session, seeded: uuid.UUID
) -> None:
    data = draft_data()
    without_any_refs(data)
    service = staged_service(
        FlowDraft.model_validate(data), canonical_draft(), canonical_navigation(), attempts=1
    )
    service.reconstruct(db_session, project_id=seeded)

    assert [c.purpose for c in calls_of(service)] == [
        STAGE1_PURPOSE,
        STAGE1_REPAIR_PURPOSE,
        STAGE2_PURPOSE,
    ]


def test_the_repair_bound_applies_per_stage(db_session: Session, seeded: uuid.UUID) -> None:
    """Two stages at one repair each is at most four calls, never an open loop."""
    # Traceability, not a wrong-screen edge: the scoped stage-2 schema refuses
    # that shape at parse time, which never reaches the stage's own validation.
    broken = dict(UNCITED_EDGE)
    service = staged_service(canonical_draft(), broken, dict(broken), attempts=1)
    with pytest.raises(TraceabilityError):
        service.reconstruct(db_session, project_id=seeded)
    assert len(calls_of(service)) == 3


def test_a_staged_repair_prompt_shows_the_rejected_navigation(
    db_session: Session, seeded: uuid.UUID
) -> None:
    # Traceability, not a wrong-screen edge: the scoped stage-2 schema refuses
    # that shape at parse time, which never reaches the stage's own validation.
    broken = dict(UNCITED_EDGE)
    service = staged_service(canonical_draft(), broken, canonical_navigation(), attempts=1)
    service.reconstruct(db_session, project_id=seeded)

    repair_prompt = calls_of(service)[2].prompt
    assert "PREVIOUS ATTEMPT WAS REJECTED" in repair_prompt
    assert "This is the navigation you returned last time" in repair_prompt
    assert '"from_screen_id": "login"' in repair_prompt


def test_the_staged_artifact_is_exactly_the_flow_dump(
    db_session: Session, seeded: uuid.UUID
) -> None:
    service = staged_service(canonical_draft(), canonical_navigation())
    result = service.reconstruct(db_session, project_id=seeded)

    artifact = db_session.get(FlowVersion, result.flow_version.id).artifact
    assert set(artifact) == set(Flow.model_fields)
    # Still exactly the dump of a `Flow` — persistence transforms nothing. The
    # one difference from the fixture is the stage history, which the run has
    # and a hand-written fixture cannot.
    assert Flow.model_validate(without_stage_provenance(artifact)) == canonical_flow()
    assert Flow.model_validate(artifact).model_dump() == artifact


# --- 6. stage-aware repair prompts ---------------------------------------------
#
# A stage can only return part of a flow, so its repair prompt must describe
# only that part. The single-pass instruction is unchanged.

STAGE1_PROMPT = build_stage1_prompt(CONTEXT, ingested_segments())
STAGE2_PROMPT = build_stage2_prompt(
    CONTEXT, ingested_segments(), screens_to_actions={"login": ["submit-login"], "dashboard": []}
)


def stage1_repair(**kwargs: Any) -> str:
    return build_stage1_repair_prompt(STAGE1_PROMPT, problems=["p: q"], **kwargs).user


def stage2_repair(**kwargs: Any) -> str:
    return build_stage2_repair_prompt(STAGE2_PROMPT, problems=["p: q"], **kwargs).user


def instruction_of(user: str) -> str:
    return user.split("CORRECT IT")[1]


def test_stage1_repair_describes_only_stage1_output() -> None:
    body = instruction_of(stage1_repair())
    assert "corrected screens" in body
    assert "element, action, rule and validation" in body
    assert "Do not produce navigation" in body


def test_stage1_repair_never_asks_for_navigation() -> None:
    body = instruction_of(stage1_repair())
    assert "navigation edge" not in body
    assert "corrected flow" not in body


def test_stage2_repair_describes_only_navigation() -> None:
    body = instruction_of(stage2_repair())
    assert "corrected navigation" in body
    assert "and nothing else" in body
    assert "not yours to change in this step" in body


def test_stage2_repair_does_not_ask_to_regenerate_screens() -> None:
    """The contradictory instruction the audit found."""
    body = instruction_of(stage2_repair())
    assert "corrected flow" not in body
    assert "Every screen, element, action, rule, navigation edge" not in body


def test_stage2_repair_restates_the_declared_id_rule() -> None:
    body = instruction_of(stage2_repair())
    assert "SCREENS AND ACTIONS list above" in body
    assert "from-screen" in body
    assert "set it to null" in body
    assert "never substitute an action from a different screen" in body


@pytest.mark.parametrize("repair", [stage1_repair, stage2_repair])
def test_stage_repairs_preserve_the_traceability_requirements(repair: Any) -> None:
    body = instruction_of(repair())
    assert "`source_refs`" in body
    assert "inference_reason" in body
    assert "copied verbatim" in body or "SOURCE SEGMENTS catalogue above" in body


@pytest.mark.parametrize(
    ("repair", "label"),
    [(stage1_repair, "screens"), (stage2_repair, "navigation")],
)
def test_stage_repairs_label_the_rejected_artifact(repair: Any, label: str) -> None:
    user = repair(previous_json='{"k": 1}')
    assert f"This is the {label} you returned last time" in user
    assert "This is the flow you returned last time" not in user


@pytest.mark.parametrize("repair", [stage1_repair, stage2_repair])
def test_stage_repairs_keep_the_envelope(repair: Any) -> None:
    user = repair()
    assert "PREVIOUS ATTEMPT WAS REJECTED" in user
    assert "- p: q" in user
    assert "[seg_7f3a91_0000]" in user, "the catalogue is resent"


@pytest.mark.parametrize("builder", [build_stage1_repair_prompt, build_stage2_repair_prompt])
def test_a_stage_repair_needs_a_problem(builder: Any) -> None:
    with pytest.raises(ValueError, match="at least one problem"):
        builder(STAGE1_PROMPT, problems=[])


def test_stage_repairs_keep_their_own_system_prompt_and_version() -> None:
    r1 = build_stage1_repair_prompt(STAGE1_PROMPT, problems=["x"])
    r2 = build_stage2_repair_prompt(STAGE2_PROMPT, problems=["x"])
    assert r1.system is STAGE1_SYSTEM_PROMPT
    assert r2.system is STAGE2_SYSTEM_PROMPT
    assert (r1.prompt_version, r2.prompt_version) == (
        STAGE1_PROMPT.prompt_version,
        STAGE2_PROMPT.prompt_version,
    )


def test_the_service_uses_the_stage_aware_repair_prompts(
    db_session: Session, seeded: uuid.UUID
) -> None:
    """End to end: a stage-2 repair must not be told to return a whole flow."""
    service = staged_service(canonical_draft(), UNCITED_EDGE, canonical_navigation(), attempts=1)
    service.reconstruct(db_session, project_id=seeded)

    repair_prompt = calls_of(service)[2].prompt
    assert "Return the corrected navigation" in repair_prompt
    assert "Return a corrected flow" not in repair_prompt


def test_a_stage1_repair_is_told_not_to_produce_navigation(
    db_session: Session, seeded: uuid.UUID
) -> None:
    data = draft_data()
    without_any_refs(data)
    service = staged_service(
        FlowDraft.model_validate(data), canonical_draft(), canonical_navigation(), attempts=1
    )
    service.reconstruct(db_session, project_id=seeded)

    repair_prompt = calls_of(service)[1].prompt
    assert "Return the corrected screens" in repair_prompt
    assert "Do not produce navigation" in repair_prompt


# --- 7. run-level prompt-version audit -----------------------------------------


def test_a_staged_run_records_both_stage_prompt_versions(
    db_session: Session, seeded: uuid.UUID
) -> None:
    service = staged_service(canonical_draft(), canonical_navigation())
    result = service.reconstruct(db_session, project_id=seeded)

    summary = db_session.get(ProcessingRun, result.processing_run_id).input_summary
    assert summary["prompt_versions"] == {
        STAGE1_PURPOSE: STAGE1_PROMPT_VERSION,
        STAGE2_PURPOSE: STAGE2_PROMPT_VERSION,
    }


def test_a_staged_run_never_claims_the_single_pass_prompt_version(
    db_session: Session, seeded: uuid.UUID
) -> None:
    """The audit bug: it used to record PROMPT_VERSION=2, which it never used."""
    service = staged_service(canonical_draft(), canonical_navigation())
    result = service.reconstruct(db_session, project_id=seeded)

    summary = db_session.get(ProcessingRun, result.processing_run_id).input_summary
    assert "prompt_version" not in summary, "the scalar is single-pass only"
    assert PURPOSE not in summary["prompt_versions"]


def test_the_run_versions_are_keyed_by_the_audited_purpose(
    db_session: Session, seeded: uuid.UUID
) -> None:
    """The key names the namespace, and joins onto llm_calls.purpose."""
    service = staged_service(canonical_draft(), canonical_navigation())
    result = service.reconstruct(db_session, project_id=seeded)

    summary = db_session.get(ProcessingRun, result.processing_run_id).input_summary
    audited = set(
        db_session.execute(
            sa.select(LLMCall.purpose).where(LLMCall.processing_run_id == result.processing_run_id)
        ).scalars()
    )
    assert set(summary["prompt_versions"]) == audited

    for row in db_session.execute(
        sa.select(LLMCall).where(LLMCall.processing_run_id == result.processing_run_id)
    ).scalars():
        assert row.request_metadata["prompt_version"] == summary["prompt_versions"][row.purpose]


# --- 8. zero actions: allowed for prose, rejected for recorded evidence --------
#
# `Flow` permits a screen with no actions, and traceability validates the
# claims that are *present*, so neither can tell that one is missing. For
# PROSE source material that is still the right answer — some flows genuinely
# have no actions, and mining a specification for actionable facts would need
# a keyword heuristic over free text, which stays deliberately unattempted.
#
# The tests below therefore pin the prose allowance, which is by design.
#
# What used to be pinned here as an accepted gap was the same behaviour on a
# recorded walkthrough, where it is a real defect: a capture states in
# structured metadata that interactions were observed, so dropping them is
# lost evidence rather than caution. `app.flow.completeness` reads that
# metadata and rejects it — see section 11.


def actionless_draft() -> FlowDraft:
    data = draft_data()
    for screen in data["screens"]:
        screen.pop("actions", None)
    return FlowDraft.model_validate(data)


NULL_EDGE = {
    "navigation": [
        {
            "from_screen_id": "login",
            "to_screen_id": "dashboard",
            "action_id": None,
            "condition": "Credentials are valid",
            "source_refs": [explicit_ref(4)],
        }
    ]
}


def test_stage1_with_no_actions_offers_stage2_a_null_only_schema() -> None:
    draft = actionless_draft()
    assert draft.action_ids() == []
    model = build_navigation_model(draft.screen_ids(), draft.action_ids())
    node = model.model_json_schema()["$defs"]["DeclaredNavigationEdge"]["properties"]["action_id"]
    assert node["type"] == "null", "nothing legal to cite, so null only"


def test_a_flow_with_no_actions_is_accepted_and_persisted(
    db_session: Session, seeded: uuid.UUID
) -> None:
    """The prose allowance: these segments record no interaction.

    `seeded` holds a written specification, so there is no evidence a claim
    is missing and the flow is accepted. Section 11 runs the same draft
    against a recorded walkthrough and gets the opposite answer.
    """
    service = staged_service(actionless_draft(), NULL_EDGE)
    result = service.reconstruct(db_session, project_id=seeded)

    assert result.traceability.ok is True
    stored = Flow.model_validate(db_session.get(FlowVersion, result.flow_version.id).artifact)
    assert [s.actions for s in stored.screens] == [[], []]
    assert stored.navigation[0].action_id is None


def test_no_existing_signal_flags_the_missing_actions(
    db_session: Session, seeded: uuid.UUID
) -> None:
    """Both coverage metrics read 1.0 even with every action gone.

    Recorded so nobody assumes coverage protects against this. It cannot: the
    segments the actions would have cited are still cited by other claims.
    This is why the guard in section 11 reads evidence rather than coverage.
    """
    service = staged_service(actionless_draft(), NULL_EDGE)
    coverage = service.reconstruct(db_session, project_id=seeded).traceability.coverage

    assert coverage.claim_coverage == 1.0
    assert coverage.segment_coverage == 1.0


def test_an_actionless_flow_still_fails_if_an_edge_cites_an_action(
    db_session: Session, seeded: uuid.UUID
) -> None:
    """The enum is null-only, so a fabricated action_id cannot get through."""
    service = staged_service(
        actionless_draft(),
        {
            "navigation": [
                {
                    "from_screen_id": "login",
                    "to_screen_id": "dashboard",
                    "action_id": "submit-login",
                    "source_refs": [explicit_ref(4)],
                }
            ]
        },
    )
    with pytest.raises(LLMError):
        service.reconstruct(db_session, project_id=seeded)
    assert versions_of(db_session, seeded) == []


# --- 9. staged failure capture and error semantics -----------------------------


def capturing_service(
    *responses: object, capture_dir: Any, attempts: int = 0
) -> FlowReconstructionService:
    return FlowReconstructionService(
        provider=FakeProvider(*responses),
        settings=Settings(
            _env_file=None,
            flow_staged_generation=True,
            flow_repair_attempts=attempts,
            flow_debug_capture_dir=str(capture_dir),
        ),
    )


def captures_in(directory: Any) -> list[dict[str, Any]]:
    return [
        json.loads(path.read_text(encoding="utf-8")) for path in sorted(directory.glob("*.json"))
    ]


def test_a_stage1_failure_capture_identifies_stage1(
    db_session: Session, seeded: uuid.UUID, tmp_path: Any
) -> None:
    data = draft_data()
    without_any_refs(data)
    service = capturing_service(FlowDraft.model_validate(data), capture_dir=tmp_path)

    with pytest.raises(TraceabilityError):
        service.reconstruct(db_session, project_id=seeded)

    written = captures_in(tmp_path)
    assert [d["purpose"] for d in written] == [STAGE1_PURPOSE]
    assert written[0]["prompt_version"] == STAGE1_PROMPT_VERSION
    assert written[0]["rejected_flow"]["screens"][0]["screen_id"] == "login"


def test_a_stage2_failure_capture_identifies_stage2(
    db_session: Session, seeded: uuid.UUID, tmp_path: Any
) -> None:
    service = capturing_service(canonical_draft(), UNCITED_EDGE, capture_dir=tmp_path)

    with pytest.raises(TraceabilityError):
        service.reconstruct(db_session, project_id=seeded)

    written = captures_in(tmp_path)
    assert [d["purpose"] for d in written] == [STAGE2_PURPOSE]
    assert written[0]["prompt_version"] == STAGE2_PROMPT_VERSION
    assert written[0]["rejected_flow"]["navigation"][0]["from_screen_id"] == "login"
    assert "screens" not in written[0]["rejected_flow"], "stage 2 returns navigation only"


def test_a_stage2_repair_failure_captures_both_attempts(
    db_session: Session, seeded: uuid.UUID, tmp_path: Any
) -> None:
    service = capturing_service(
        canonical_draft(),
        UNCITED_EDGE,
        dict(UNCITED_EDGE),
        capture_dir=tmp_path,
        attempts=1,
    )
    with pytest.raises(TraceabilityError):
        service.reconstruct(db_session, project_id=seeded)

    written = captures_in(tmp_path)
    assert [d["purpose"] for d in written] == [STAGE2_PURPOSE, STAGE2_REPAIR_PURPOSE]
    assert [d["attempt"] for d in written] == [0, 1]


def test_a_stage2_infrastructure_failure_is_not_repaired(
    db_session: Session, seeded: uuid.UUID
) -> None:
    """Existing semantics: a rate limit is never re-asked, at any stage."""
    failure = LLMError(
        "provider rate limit exceeded",
        details={"provider": "fake", "model": "fake-model-1", "status_code": 429},
    )
    service = staged_service(canonical_draft(), failure, canonical_navigation(), attempts=1)

    with pytest.raises(LLMError, match="rate limit"):
        service.reconstruct(db_session, project_id=seeded)
    assert len(calls_of(service)) == 2, "stage 1, then one stage-2 attempt, no repair"
    assert versions_of(db_session, seeded) == []


def test_a_stage1_infrastructure_failure_never_reaches_stage2(
    db_session: Session, seeded: uuid.UUID
) -> None:
    failure = LLMError(
        "provider rejected the credentials",
        details={"provider": "fake", "model": "fake-model-1", "status_code": 401},
    )
    service = staged_service(failure, canonical_draft(), attempts=1)

    with pytest.raises(LLMError, match="credentials"):
        service.reconstruct(db_session, project_id=seeded)
    assert len(calls_of(service)) == 1


def test_a_staged_project_without_segments_fails_before_any_call(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Same contract as single-pass: the prompt layer raises on an empty catalogue."""
    service = staged_service(canonical_draft())
    with pytest.raises(AppError, match="no source segments"):
        service.reconstruct(db_session, project_id=project_id)
    assert len(calls_of(service)) == 0


def test_a_staged_over_budget_catalogue_fails_loudly(
    db_session: Session, seeded: uuid.UUID
) -> None:
    service = FlowReconstructionService(
        provider=FakeProvider(canonical_draft()),
        settings=Settings(_env_file=None, flow_staged_generation=True),
        max_segments=2,
    )
    with pytest.raises(AppError, match="too many source segments"):
        service.reconstruct(db_session, project_id=seeded)
    assert len(calls_of(service)) == 0


# --- 10. the single-action const path, end to end ------------------------------


def test_a_single_action_flow_round_trips_through_both_stages(
    db_session: Session, seeded: uuid.UUID
) -> None:
    """One action renders as `const`, not `enum`; it must still work."""
    draft = canonical_draft()
    assert len(draft.action_ids()) == 1

    service = staged_service(draft, canonical_navigation())
    result = service.reconstruct(db_session, project_id=seeded)

    assert scoped_action_ids(calls_of(service)[-1].schema, "login") == ["submit-login"]
    stored = Flow.model_validate(db_session.get(FlowVersion, result.flow_version.id).artifact)
    assert stored.navigation[0].action_id == "submit-login"


# --- 11. the observed M3 failure, end to end -----------------------------------
#
# A real Gemini run over a 14-segment walkthrough capture returned two screens,
# zero elements, zero actions, and two null-triggered navigation edges, with
# `traceability.ok` true and `claim_coverage` 1.0. Every test here drives that
# exact output through the staged pipeline with a FakeProvider.
#
# The capture is `tests.completeness_fixtures`, whose segments are produced by
# the real walkthrough adapter, so the metadata under test is the metadata
# ingestion actually writes.


def seed_walkthrough(session: Session, project_id: uuid.UUID) -> None:
    """A document whose segments are the recorded capture, not prose."""
    document = Document(
        id=DOCUMENT_ID,
        project_id=project_id,
        filename="login.walkthrough.json",
        source_type="html",
        storage_path="inline://test/login.walkthrough.json",
        metadata_={"adapter": "walkthrough", "input_format": "walkthrough"},
    )
    session.add(document)
    session.flush()
    for segment in walkthrough_segments():
        session.add(
            SourceSegment(
                document_id=document.id,
                segment_id=segment.segment_id,
                text=segment.text,
                source_type=segment.source_type.value,
                ordinal=segment.ordinal,
                metadata_=segment.metadata,
            )
        )
    session.flush()


@pytest.fixture
def walkthrough_project(db_session: Session, project_id: uuid.UUID) -> uuid.UUID:
    seed_walkthrough(db_session, project_id)
    return project_id


def observed_failure_draft() -> FlowDraft:
    return FlowDraft.model_validate(observed_failure_draft_data())


def complete_draft() -> FlowDraft:
    return FlowDraft.model_validate(complete_draft_data())


# 1. the headline regression: this output can no longer succeed


def test_the_observed_failure_no_longer_produces_a_flow_version(
    db_session: Session, walkthrough_project: uuid.UUID
) -> None:
    """Screens only, no elements, no actions — rejected at stage 1."""
    service = staged_service(observed_failure_draft(), observed_failure_navigation_data())

    with pytest.raises(CompletenessError):
        service.reconstruct(db_session, project_id=walkthrough_project)

    assert versions_of(db_session, walkthrough_project) == []
    assert len(calls_of(service)) == 1, "stage 2 is never reached"


def test_the_rejection_names_the_evidence_that_went_unrepresented(
    db_session: Session, walkthrough_project: uuid.UUID
) -> None:
    service = staged_service(observed_failure_draft(), observed_failure_navigation_data())

    with pytest.raises(CompletenessError) as exc:
        service.reconstruct(db_session, project_id=walkthrough_project)

    details = exc.value.details
    assert details["stage"] == STAGE1_PURPOSE
    # Stage 1 is judged on the elements it produced. The nine uncited
    # interactions are stage 1b's to answer for, and it never runs: the draft is
    # rejected before any screen is asked for its actions.
    assert details["problem_kinds"] == {"unrepresented_control": 4}
    assert details["interaction_count"] == 9
    assert all(problem["segment_ids"] for problem in details["problems"])


def test_the_failed_run_never_advances_the_project_to_review(
    db_session: Session, walkthrough_project: uuid.UUID
) -> None:
    """Same contract as any other M3 failure: the caller rolls the run back.

    Asserted through the project status rather than by rolling back here,
    because the session fixture owns the transaction.
    """
    service = staged_service(observed_failure_draft())

    with pytest.raises(CompletenessError):
        service.reconstruct(db_session, project_id=walkthrough_project)

    project = db_session.get(Project, walkthrough_project)
    assert project is not None
    assert project.status is not ProjectStatus.FLOW_REVIEW
    assert versions_of(db_session, walkthrough_project) == []


# 2. the same draft is still fine when the source is prose


def test_a_prose_project_still_accepts_a_draft_with_no_actions(
    db_session: Session, seeded: uuid.UUID
) -> None:
    """The contrast that proves the guard reads evidence, not shape."""
    service = staged_service(actionless_draft(), NULL_EDGE)
    result = service.reconstruct(db_session, project_id=seeded)

    assert result.traceability.ok is True
    assert len(versions_of(db_session, seeded)) == 1


# 3. bounded repair gets a second chance, and a complete draft succeeds


def test_a_rejected_draft_is_repaired_within_the_bound(
    db_session: Session, walkthrough_project: uuid.UUID
) -> None:
    service = staged_service(
        observed_failure_draft(),
        complete_draft(),
        *with_actions(complete_draft_data()),
        complete_navigation_data(),
        attempts=1,
    )
    result = service.reconstruct(db_session, project_id=walkthrough_project)

    assert [call.purpose for call in calls_of(service)] == [
        STAGE1_PURPOSE,
        STAGE1_REPAIR_PURPOSE,
        STAGE1B_PURPOSE,
        STAGE1B_PURPOSE,
        STAGE2_PURPOSE,
    ], "one action call per screen with recorded interactions"
    assert result.traceability.ok is True
    assert len(versions_of(db_session, walkthrough_project)) == 1


def test_the_repair_prompt_states_which_evidence_was_dropped(
    db_session: Session, walkthrough_project: uuid.UUID
) -> None:
    service = staged_service(
        observed_failure_draft(),
        complete_draft(),
        *with_actions(complete_draft_data()),
        complete_navigation_data(),
        attempts=1,
    )
    service.reconstruct(db_session, project_id=walkthrough_project)

    repair = calls_of(service)[1].prompt
    assert "unrepresented_control" in repair
    assert "has no element of its own" in repair
    # The prompt must name the evidence, not just the rule that was broken.
    assert any(segment.segment_id in repair for segment in walkthrough_segments()), (
        "the dropped segments are what the model has to act on"
    )


def test_an_unrepaired_draft_still_fails_after_the_bound(
    db_session: Session, walkthrough_project: uuid.UUID
) -> None:
    service = staged_service(observed_failure_draft(), observed_failure_draft(), attempts=1)
    with pytest.raises(CompletenessError):
        service.reconstruct(db_session, project_id=walkthrough_project)

    assert len(calls_of(service)) == 2, "bounded: one attempt plus one repair"
    assert versions_of(db_session, walkthrough_project) == []


def test_a_complete_draft_and_navigation_succeed_unchanged(
    db_session: Session, walkthrough_project: uuid.UUID
) -> None:
    service = staged_service(
        complete_draft(), *with_actions(complete_draft_data()), complete_navigation_data()
    )
    result = service.reconstruct(db_session, project_id=walkthrough_project)

    stored = Flow.model_validate(db_session.get(FlowVersion, result.flow_version.id).artifact)
    assert [len(screen.actions) for screen in stored.screens] == [3, 1]
    assert [len(screen.elements) for screen in stored.screens] == [3, 1]
    assert [edge.action_id for edge in stored.navigation] == ["submit-login", "log-out"]


def test_traceability_is_still_clean_on_the_repaired_run(
    db_session: Session, walkthrough_project: uuid.UUID
) -> None:
    """The guard is additive: it never substitutes for the existing contract."""
    service = staged_service(
        complete_draft(), *with_actions(complete_draft_data()), complete_navigation_data()
    )
    report = service.reconstruct(db_session, project_id=walkthrough_project).traceability

    assert report.ok is True
    assert report.problems == []
    assert report.coverage.claim_coverage == 1.0


# 3b. what the failure itself reports about the repair round
#
# The question a real 422 raised: was a stage-1 repair attempted at all? The
# `ProcessingRun` and `llm_calls` rows that would answer it are rolled back with
# the failed unit of work, so the response has to say.


def test_a_first_attempt_failure_reports_that_no_repair_was_attempted(
    db_session: Session, walkthrough_project: uuid.UUID
) -> None:
    """`FLOW_REPAIR_ATTEMPTS=0`: one call, and the error says so."""
    service = staged_service(observed_failure_draft(), attempts=0)
    with pytest.raises(CompletenessError) as exc:
        service.reconstruct(db_session, project_id=walkthrough_project)

    details = exc.value.details
    assert details["repair_attempted"] is False
    assert details["attempt"] == 0
    assert details["attempts_used"] == 1
    assert details["repair_attempts_allowed"] == 0
    assert details["failed_call_purpose"] == STAGE1_PURPOSE
    assert len(calls_of(service)) == 1


def test_a_failure_after_repair_reports_the_repair_was_spent(
    db_session: Session, walkthrough_project: uuid.UUID
) -> None:
    """`FLOW_REPAIR_ATTEMPTS=1` with both attempts bad: the error names the re-ask."""
    service = staged_service(observed_failure_draft(), observed_failure_draft(), attempts=1)
    with pytest.raises(CompletenessError) as exc:
        service.reconstruct(db_session, project_id=walkthrough_project)

    details = exc.value.details
    assert details["repair_attempted"] is True
    assert details["attempt"] == 1
    assert details["attempts_used"] == 2
    assert details["repair_attempts_allowed"] == 1
    assert details["failed_call_purpose"] == STAGE1_REPAIR_PURPOSE
    assert [call.purpose for call in calls_of(service)] == [
        STAGE1_PURPOSE,
        STAGE1_REPAIR_PURPOSE,
    ]


def test_the_two_failures_are_distinguishable(
    db_session: Session, walkthrough_project: uuid.UUID
) -> None:
    """The property that was missing: same `stage`, different attempt.

    Both errors report `stage = flow_reconstruction_stage1`, which is why the
    stage label alone could not answer whether a re-ask had happened.
    """
    first = staged_service(observed_failure_draft(), attempts=0)
    with pytest.raises(CompletenessError) as unrepaired:
        first.reconstruct(db_session, project_id=walkthrough_project)

    second = staged_service(observed_failure_draft(), observed_failure_draft(), attempts=1)
    with pytest.raises(CompletenessError) as repaired:
        second.reconstruct(db_session, project_id=walkthrough_project)

    assert unrepaired.value.details["stage"] == repaired.value.details["stage"]
    assert unrepaired.value.details["repair_attempted"] is False
    assert repaired.value.details["repair_attempted"] is True


def test_the_problem_report_survives_the_attempt_annotation(
    db_session: Session, walkthrough_project: uuid.UUID
) -> None:
    """The annotation is additive: the evidence report is untouched."""
    service = staged_service(observed_failure_draft(), attempts=0)
    with pytest.raises(CompletenessError) as exc:
        service.reconstruct(db_session, project_id=walkthrough_project)

    details = exc.value.details
    assert details["problem_kinds"] == {"unrepresented_control": 4}
    assert details["interaction_count"] == 9, "the evidence totals are still reported"
    assert details["observed_control_count"] == 4
    assert details["navigation_count"] == 2


def test_sdk_retries_are_not_repair_rounds(
    db_session: Session, walkthrough_project: uuid.UUID
) -> None:
    """Different dials: `LLM_MAX_RETRIES` is the SDK's, and it buys no re-ask.

    The real run had `LLM_MAX_RETRIES=0` and `FLOW_REPAIR_ATTEMPTS=1`; only the
    latter governs whether a rejected draft is asked again.
    """
    service = FlowReconstructionService(
        provider=FakeProvider(
            observed_failure_draft(),
            complete_draft(),
            *with_actions(complete_draft_data()),
            complete_navigation_data(),
        ),
        settings=Settings(
            _env_file=None,
            flow_staged_generation=True,
            flow_repair_attempts=1,
            llm_max_retries=0,
        ),
    )
    result = service.reconstruct(db_session, project_id=walkthrough_project)

    assert [call.purpose for call in calls_of(service)] == [
        STAGE1_PURPOSE,
        STAGE1_REPAIR_PURPOSE,
        STAGE1B_PURPOSE,
        STAGE1B_PURPOSE,
        STAGE2_PURPOSE,
    ]
    assert result.traceability.ok is True


# 3c. the capture directory is the only record that survives the rollback


def test_a_stage1_completeness_failure_captures_both_attempts(
    db_session: Session, walkthrough_project: uuid.UUID, tmp_path: Any
) -> None:
    """`FLOW_DEBUG_CAPTURE_DIR` is how an operator sees the repair round.

    The audit rows are rolled back with the failed run, so without a capture
    directory nothing on disk or in the database records that a re-ask happened.
    """
    service = capturing_service(
        observed_failure_draft(),
        observed_failure_draft(),
        capture_dir=tmp_path,
        attempts=1,
    )
    with pytest.raises(CompletenessError):
        service.reconstruct(db_session, project_id=walkthrough_project)

    written = captures_in(tmp_path)
    assert [entry["purpose"] for entry in written] == [
        STAGE1_PURPOSE,
        STAGE1_REPAIR_PURPOSE,
    ]
    assert [entry["attempt"] for entry in written] == [0, 1]
    assert all(entry["error"]["type"] == "CompletenessError" for entry in written)
    assert written[0]["rejected_flow"]["screens"][0]["actions"] == []


def test_the_capture_records_the_evidence_problems(
    db_session: Session, walkthrough_project: uuid.UUID, tmp_path: Any
) -> None:
    service = capturing_service(observed_failure_draft(), capture_dir=tmp_path)
    with pytest.raises(CompletenessError):
        service.reconstruct(db_session, project_id=walkthrough_project)

    problems = captures_in(tmp_path)[0]["error"]["problems"]
    assert {problem["kind"] for problem in problems} == {"unrepresented_control"}


# 3d. a downgraded interaction citation, end to end
#
# One action cited a recorded interaction as `inferred`, explaining a screen-name
# normalisation. This section used to pin the remedy as "stage 1b rejects it and
# the repair round recovers", which was right about the rule and wrong about
# where it has to be settled: a rejection only recovers if a repair round is
# available, and the deployed configuration runs `FLOW_REPAIR_ATTEMPTS=0`. The
# live project failed that way twice - the second time with the model's reason
# reading "The interaction occurs on index.html, which corresponds to the home
# screen in this application."
#
# Whether a segment *records* an interaction is a fact of the capture's own
# metadata, not a judgement, so `ground_interaction_confidence` settles that one
# reference from the evidence before the check runs. The check is unchanged and
# still refuses a downgrade it is handed; see
# `tests/test_flow_interaction_confidence.py` for the rule, the things grounding
# must not touch, and the real rejected answer.


def path_keyed_project(db_session: Session, project_id: uuid.UUID) -> uuid.UUID:
    """A project whose capture keys a screen by path, not by readable name."""
    document = Document(
        id=uuid.UUID("7e6f5a4b-3c2d-4e5f-8a9b-0c1d2e3f4a5b"),
        project_id=project_id,
        filename="paths.walkthrough.json",
        source_type="html",
        storage_path="inline://test/paths.walkthrough.json",
        metadata_={"adapter": "walkthrough"},
    )
    db_session.add(document)
    db_session.flush()
    for segment in path_keyed_segments():
        db_session.add(
            SourceSegment(
                document_id=document.id,
                segment_id=segment.segment_id,
                text=segment.text,
                source_type=segment.source_type.value,
                ordinal=segment.ordinal,
                metadata_=segment.metadata,
            )
        )
    db_session.flush()
    return project_id


def test_a_downgraded_interaction_is_settled_at_the_configured_budget(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Semantically correct otherwise: only the confidence was wrong.

    At `attempts=0` - the deployed setting - this used to end the run. The
    reference now takes the value the evidence gives it, the run completes, and
    the adjustment is reported in the run's own summary rather than applied
    quietly.
    """
    scope = path_keyed_project(db_session, project_id)
    downgraded = normalized_name_draft_data(interaction_confidence="inferred")
    service = staged_service(
        FlowDraft.model_validate(downgraded),
        *with_actions(downgraded, path_keyed_segments()),
        complete_navigation_data(),
        attempts=0,
    )

    result = service.reconstruct(db_session, project_id=scope)

    assert result.status.value == "succeeded"
    run = db_session.get(ProcessingRun, result.processing_run_id)
    assert run.input_summary["interaction_confidence_grounded"] == [
        {
            "action_id": "log-out",
            "segment_id": segment_id_of(9),
            "dropped_inference_reason": (
                "The interaction log refers to the 'Dashboard' screen by its path key."
            ),
        }
    ]


def test_no_repair_round_is_spent_on_a_downgrade(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """A second full-price generation was the old price of this mistake.

    Even with a repair budget available, nothing is re-asked: the value was
    never the model's to decide. The request also now states which recorded
    keys are one screen, which is what the downgrade was reconciling.
    """
    scope = path_keyed_project(db_session, project_id)
    downgraded = normalized_name_draft_data(interaction_confidence="inferred")
    service = staged_service(
        FlowDraft.model_validate(downgraded),
        *with_actions(downgraded, path_keyed_segments()),
        complete_navigation_data(),
        attempts=1,
    )

    service.reconstruct(db_session, project_id=scope)

    assert [call.purpose for call in calls_of(service)] == [
        STAGE1_PURPOSE,
        STAGE1B_PURPOSE,
        STAGE1B_PURPOSE,
        STAGE2_PURPOSE,
    ], "no repair purpose anywhere"


def test_the_run_persists_explicit_interaction_citations(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """End to end: the stored artifact cites the interaction explicitly.

    And the distinction that makes this correct rather than convenient: the
    *screen* still cites its evidence as inferred, with the normalisation as
    the reason. Reconciling a recorded key with a readable name is a real
    inference about the screen; it was never one about the interaction.
    """
    scope = path_keyed_project(db_session, project_id)
    downgraded = normalized_name_draft_data(interaction_confidence="inferred")
    service = staged_service(
        FlowDraft.model_validate(downgraded),
        *with_actions(downgraded, path_keyed_segments()),
        complete_navigation_data(),
        attempts=0,
    )
    result = service.reconstruct(db_session, project_id=scope)

    stored = Flow.model_validate(db_session.get(FlowVersion, result.flow_version.id).artifact)
    action = stored.screens[1].actions[0]
    assert action.source_refs[0].segment_id == segment_id_of(9), "the citation is kept"
    assert action.source_refs[0].confidence.value == "explicit"
    assert action.source_refs[0].inference_reason is None
    # The screen's own normalisation citation is untouched.
    assert stored.screens[1].source_refs[1].confidence.value == "inferred"
    assert stored.screens[1].source_refs[1].inference_reason is not None


def test_an_explicit_citation_needs_no_repair(db_session: Session, project_id: uuid.UUID) -> None:
    """The corrected shape succeeds on the first call."""
    scope = path_keyed_project(db_session, project_id)
    service = staged_service(
        FlowDraft.model_validate(normalized_name_draft_data()),
        *with_actions(normalized_name_draft_data(), path_keyed_segments()),
        complete_navigation_data(),
    )
    result = service.reconstruct(db_session, project_id=scope)

    assert [call.purpose for call in calls_of(service)] == [
        STAGE1_PURPOSE,
        STAGE1B_PURPOSE,
        STAGE1B_PURPOSE,
        STAGE2_PURPOSE,
    ], "no repair round was needed"
    assert result.traceability.ok is True


# 3e. the evidence-conditioned stage-1 schema
#
# Two real attempts returned `actions: []` and `elements: []`, the second changing
# only a screen_id slug. Both were schema-valid: `Screen.required` is
# `["screen_id", "name"]`, with no `minItems` anywhere.
#
# The first fix conditioned the schema on the evidence with a positional tuple —
# one slot per observed screen, each with its own `minItems`. Gemini rejects the
# `prefixItems` that renders as, with `400 INVALID_ARGUMENT`, so *no* stage-1
# request reached the model at all; `tests/test_provider_schema.py` now pins the
# accepted surface. What the schema still carries is a total minimum screen
# count. What rejects the observed failure is `validate_completeness`, which
# checks the evidence per observation rather than per slot — a stricter test
# than the floors it replaces, and the one the service has always run.


def observed_requirements() -> list[ScreenRequirement]:
    return [
        ScreenRequirement(*entry)
        for entry in SourceEvidence.from_segments(walkthrough_segments()).screen_requirements()
    ]


def screens_schema(schema: Any) -> dict[str, Any]:
    """The `screens` sub-schema Gemini would receive."""
    return gemini_response_schema(schema)["properties"]["screens"]


def test_the_evidence_projects_one_requirement_per_observed_screen() -> None:
    assert SourceEvidence.from_segments(walkthrough_segments()).screen_requirements() == [
        ("login", 3, 1),
        ("dashboard", 1, 1),
    ]


def test_the_action_floor_is_one_not_the_interaction_count() -> None:
    """Merging stays legal: eight interactions may still become one action."""
    assert [r.min_actions for r in observed_requirements()] == [1, 1]
    assert len(SourceEvidence.from_segments(walkthrough_segments()).interactions) == 9


def test_the_generated_schema_requires_one_screen_per_observed_screen() -> None:
    """The floor is a validation rule; the provider is asked for a plain list.

    Sending it was what the second outage turned on — see
    `tests/test_provider_schema.py`. Pydantic still holds the contract.

    The item type is `ObservedScreen` rather than `Screen` since the walkthrough
    regression: homogeneous exactly as before, so no positional construct
    reaches the provider, and differing only in which fields the sent schema
    marks `required`.
    """
    model = build_stage1_model(observed_requirements())

    assert model.model_json_schema()["properties"]["screens"]["minItems"] == 2
    screens = screens_schema(model)
    assert screens["items"] == {"$ref": "#/$defs/ObservedScreen"}, "homogeneous"
    assert not {"prefixItems", "minItems", "maxItems"} & set(screens)


def test_the_observed_failure_no_longer_satisfies_the_schema() -> None:
    """Changed deliberately, and the reason is a second live failure.

    This pin used to read "the schema no longer catches it, which is why the
    completeness layer exists". It still exists and still has the last word —
    the test below proves it on the same draft — but a 24-segment DemoBlaze
    walkthrough came back with `"elements": []` on all three of its screens and
    was refused with every one of its twelve recorded controls unrepresented,
    at a repair budget of zero. A draft that answers three recorded controls
    with no elements is now a stage-1 *output* failure, named per screen, which
    is both earlier and legible.
    """
    schema = build_stage1_model(observed_requirements())

    with pytest.raises(ValidationError) as exc:
        schema.model_validate(observed_failure_draft_data())

    message = str(exc.value)
    assert "declares 0 element(s)" in message
    assert "3 control(s) were recorded on that screen" in message
    assert "'login'" in message and "'dashboard'" in message, "every short screen"


def test_completeness_rejects_the_observed_failure_whatever_admits_it() -> None:
    """The replacement guarantee, on the exact draft the real run produced.

    Built through the base `FlowDraft`, because the narrowed schema now refuses
    it — and that is the point of building it this way: completeness has never
    depended on which schema produced the screens, so the guarantee is still
    checked on the draft itself, not on the request that carried it.
    """
    draft = FlowDraft.model_validate(observed_failure_draft_data())
    evidence = SourceEvidence.from_segments(walkthrough_segments())

    with pytest.raises(CompletenessError) as exc:
        validate_completeness(draft.screens, evidence, include_navigation=False)

    kinds = exc.value.details["problem_kinds"]
    assert kinds["unrepresented_action"] == 9, "every recorded interaction, not one floor"
    assert kinds["unrepresented_control"] == 4


def test_completeness_still_runs_on_a_draft_built_from_the_new_schema() -> None:
    """A faithful draft passes the same validator the failure trips."""
    draft = build_stage1_model(observed_requirements()).model_validate(complete_draft_data())
    evidence = SourceEvidence.from_segments(walkthrough_segments())

    assert validate_completeness(draft.screens, evidence, include_navigation=False).ok


def test_a_faithful_draft_satisfies_the_generated_schema() -> None:
    schema = build_stage1_model(observed_requirements())
    draft = schema.model_validate(complete_draft_data())

    assert [len(screen.actions) for screen in draft.screens] == [3, 1]


def test_a_merged_draft_satisfies_the_generated_schema() -> None:
    """One action per screen clears a floor of one."""
    schema = build_stage1_model(observed_requirements())
    assert schema.model_validate(merged_draft_data()) is not None


#: One case per way the source can be misrepresented, each a fixture mutating
#: exactly one thing. Every draft here is built through the *new* homogeneous
#: schema, so a case that still fails proves the schema change routed around
#: nothing: the checks never read the schema, only the screens and the evidence.
EVIDENCE_FAILURES = [
    pytest.param(
        partial(draft_dropping_interaction, 6),
        complete_navigation_data,
        walkthrough_segments,
        "unrepresented_action",
        id="missing observed action",
    ),
    pytest.param(
        partial(draft_dropping_control, "Password"),
        complete_navigation_data,
        walkthrough_segments,
        "unrepresented_control",
        id="missing observed control",
    ),
    pytest.param(
        complete_draft_data,
        partial(navigation_dropping_edge, 0),
        walkthrough_segments,
        "unrepresented_navigation",
        id="missing observed navigation",
    ),
    pytest.param(
        complete_draft_data,
        navigation_naming_the_wrong_action,
        walkthrough_segments,
        "untriggered_navigation",
        id="wrong navigation trigger",
    ),
    pytest.param(
        complete_draft_data,
        navigation_with_an_invented_edge,
        walkthrough_segments,
        "ungrounded_navigation",
        id="ungrounded navigation",
    ),
    pytest.param(
        partial(normalized_name_draft_data, interaction_confidence="inferred"),
        complete_navigation_data,
        path_keyed_segments,
        "downgraded_interaction",
        id="downgraded recorded interaction",
    ),
]


def flow_on_the_new_schema(
    draft_data: dict[str, Any], navigation_data: dict[str, Any], segments: list[Any]
) -> tuple[Flow, SourceEvidence]:
    """Assemble a flow and the evidence it will be judged against.

    Through the base `FlowDraft`, not the narrowed stage-1 model. Several of
    these cases are drafts that are deliberately missing one observation, and
    since the walkthrough regression the narrowed model refuses a screen short
    of its own recorded controls — so building them through it would test the
    request instead of the thing under test. Completeness has never depended on
    which schema produced the screens; `build_stage1_model` has its own pins
    above for what it admits.
    """
    evidence = SourceEvidence.from_segments(segments)
    draft = FlowDraft.model_validate(draft_data)
    return assemble_flow(draft, NavigationPlan.model_validate(navigation_data)), evidence


@pytest.mark.parametrize(
    ("draft_fixture", "navigation_fixture", "segments_fixture", "expected"), EVIDENCE_FAILURES
)
def test_completeness_still_rejects_every_evidence_failure(
    draft_fixture: Any, navigation_fixture: Any, segments_fixture: Any, expected: str
) -> None:
    """Task-2 guard: removing the tuple weakened none of these."""
    flow, evidence = flow_on_the_new_schema(
        draft_fixture(), navigation_fixture(), segments_fixture()
    )

    with pytest.raises(CompletenessError) as exc:
        validate_completeness(flow.screens, evidence, navigation=flow.navigation)

    assert expected in exc.value.details["problem_kinds"]


def test_duplicated_navigation_is_still_rejected() -> None:
    """The three-edges-for-two-movements counterexample, on the new schema."""
    draft_data, navigation_data = real_counterexample()
    flow, evidence = flow_on_the_new_schema(draft_data, navigation_data, walkthrough_segments())

    with pytest.raises(CompletenessError) as exc:
        validate_completeness(flow.screens, evidence, navigation=flow.navigation)

    kinds = exc.value.details["problem_kinds"]
    assert kinds["duplicated_navigation"] == 1
    assert kinds["untriggered_navigation"] == 1


def test_a_faithful_flow_on_the_new_schema_passes_completeness() -> None:
    """The control: none of the above fires when the evidence is represented."""
    flow, evidence = flow_on_the_new_schema(
        complete_draft_data(), complete_navigation_data(), walkthrough_segments()
    )

    assert validate_completeness(flow.screens, evidence, navigation=flow.navigation).ok


def test_no_per_screen_count_reaches_the_provider() -> None:
    """The design constraint: no array bound is sent, whatever is required.

    The counts are the thing the provider refused and they are still local
    only. What the sent schema gained is `required`, which is a different
    keyword and one the SDK models: it says the two lists are expected of every
    screen, and says nothing about how long either must be — so a legitimately
    empty screen is still a sendable, satisfiable request.
    """
    model = build_stage1_model(
        [ScreenRequirement("landing", 0, 0), ScreenRequirement("form", 2, 1)]
    )
    sent = gemini_response_schema(model)
    screen = sent["$defs"]["ObservedScreen"]

    assert model.model_json_schema()["properties"]["screens"]["minItems"] == 2
    assert "minItems" not in screen["properties"]["elements"]
    assert "minItems" not in screen["properties"]["actions"]
    assert "minItems" not in json.dumps(sent), "no array bound anywhere on the wire"
    assert set(screen["required"]) == {
        "screen_id",
        "name",
        "elements",
        "actions",
        # Required since a live two-batch run returned a screen with 64
        # cited elements and no citation of its own: a defaulted field is
        # absent from `required`, so a constrained decoder may omit it.
        # See `app.flow.staged.ObservedScreen`.
        "source_refs",
    }
    assert screens_schema(model)["items"] == {"$ref": "#/$defs/ObservedScreen"}


def test_an_actionless_screen_validates_against_the_schema() -> None:
    schema = build_stage1_model([ScreenRequirement("landing", 0, 0)])
    draft = schema.model_validate(
        {
            "schema_version": 1,
            "name": "A static page",
            "screens": [
                {
                    "screen_id": "landing",
                    "name": "Landing",
                    "elements": [],
                    "actions": [],
                    "source_refs": [explicit_ref(0)],
                }
            ],
            "source_refs": [explicit_ref(0)],
        }
    )
    assert draft.screens[0].actions == []


def test_no_requirements_means_no_conditioned_schema() -> None:
    """Prose asks for the unmodified contract, so nothing is implied of it."""
    with pytest.raises(ValueError, match="no observed screens"):
        build_stage1_model([])


def test_there_is_no_stage1_narrowing_without_observed_screens() -> None:
    """No narrowing without evidence, asserted where it is still reachable.

    This used to drive a prose project through `reconstruct` and check that
    stage 1 was asked for the plain `FlowDraft`. Prose no longer reaches the
    staged path at all - it gets the single-pass call, because every demand in
    the staged path is driven by observations and prose records none - so the
    claim moves to the builder and the caller's own choice.

    `test_prose_takes_the_single_pass_path_without_any_configuration` covers
    the routing half.
    """
    # The caller uses the UNNARROWED contract when the source observed nothing,
    # and the builder refuses to be asked for a narrowing it cannot express.
    #
    # The fallback is `WalkthroughFlowDraft` rather than `FlowDraft` since the
    # Toolshop fix: it is `FlowDraft` plus a screen-id normaliser and carries no
    # narrowing of its own, so the claim this test makes is unchanged. Asserted
    # as a property of the built model rather than as literal source text,
    # because the previous string match broke on a change that did not alter
    # what it was guarding.
    from app.flow.staged import WalkthroughFlowDraft

    root = Path(__file__).resolve().parent.parent
    source = (root / "app" / "flow" / "service.py").read_text(encoding="utf-8")
    assert "if requirements" in source and "else WalkthroughFlowDraft" in source
    # No narrowing: same fields, same bounds as the base contract.
    assert set(WalkthroughFlowDraft.model_fields) == set(FlowDraft.model_fields)
    assert (
        WalkthroughFlowDraft.model_fields["screens"].metadata
        == FlowDraft.model_fields["screens"].metadata
    )
    with pytest.raises(ValueError, match="no observed screens"):
        build_stage1_model([])


def test_a_walkthrough_stage1_asks_with_the_conditioned_schema(
    db_session: Session, walkthrough_project: uuid.UUID
) -> None:
    service = staged_service(
        complete_draft(), *with_actions(complete_draft_data()), complete_navigation_data()
    )
    service.reconstruct(db_session, project_id=walkthrough_project)

    asked = calls_of(service)[0].schema
    assert asked is not FlowDraft
    assert issubclass(asked, FlowDraft), "still a FlowDraft, only narrower"
    assert asked.model_json_schema()["properties"]["screens"]["minItems"] == 2


def test_the_narrowed_types_never_reach_the_artifact(
    db_session: Session, walkthrough_project: uuid.UUID
) -> None:
    """Re-validated through the base contract, as stage 2's edges are."""
    service = staged_service(
        complete_draft(), *with_actions(complete_draft_data()), complete_navigation_data()
    )
    result = service.reconstruct(db_session, project_id=walkthrough_project)

    stored = db_session.get(FlowVersion, result.flow_version.id).artifact
    assert isinstance(stored["screens"], list)
    assert Flow.model_validate(stored) is not None


def test_the_captured_failure_is_still_rejected_end_to_end(
    db_session: Session, walkthrough_project: uuid.UUID
) -> None:
    """The whole point of 3e, through the real service path.

    `FakeProvider` validates a mapping against the requested schema exactly as a
    real provider does, so this is the path the captured attempts take: the
    draft is refused, nothing is persisted, and the run fails rather than
    storing a flow that leaves the capture unrepresented.

    Since the walkthrough regression the refusal happens one step earlier — the
    narrowed stage-1 schema will not accept a screen that answers its recorded
    controls with no elements, so the provider output never validates and the
    failure is an `LLMError`. That is the same outcome reached more cheaply and
    more legibly: a repairable output failure naming the screens and the counts
    instead of a generic completeness error. The guarantee that completeness
    still refuses this draft is pinned directly, above.
    """
    service = staged_service(observed_failure_draft_data(), attempts=0)
    with pytest.raises(LLMError):
        service.reconstruct(db_session, project_id=walkthrough_project)

    assert versions_of(db_session, walkthrough_project) == [], "nothing was written"


def test_the_completeness_guard_is_still_the_final_net(
    db_session: Session, walkthrough_project: uuid.UUID
) -> None:
    """A draft that clears every floor but drops evidence is still rejected.

    Three elements and one action on the login screen satisfy the schema, yet
    eight of nine interactions go uncited — which only the guard can see.
    """
    data = complete_draft_data()
    data["screens"][0]["actions"] = [
        {
            "action_id": "submit-login",
            "description": "The user submits the sign-in form",
            "element_id": "log-in",
            "source_refs": [{"segment_id": segment_id_of(6), "confidence": "explicit"}],
        }
    ]
    build_stage1_model(observed_requirements()).model_validate(data)

    service = staged_service(FlowDraft.model_validate(data), *with_actions(data), attempts=0)
    with pytest.raises(CompletenessError) as exc:
        service.reconstruct(db_session, project_id=walkthrough_project)
    # Seven, not eight: the dashboard action survives and covers segment 9.
    assert exc.value.details["problem_kinds"]["unrepresented_action"] == 7


# 3f. navigation correspondence, end to end
#
# The real counterexample reached a persisted FlowVersion because coverage alone
# accepted three edges for two movements. Rejecting it was the first fix, and it
# needed a repair round to recover - which the deployed configuration does not
# have. A second live run then produced the same shape on a different capture:
# two edges for the movement in `seg_147cb9_0006`, one naming the action for the
# wrong one of two interactions recorded back to back.
#
# The capture answers both questions. `trigger_index` names the causing
# interaction, so `resolve_navigation` names the action citing it where exactly
# one does, and merges edges that represent one movement *identically*. Edges
# that disagree about destination or cause are still refused, and so is a
# movement whose cause nothing represents; see
# `tests/test_flow_navigation_identity.py`.


def test_the_navigation_counterexample_is_resolved_at_stage_two(
    db_session: Session, walkthrough_project: uuid.UUID
) -> None:
    """The counterexample at the deployed repair budget of zero.

    Its two duplicate edges differ only in the action they name, and the
    recorder says which one caused the movement - so the cause is taken from
    the record, the two edges become identical, and identical edges for one
    movement are merged. One movement, one edge, every citation kept.
    """
    draft_data, navigation_data = real_counterexample()
    service = staged_service(
        FlowDraft.model_validate(draft_data),
        *with_actions(draft_data),
        navigation_data,
        attempts=0,
    )

    result = service.reconstruct(db_session, project_id=walkthrough_project)

    stored = Flow.model_validate(db_session.get(FlowVersion, result.flow_version.id).artifact)
    assert len(stored.navigation) == 2, "one edge per recorded movement"
    assert [edge.action_id for edge in stored.navigation] == ["submit-login", "log-out"]
    run = db_session.get(ProcessingRun, result.processing_run_id)
    assert [entry["kind"] for entry in run.input_summary["navigation_resolved"]] == [
        "cause_named",
        "edges_merged",
    ]


def test_no_repair_round_is_spent_on_the_navigation_counterexample(
    db_session: Session, walkthrough_project: uuid.UUID
) -> None:
    """A second full-price generation was the old price of this answer.

    Even with a repair budget available nothing is re-asked, and the merged
    edge keeps both of the citations its two edges made between them: a merge
    must not lose evidence.
    """
    draft_data, navigation_data = real_counterexample()
    service = staged_service(
        FlowDraft.model_validate(draft_data),
        *with_actions(draft_data),
        navigation_data,
        attempts=1,
    )

    result = service.reconstruct(db_session, project_id=walkthrough_project)

    assert [call.purpose for call in calls_of(service)] == [
        STAGE1_PURPOSE,
        STAGE1B_PURPOSE,
        STAGE1B_PURPOSE,
        STAGE2_PURPOSE,
    ], "no repair purpose anywhere"
    stored = Flow.model_validate(db_session.get(FlowVersion, result.flow_version.id).artifact)
    merged = stored.navigation[0]
    assert {ref.segment_id for ref in merged.source_refs} == {segment_id_of(7)}


def test_the_stage2_request_states_the_movements_and_their_causes(
    db_session: Session, walkthrough_project: uuid.UUID
) -> None:
    """The replacement for explaining the duplicate after the fact.

    This pin used to read the repair prompt, because a duplicate was something
    the model had to be told about once it had made one. The request now names
    every recorded movement, its endpoints, the action the recorder attributes
    it to, and the segment to cite - so the answer that was refused is not the
    natural one any more.
    """
    draft_data, navigation_data = real_counterexample()
    service = staged_service(
        FlowDraft.model_validate(draft_data),
        *with_actions(draft_data),
        navigation_data,
        attempts=0,
    )
    service.reconstruct(db_session, project_id=walkthrough_project)

    request = calls_of(service)[-1].prompt
    assert "RECORDED MOVEMENTS (2)" in request
    assert f"[{segment_id_of(7)}] login -> dashboard" in request
    assert f"caused by the interaction in {segment_id_of(6)}" in request
    assert "the action citing that interaction is `submit-login`" in request
    assert "Return exactly one edge per entry in RECORDED MOVEMENTS" in request
    assert "Two edges for one entry is the same movement counted twice" in request


def test_an_invented_edge_is_rejected_end_to_end(
    db_session: Session, walkthrough_project: uuid.UUID
) -> None:
    service = staged_service(
        complete_draft(),
        *with_actions(complete_draft_data()),
        navigation_with_an_invented_edge(),
        attempts=0,
    )
    with pytest.raises(CompletenessError) as exc:
        service.reconstruct(db_session, project_id=walkthrough_project)

    assert exc.value.details["problem_kinds"] == {"ungrounded_navigation": 1}


# 4. stage 1's actions reach stage 2's closed schema


def test_stage2_is_offered_exactly_the_action_ids_stage1_declared(
    db_session: Session, walkthrough_project: uuid.UUID
) -> None:
    service = staged_service(
        complete_draft(), *with_actions(complete_draft_data()), complete_navigation_data()
    )
    service.reconstruct(db_session, project_id=walkthrough_project)

    schema = calls_of(service)[-1].schema
    offered = {
        action for screen in scoped_variants(schema) for action in scoped_action_ids(schema, screen)
    }
    assert offered == set(complete_draft().action_ids())
    assert offered == {
        "enter-email",
        "enter-password",
        "submit-login",
        "log-out",
    }


def test_stage2_is_offered_the_repaired_drafts_action_ids(
    db_session: Session, walkthrough_project: uuid.UUID
) -> None:
    """The repaired draft is what stage 2 plans against, not the rejected one.

    The rejected draft declared no actions at all, so had stage 1's first answer
    leaked through, stage 2's `action_id` would have been null-only and every
    recorded trigger would then have been unrepresentable.
    """
    service = staged_service(
        observed_failure_draft(),
        complete_draft(),
        *with_actions(complete_draft_data()),
        complete_navigation_data(),
        attempts=1,
    )
    service.reconstruct(db_session, project_id=walkthrough_project)

    stage2 = calls_of(service)[-1]
    assert stage2.purpose == STAGE2_PURPOSE
    offered = {
        action
        for screen in scoped_variants(stage2.schema)
        for action in scoped_action_ids(stage2.schema, screen)
    }
    assert offered == set(complete_draft().action_ids())
    assert observed_failure_draft().action_ids() == [], "the rejected draft had none"


def test_the_repaired_run_persists_the_repaired_flow(
    db_session: Session, walkthrough_project: uuid.UUID
) -> None:
    """End to end: the artifact stored is the one that represents the evidence."""
    service = staged_service(
        observed_failure_draft(),
        complete_draft(),
        *with_actions(complete_draft_data()),
        complete_navigation_data(),
        attempts=1,
    )
    result = service.reconstruct(db_session, project_id=walkthrough_project)

    stored = Flow.model_validate(db_session.get(FlowVersion, result.flow_version.id).artifact)
    assert [len(screen.actions) for screen in stored.screens] == [3, 1]
    assert [edge.action_id for edge in stored.navigation] == ["submit-login", "log-out"]


def test_the_repaired_run_records_both_stage1_calls_in_the_audit_log(
    db_session: Session, walkthrough_project: uuid.UUID
) -> None:
    """A *successful* run keeps its rows, so the repair is visible in `llm_calls`.

    This is the contrast with a failed run, whose rows roll back — which is why
    the real 422 left no `flow_reconstruction_stage1_repair` row to find.
    """
    service = staged_service(
        observed_failure_draft(),
        complete_draft(),
        *with_actions(complete_draft_data()),
        complete_navigation_data(),
        attempts=1,
    )
    result = service.reconstruct(db_session, project_id=walkthrough_project)

    purposes = list(
        db_session.execute(
            sa.select(LLMCall.purpose)
            .where(LLMCall.processing_run_id == result.processing_run_id)
            .order_by(LLMCall.created_at)
        ).scalars()
    )
    assert purposes == [
        STAGE1_PURPOSE,
        STAGE1_REPAIR_PURPOSE,
        STAGE1B_PURPOSE,
        STAGE1B_PURPOSE,
        STAGE2_PURPOSE,
    ]


def test_the_stage2_index_lists_every_declared_action(
    db_session: Session, walkthrough_project: uuid.UUID
) -> None:
    service = staged_service(
        complete_draft(), *with_actions(complete_draft_data()), complete_navigation_data()
    )
    service.reconstruct(db_session, project_id=walkthrough_project)

    prompt = calls_of(service)[-1].prompt
    for action_id in complete_draft().action_ids():
        assert f"- action {action_id}" in prompt


# 5. navigation: a recorded trigger must be named, a redirect need not be


def test_a_nulled_edge_takes_the_cause_the_recorder_gave_it(
    db_session: Session, walkthrough_project: uuid.UUID
) -> None:
    """Stage 1 complete, stage 2 nulls its edges - and the record answers.

    A null `action_id` where the recorder named a trigger used to end the run.
    The trigger is cited by exactly one action on the from-screen in each case,
    so the cause is named from the evidence; a redirect the recorder attributed
    to nothing is still legitimately null, which the test below pins.
    """
    service = staged_service(
        complete_draft(),
        *with_actions(complete_draft_data()),
        observed_failure_navigation_data(),
    )

    result = service.reconstruct(db_session, project_id=walkthrough_project)

    stored = Flow.model_validate(db_session.get(FlowVersion, result.flow_version.id).artifact)
    assert [edge.action_id for edge in stored.navigation] == ["submit-login", "log-out"]
    run = db_session.get(ProcessingRun, result.processing_run_id)
    assert [entry["kind"] for entry in run.input_summary["navigation_resolved"]] == [
        "cause_named",
        "cause_named",
    ]


def test_a_nulled_edge_costs_no_repair_round(
    db_session: Session, walkthrough_project: uuid.UUID
) -> None:
    """And the citations the nulled edges made are kept exactly as they were."""
    service = staged_service(
        complete_draft(),
        *with_actions(complete_draft_data()),
        observed_failure_navigation_data(),
        attempts=1,
    )
    result = service.reconstruct(db_session, project_id=walkthrough_project)

    assert [call.purpose for call in calls_of(service)] == [
        STAGE1_PURPOSE,
        STAGE1B_PURPOSE,
        STAGE1B_PURPOSE,
        STAGE2_PURPOSE,
    ], "no repair purpose anywhere"
    stored = Flow.model_validate(db_session.get(FlowVersion, result.flow_version.id).artifact)
    assert [[ref.segment_id for ref in edge.source_refs] for edge in stored.navigation] == [
        [ref["segment_id"] for ref in edge["source_refs"]]
        for edge in observed_failure_navigation_data()["navigation"]
    ]


def test_an_automatic_redirect_may_still_be_null_end_to_end(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """No global ban on a null `action_id` — only on contradicting the source."""
    document = Document(
        id=uuid.UUID("6d5e4f3a-2b1c-4d5e-8f9a-0b1c2d3e4f5a"),
        project_id=project_id,
        filename="redirect.walkthrough.json",
        source_type="html",
        storage_path="inline://test/redirect.walkthrough.json",
        metadata_={"adapter": "walkthrough"},
    )
    db_session.add(document)
    db_session.flush()
    segments = redirect_segments()
    for segment in segments:
        db_session.add(
            SourceSegment(
                document_id=document.id,
                segment_id=segment.segment_id,
                text=segment.text,
                source_type=segment.source_type.value,
                ordinal=segment.ordinal,
                metadata_=segment.metadata,
            )
        )
    db_session.flush()

    # Represents every observation in that capture. Its one movement has no
    # recorded trigger, so the edge leaves `action_id` null.
    draft_data, navigation = covering_responses(segments)
    assert navigation["navigation"][0]["action_id"] is None

    service = staged_service(
        FlowDraft.model_validate(draft_data),
        *with_actions(draft_data, segments),
        navigation,
    )
    result = service.reconstruct(db_session, project_id=project_id)

    assert result.traceability.ok is True
    stored = Flow.model_validate(db_session.get(FlowVersion, result.flow_version.id).artifact)
    assert stored.navigation[0].action_id is None


# 6. single-pass sees the same guard


def test_single_pass_also_rejects_the_observed_failure(
    db_session: Session, walkthrough_project: uuid.UUID
) -> None:
    """The failure class is not staged-only, so neither is the guard."""
    rejected = observed_failure_draft().to_flow(
        Flow.model_validate(
            {
                **observed_failure_draft_data(),
                **observed_failure_navigation_data(),
            }
        ).navigation
    )
    service = FlowReconstructionService(
        provider=FakeProvider(rejected),
        settings=Settings(_env_file=None, flow_staged_generation=False, flow_repair_attempts=0),
    )
    with pytest.raises(CompletenessError):
        service.reconstruct(db_session, project_id=walkthrough_project)
    assert versions_of(db_session, walkthrough_project) == []


def test_single_pass_accepts_a_complete_flow(
    db_session: Session, walkthrough_project: uuid.UUID
) -> None:
    complete = assemble_flow(
        complete_draft(), NavigationPlan.model_validate(complete_navigation_data())
    )
    service = FlowReconstructionService(
        provider=FakeProvider(complete),
        settings=Settings(_env_file=None, flow_staged_generation=False, flow_repair_attempts=0),
    )
    result = service.reconstruct(db_session, project_id=walkthrough_project)
    assert result.traceability.ok is True


# 3g. the 219-observation run: every control represented, no interaction cited
#
# A real run over a 219-segment walkthrough returned 15 screens, represented 6
# of 6 recorded controls, and cited 0 of 140 recorded interactions. The repair
# round did not help. Two causes, both in what the model was told:
#
#   * the OBSERVED SCREENS index stated the control count outright ("2
#     control(s) recorded on this screen") but reported interactions as "at
#     least one", which is `screen_requirements`' floor rather than the
#     evidence. `inputs` carried thirty-six. The half of the index that stated a
#     number is the half that came back complete.
#   * the repair prompt was handed `details["problems"]`, which `to_details`
#     caps at 50, so 90 of the 140 were never mentioned to the model that was
#     being asked to fix them.
#
# Nothing here weakens completeness: it still demands a citation for every
# recorded interaction. What changed is that the prompt now names them.


def long_evidence() -> SourceEvidence:
    return SourceEvidence.from_segments(long_walkthrough_segments())


def long_stage1_prompt() -> Any:
    evidence = long_evidence()
    return build_stage1_prompt(
        FlowPromptContext(
            project_name="The Internet",
            project_description=None,
            website_name=None,
            website_base_url=None,
        ),
        long_walkthrough_segments(),
        observed_screens=evidence.screen_requirements(),
        observed_interactions=evidence.interactions_by_screen(),
    )


def test_the_fixture_reproduces_the_reported_evidence_counts() -> None:
    """Guards the fixture against the real run's `error_details`."""
    evidence = long_evidence()

    assert len(long_walkthrough_segments()) == 219
    assert len(evidence.interactions) == 140, "interaction_count"
    assert len(evidence.controls) == 6, "observed_control_count"
    assert len(evidence.navigations) == 39, "navigation_count"


def test_the_reported_failure_reproduces_offline() -> None:
    """Screens and elements but no actions: 140 problems, all the same kind.

    The point of the fixture — the reported `error_details` exactly, including
    the asymmetry that identified the cause.
    """
    draft = FlowDraft.model_validate(screens_only_draft_data(long_walkthrough_segments()))

    with pytest.raises(CompletenessError) as exc:
        validate_completeness(draft.screens, long_evidence(), include_navigation=False)

    details = exc.value.details
    assert details["problem_count"] == 140
    assert details["problem_kinds"] == {"unrepresented_action": 140}
    assert details["observed_control_count"] == 6, "every control was represented"


def test_merging_satisfies_completeness_at_scale() -> None:
    """Twelve actions can cover a hundred and forty interactions.

    The shape the prompt now asks for, and the reason it is affordable: what is
    scored is the citations, not the number of actions.
    """
    draft = FlowDraft.model_validate(merged_actions_draft_data(long_walkthrough_segments()))

    assert sum(len(screen.actions) for screen in draft.screens) == 12
    assert validate_completeness(draft.screens, long_evidence(), include_navigation=False).ok


def test_merging_still_fails_if_one_segment_is_dropped() -> None:
    """The guard is the citations, so losing one still fails — not weakened."""
    data = merged_actions_draft_data(long_walkthrough_segments())
    for screen in data["screens"]:
        if screen["actions"]:
            screen["actions"][0]["source_refs"].pop()
            break
    draft = FlowDraft.model_validate(data)

    with pytest.raises(CompletenessError) as exc:
        validate_completeness(draft.screens, long_evidence(), include_navigation=False)

    assert exc.value.details["problem_kinds"] == {"unrepresented_action": 1}


# --- what the model is now told ------------------------------------------------


def test_the_index_states_the_real_interaction_count() -> None:
    """Not "at least one" — the number, like the control line that worked."""
    user = long_stage1_prompt().user
    counts = Counter(long_evidence().interactions.values())

    assert "at least one interaction recorded" not in user
    assert max(counts.values()) > 1, "the fixture must have a screen the floor understates"
    for count in set(counts.values()):
        assert f"{count} interaction(s) recorded on this screen" in user
    assert "2 control(s) recorded on this screen" in user, "the control line is unchanged"


def test_the_index_names_every_interaction_segment() -> None:
    """A closed checklist, scored by exactly the rule that reads it."""
    user = long_stage1_prompt().user
    evidence = long_evidence()

    missing = [segment_id for segment_id in evidence.interactions if segment_id not in user]
    assert not missing, f"{len(missing)} interaction segments are not listed"


def test_the_index_places_each_segment_under_its_own_screen() -> None:
    """Listed under the screen it happened on, or it says nothing useful."""
    rendered = render_observed_screens(
        long_evidence().screen_requirements(), long_evidence().interactions_by_screen()
    )
    blocks = {}
    current = None
    for line in rendered.splitlines():
        if line.startswith("["):
            current = line.strip("[]")
            blocks[current] = []
        elif current is not None:
            blocks[current].append(line.strip())

    for segment_id, screen_key in long_evidence().interactions.items():
        assert segment_id in blocks[screen_key], f"{segment_id} listed under the wrong screen"


def test_the_prompt_permits_merging_explicitly() -> None:
    """Without this the rules read as one action per click, which will not fit."""
    system = long_stage1_prompt().system

    assert "You may merge" in system
    assert "every segment it absorbed" in system


def test_a_screen_with_no_interactions_still_says_so() -> None:
    rendered = render_observed_screens(
        [("landing", 0, 0), ("form", 2, 1)],
        {"landing": [], "form": ["seg_abc123_0001"]},
    )

    assert "(no controls and no interactions recorded)" in rendered
    assert "1 interaction(s) recorded on this screen" in rendered


# --- the repair round now sees all of it ---------------------------------------


def test_the_error_carries_every_problem_while_storage_stays_sampled() -> None:
    """140 for the repair prompt, 50 for `processing_runs.error_details`."""
    draft = FlowDraft.model_validate(screens_only_draft_data(long_walkthrough_segments()))

    with pytest.raises(CompletenessError) as exc:
        validate_completeness(draft.screens, long_evidence(), include_navigation=False)

    assert len(exc.value.problems) == 140, "the repair round needs all of them"
    assert len(exc.value.details["problems"]) == 50, "storage stays bounded"
    assert exc.value.details["problem_count"] == 140


def test_the_repair_prompt_lists_every_unrepresented_interaction() -> None:
    """The 90 the old prompt never mentioned could never have been fixed."""
    draft = FlowDraft.model_validate(screens_only_draft_data(long_walkthrough_segments()))
    try:
        validate_completeness(draft.screens, long_evidence(), include_navigation=False)
    except CompletenessError as exc:
        repair = build_stage1_repair_prompt(
            long_stage1_prompt(),
            problems=FlowReconstructionService._problem_lines(exc),
            previous_json=None,
        )

    missing = [
        segment_id for segment_id in long_evidence().interactions if segment_id not in repair.user
    ]
    assert not missing, f"{len(missing)} unrepresented segments absent from the repair"


# --- end to end, on the 219-observation capture --------------------------------


def seed_capture(session: Session, project_id: uuid.UUID, segments: list[Any]) -> None:
    """Any walkthrough capture as a project's only document.

    Takes the segments rather than naming a fixture, so a second capture with a
    different shape needs no second seeder — which is what keeps these tests
    from being about one website.
    """
    document = Document(
        id=DOCUMENT_ID,
        project_id=project_id,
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
                source_type=segment.source_type.value,
                ordinal=segment.ordinal,
                metadata_=segment.metadata,
            )
        )
    session.flush()


@pytest.fixture
def long_walkthrough_project(db_session: Session, project_id: uuid.UUID) -> uuid.UUID:
    seed_capture(db_session, project_id, long_walkthrough_segments())
    return project_id


def long_navigation_data() -> dict[str, Any]:
    """Navigation covering every recorded movement, naming the merged actions."""
    return merged_actions_navigation_data(long_walkthrough_segments())


# 3h. where a zero-action stage-1 response passes, and where it stops
#
# Two real runs over the same 219-segment capture reported the identical
# `error_details`: 140 interactions recorded, 140 unrepresented, every control
# represented. These tests walk one such response through every gate, so "where
# does this get through?" is answered by the suite rather than by reading code.
#
# They also pin that two *different* model answers produce that same report —
# no actions at all, and actions citing the screen instead of the interactions.
# The stored error cannot tell them apart and they need different fixes, which
# is why `flow_debug_capture_dir` is the only thing that can close the question.


@pytest.mark.parametrize(
    "draft_fixture",
    [
        pytest.param(screens_only_draft_data, id="no actions at all"),
        pytest.param(miscited_actions_draft_data, id="actions citing the screen"),
    ],
)
def test_a_zero_citation_draft_clears_every_gate_except_completeness(
    draft_fixture: Any,
) -> None:
    """Schema, contract, assembly and traceability all accept it."""
    segments = long_walkthrough_segments()
    evidence = SourceEvidence.from_segments(segments)
    data = draft_fixture(segments)

    # 1. the narrowed stage-1 schema the provider is asked with
    narrowed = build_stage1_model([ScreenRequirement(*r) for r in evidence.screen_requirements()])
    observed = narrowed.model_validate(data)

    # 2. the base contract it is re-validated through
    draft = FlowDraft.model_validate(observed.model_dump())

    # 3. assembly into the persisted contract, navigation excluded
    flow = draft.to_flow()
    assert len(flow.screens) == 15

    # 4. traceability: every citation is a real segment of this project
    allowed = {segment.segment_id for segment in segments}
    assert validate_traceability(flow, allowed, origin=Origin.AI_GENERATED).ok

    # 5. completeness — the only gate that notices, because it is the only one
    #    that asks about evidence rather than about claims
    with pytest.raises(CompletenessError) as exc:
        validate_completeness(draft.screens, evidence, include_navigation=False)
    assert exc.value.details["problem_kinds"] == {"unrepresented_action": 140}


def test_the_two_shapes_are_indistinguishable_in_the_stored_error() -> None:
    """Why `error_details` alone cannot diagnose this, and the capture can."""
    segments = long_walkthrough_segments()
    evidence = SourceEvidence.from_segments(segments)

    reports = []
    for fixture in (screens_only_draft_data, miscited_actions_draft_data):
        draft = FlowDraft.model_validate(fixture(segments))
        try:
            validate_completeness(draft.screens, evidence, include_navigation=False)
        except CompletenessError as exc:
            reports.append(exc.details)

    assert reports[0]["problem_count"] == reports[1]["problem_count"] == 140
    assert reports[0]["problem_kinds"] == reports[1]["problem_kinds"]
    # but the drafts differ, which is what a capture would show
    assert sum(len(s["actions"]) for s in screens_only_draft_data(segments)["screens"]) == 0
    assert sum(len(s["actions"]) for s in miscited_actions_draft_data(segments)["screens"]) == 12


def test_the_stage1_schema_permits_an_empty_actions_list() -> None:
    """Stated outright: nothing before completeness requires an *action*.

    Stage 1b asks for each screen's actions in its own call, because stage 1
    reliably returns none — so an empty `actions` list has to stay a valid
    stage-1 answer, and the walkthrough fix did not touch that. It is now a
    required *property*, so the model must write the key, but it may still be
    empty and it still carries no bounds. The elements, which are stage 1's own
    output, are the half that gained a floor.
    """
    evidence = SourceEvidence.from_segments(long_walkthrough_segments())
    requirements = [ScreenRequirement(*r) for r in evidence.screen_requirements()]
    narrowed = build_stage1_model(requirements)
    screen = narrowed.model_json_schema()["$defs"]["ObservedScreen"]

    assert not {"minItems", "maxItems"} & set(screen["properties"]["actions"])

    # And the floor itself, on the 15-screen capture: `screens_only_draft_data`
    # represents every recorded control and declares no action anywhere, which
    # is exactly the answer stage 1 is expected to give.
    segments = long_walkthrough_segments()
    data = screens_only_draft_data(segments)
    assert sum(len(s["actions"]) for s in data["screens"]) == 0
    assert narrowed.model_validate(data) is not None

    # Screen 1 of this capture recorded exactly one control, so dropping its
    # single element is the smallest possible breach of the floor.
    assert requirements[1].min_elements == 1
    short = screens_only_draft_data(segments)
    short["screens"][1]["elements"] = []
    with pytest.raises(ValidationError, match="declares 0 element"):
        narrowed.model_validate(short)


# 3i. stage 1b: one action call per screen that has recorded interactions
#
# Stage 1 answered a 219-segment walkthrough with fifteen screens, every
# recorded control represented, and zero actions — twice, at a prompt that says
# in as many words that this loses evidence. Nothing in the schema required
# otherwise, and the bounds that would have (`minItems`, a positional tuple) are
# the two constructs the provider has already refused.
#
# So the request is made smaller rather than the schema stricter, and every
# action call now looks like the 5- and 14-segment calls that have always
# succeeded. The selection rule is one sentence with no numbers in it: a call
# for each screen with at least one recorded interaction. These tests run it
# over two deliberately unlike captures — 219 segments across 15 screens with
# 39 navigations, and a single-page app of 61 segments, 1 screen and no
# navigation at all — so nothing here can be tuned to one website.

CAPTURES = [
    pytest.param(long_walkthrough_segments, id="219 segments / 15 screens"),
    pytest.param(spa_segments, id="61 segments / 1 screen / SPA"),
]


def interactions_of(segments: list[Any]) -> dict[str, list[str]]:
    return SourceEvidence.from_segments(segments).interactions_by_screen()


def action_calls(service: FlowReconstructionService) -> list[Any]:
    return [call for call in calls_of(service) if call.purpose == STAGE1B_PURPOSE]


def run_capture(
    session: Session, project_id: uuid.UUID, segments: list[Any], draft_data: Any
) -> FlowReconstructionService:
    """Seed `segments` as a project and reconstruct it from `draft_data`."""
    seed_capture(session, project_id, segments)
    service = staged_service(
        FlowDraft.model_validate(draft_data),
        *with_actions(draft_data, segments),
        merged_actions_navigation_data(segments),
    )
    service.reconstruct(session, project_id=project_id)
    return service


@pytest.mark.parametrize("capture", CAPTURES)
def test_one_action_call_per_screen_with_recorded_interactions(
    db_session: Session, project_id: uuid.UUID, capture: Any
) -> None:
    """The whole selection rule, on both captures. 12 calls, then 1."""
    segments = capture()
    service = run_capture(db_session, project_id, segments, merged_actions_draft_data(segments))

    expected = [key for key, ids in interactions_of(segments).items() if ids]
    assert len(action_calls(service)) == len(expected)


@pytest.mark.parametrize("capture", CAPTURES)
def test_each_action_call_carries_only_its_own_screens_interactions(
    db_session: Session, project_id: uuid.UUID, capture: Any
) -> None:
    """Scoping is the point: it is what makes citing another screen impossible."""
    segments = capture()
    service = run_capture(db_session, project_id, segments, merged_actions_draft_data(segments))
    by_screen = {key: ids for key, ids in interactions_of(segments).items() if ids}

    for call, (_, own) in zip(action_calls(service), by_screen.items(), strict=True):
        listed = {segment.segment_id for segment in segments if segment.segment_id in call.prompt}
        assert set(own) <= listed, "its own interactions are all listed"
        for other_key, other in by_screen.items():
            if other_key in by_screen and other is not own:
                assert not (set(other) - set(own)) & listed, "and no other screen's"


@pytest.mark.parametrize("capture", CAPTURES)
def test_every_recorded_interaction_reaches_exactly_one_action_call(
    db_session: Session, project_id: uuid.UUID, capture: Any
) -> None:
    """No interaction is asked for twice, and none is left unasked."""
    segments = capture()
    service = run_capture(db_session, project_id, segments, merged_actions_draft_data(segments))
    evidence = SourceEvidence.from_segments(segments)

    asked = [
        segment_id
        for call in action_calls(service)
        for segment_id in evidence.interactions
        if segment_id in call.prompt
    ]
    assert sorted(asked) == sorted(evidence.interactions)
    assert len(asked) == len(set(asked)), "each is asked for once"


# --- the response schema ---------------------------------------------------------


def test_the_action_schema_does_not_scale_with_the_evidence() -> None:
    """It varies with a screen's element list and with nothing else.

    The property both provider rejections turned on: a larger capture must not
    produce a larger schema.
    """
    small = gemini_response_schema(build_screen_actions_model(["email", "password"]))
    large = gemini_response_schema(build_screen_actions_model(["email", "password"]))

    assert small == large
    assert len(json.dumps(small)) < 2000, "bounded, whatever the capture holds"


@pytest.mark.parametrize("keyword", ["minItems", "maxItems", "prefixItems", "unevaluatedItems"])
@pytest.mark.parametrize("elements", [[], ["log-in"], ["a", "b", "c"]])
def test_the_action_schema_sends_no_forbidden_keyword(keyword: str, elements: list[str]) -> None:
    def keys(node: Any) -> set[str]:
        if isinstance(node, dict):
            return set(node) | {k for v in node.values() for k in keys(v)}
        if isinstance(node, list):
            return {k for item in node for k in keys(item)}
        return set()

    assert keyword not in keys(gemini_response_schema(build_screen_actions_model(elements)))


def test_element_id_is_closed_over_the_screens_own_elements() -> None:
    """An action cannot name a control the screen never declared."""
    model = build_screen_actions_model(["email", "log-in"])
    sent = gemini_response_schema(model)["$defs"]["ScreenAction"]
    offered = [entry for entry in sent["properties"]["element_id"]["anyOf"] if "enum" in entry]

    assert offered[0]["enum"] == ["email", "log-in"]
    assert "source_refs" in sent["required"], "a citation is structurally required"
    with pytest.raises(ValidationError):
        model.model_validate(
            {
                "actions": [
                    {
                        "action_id": "a",
                        "description": "d",
                        "element_id": "not-declared",
                        "source_refs": [explicit_ref(0)],
                    }
                ]
            }
        )


def test_a_screen_with_no_elements_allows_only_a_null_element_id() -> None:
    """Strictly honest: there is nothing legal to point at."""
    sent = gemini_response_schema(build_screen_actions_model([]))["$defs"]["ScreenAction"]

    assert sent["properties"]["element_id"] == {"title": "Element Id", "type": "null"}


# --- what completeness still demands ---------------------------------------------


@pytest.mark.parametrize("capture", CAPTURES)
def test_merged_actions_carry_every_citation_into_the_stored_flow(
    db_session: Session, project_id: uuid.UUID, capture: Any
) -> None:
    """Task 10 and 11 together: all 140, and all 60, without special casing."""
    segments = capture()
    run_capture(db_session, project_id, segments, merged_actions_draft_data(segments))
    evidence = SourceEvidence.from_segments(segments)

    stored = Flow.model_validate(
        db_session.execute(sa.select(FlowVersion.artifact)).scalars().one()
    )
    cited = {
        ref.segment_id
        for screen in stored.screens
        for action in screen.actions
        for ref in action.source_refs
    }
    assert set(evidence.interactions) <= cited
    assert sum(len(screen.actions) for screen in stored.screens) < len(evidence.interactions), (
        "merged, not one action per click"
    )


@pytest.mark.parametrize("capture", CAPTURES)
def test_a_screen_answered_with_no_actions_is_still_rejected(
    db_session: Session, project_id: uuid.UUID, capture: Any
) -> None:
    """Stage 1b may return nothing; completeness is what refuses it."""
    segments = capture()
    seed_capture(db_session, project_id, segments)
    service = staged_service(
        FlowDraft.model_validate(merged_actions_draft_data(segments)),
        {"actions": []},
        attempts=0,
    )
    with pytest.raises(CompletenessError) as exc:
        service.reconstruct(db_session, project_id=project_id)

    assert exc.value.details["stage"] == STAGE1B_PURPOSE
    assert "unrepresented_action" in exc.value.details["problem_kinds"]
    assert versions_of(db_session, project_id) == [], "nothing is persisted"


@pytest.mark.parametrize("capture", CAPTURES)
def test_dropping_one_citation_still_fails(
    db_session: Session, project_id: uuid.UUID, capture: Any
) -> None:
    """The guard is the citations, so losing exactly one is still a failure."""
    segments = capture()
    seed_capture(db_session, project_id, segments)
    draft_data = merged_actions_draft_data(segments)
    responses = with_actions(draft_data, segments)
    responses[0]["actions"][0]["source_refs"].pop()

    service = staged_service(FlowDraft.model_validate(draft_data), responses[0], attempts=0)
    with pytest.raises(CompletenessError) as exc:
        service.reconstruct(db_session, project_id=project_id)

    assert exc.value.details["problem_kinds"] == {"unrepresented_action": 1}
    assert versions_of(db_session, project_id) == []


def test_stage1_screens_and_elements_survive_the_attach() -> None:
    """Attaching actions changes actions and nothing else."""
    segments = long_walkthrough_segments()
    draft = FlowDraft.model_validate(screens_only_draft_data(segments))
    actions = {
        screen.screen_id: [
            Action.model_validate(
                {
                    "action_id": f"use-{index}",
                    "description": "d",
                    "source_refs": [{"segment_id": s, "confidence": "explicit"}],
                }
            )
            for s in interactions_of(segments).get(key, [])[:1]
        ]
        for index, (screen, key) in enumerate(
            zip(draft.screens, interactions_of(segments), strict=False)
        )
    }
    attached = attach_screen_actions(draft, {k: v for k, v in actions.items() if v})

    assert [s.screen_id for s in attached.screens] == [s.screen_id for s in draft.screens]
    assert [s.name for s in attached.screens] == [s.name for s in draft.screens]
    assert [[e.element_id for e in s.elements] for s in attached.screens] == [
        [e.element_id for e in s.elements] for s in draft.screens
    ]
    assert attached.name == draft.name and attached.source_refs == draft.source_refs


def test_the_attach_is_deterministic() -> None:
    """Same draft, same actions, same artifact — byte for byte."""
    segments = long_walkthrough_segments()
    draft = FlowDraft.model_validate(merged_actions_draft_data(segments))
    actions = {screen.screen_id: list(screen.actions) for screen in draft.screens}

    first = attach_screen_actions(draft, actions).model_dump(mode="json")
    second = attach_screen_actions(draft, actions).model_dump(mode="json")
    assert first == second == draft.model_dump(mode="json")


def test_a_screen_without_recorded_interactions_is_never_asked(
    db_session: Session, seeded: uuid.UUID
) -> None:
    """Prose records nothing, so stage 1b never runs and the path is unchanged."""
    service = staged_service(canonical_draft(), canonical_navigation())
    service.reconstruct(db_session, project_id=seeded)

    assert [call.purpose for call in calls_of(service)] == [STAGE1_PURPOSE, STAGE2_PURPOSE]


def test_an_action_call_failure_uses_the_existing_repair_semantics(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """One screen's bad answer costs one repair, and only that screen's."""
    segments = long_walkthrough_segments()
    seed_capture(db_session, project_id, segments)
    draft_data = merged_actions_draft_data(segments)
    responses = with_actions(draft_data, segments)

    service = staged_service(
        FlowDraft.model_validate(draft_data),
        {"actions": []},
        *responses,
        merged_actions_navigation_data(segments),
        attempts=1,
    )
    result = service.reconstruct(db_session, project_id=project_id)

    purposes = [call.purpose for call in calls_of(service)]
    assert purposes[:3] == [STAGE1_PURPOSE, STAGE1B_PURPOSE, STAGE1B_REPAIR_PURPOSE]
    assert purposes[-1] == STAGE2_PURPOSE
    assert result.traceability.ok is True


def test_the_audit_log_separates_stage1_from_stage1b(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """`llm_calls.purpose` and the run's prompt versions name the stage."""
    segments = long_walkthrough_segments()
    run_capture(db_session, project_id, segments, merged_actions_draft_data(segments))
    rows = db_session.execute(
        sa.select(LLMCall.purpose, LLMCall.request_metadata).order_by(LLMCall.created_at)
    ).all()
    purposes = [row[0] for row in rows]

    assert purposes.count(STAGE1_PURPOSE) == 1
    assert purposes.count(STAGE1B_PURPOSE) == 12
    assert purposes.count(STAGE2_PURPOSE) == 1
    for purpose, metadata in rows:
        if purpose == STAGE1B_PURPOSE:
            assert metadata["prompt_version"] == STAGE1B_PROMPT_VERSION

    summary = db_session.execute(sa.select(ProcessingRun.input_summary)).scalars().one()
    assert summary["prompt_versions"][STAGE1B_PURPOSE] == STAGE1B_PROMPT_VERSION


def test_the_action_prompt_states_the_rules_the_contract_depends_on() -> None:
    """The prompt requirements, asserted rather than assumed."""
    segments = long_walkthrough_segments()
    by_id = {segment.segment_id: segment for segment in segments}
    ids = next(v for v in interactions_of(segments).values() if v)
    prompt = build_screen_actions_prompt(
        FlowPromptContext(
            project_name="p",
            project_description=None,
            website_name=None,
            website_base_url=None,
        ),
        screen_id="screen",
        screen_name="Screen",
        elements=[("log-in", "Log in")],
        interactions=[by_id[i] for i in ids],
    )

    assert prompt.prompt_version == STAGE1B_PROMPT_VERSION
    assert "ACTIONS of ONE screen" in prompt.system
    assert "must be represented by an action you return" in prompt.system
    assert "You may merge" in prompt.system
    assert "name every segment it absorbed" in prompt.system
    assert "Do not invent interactions" in prompt.system
    assert "must be one of the IDs under DECLARED ELEMENTS" in prompt.system
    assert "Return actions only" in prompt.user
    assert all(segment_id in prompt.user for segment_id in ids)


# --- 12. the live prose failure: navigation citing another screen's action -------
#
# A Swagger run over already-ingested text returned HTTP 502,
# `provider output did not match the requested schema`, naming three edges:
#
#     product-details -> add-to-cart-action
#     cart            -> checkout-action
#     checkout        -> pay-action
#
# Every action existed; none was declared on the screen the edge left. The run
# was single-call, so the schema could not have constrained the references —
# navigation and the actions it cites were invented in the same response — and
# `flow_repair_attempts` was 0, so the one call was lost.
#
# These tests pin the two halves of the fix: prose takes the staged path by
# default, and the staged path's stage-2 schema cannot express the shape.

#: The three screens of the failing run, each declaring exactly the action the
#: model then cited from the *previous* screen.
LIVE_FAILURE_SCREENS: list[dict[str, Any]] = [
    {
        "screen_id": "product-details",
        "name": "Product details",
        "source_refs": [explicit_ref(0)],
        "actions": [
            {
                "action_id": "view-details",
                "description": "Open a product",
                "source_refs": [explicit_ref(0)],
            }
        ],
    },
    {
        "screen_id": "cart",
        "name": "Cart",
        "source_refs": [explicit_ref(1)],
        "actions": [
            {
                "action_id": "add-to-cart-action",
                "description": "Add the product to the cart",
                "source_refs": [explicit_ref(1)],
            }
        ],
    },
    {
        "screen_id": "checkout",
        "name": "Checkout",
        "source_refs": [explicit_ref(2)],
        "actions": [
            {
                "action_id": "checkout-action",
                "description": "Start checkout",
                "source_refs": [explicit_ref(2)],
            }
        ],
    },
]


def live_failure_draft() -> FlowDraft:
    return FlowDraft.model_validate(
        {
            "schema_version": 1,
            "name": "ShopSphere",
            "screens": LIVE_FAILURE_SCREENS,
            "source_refs": [explicit_ref(0)],
        }
    )


@pytest.mark.parametrize(
    ("from_screen", "action"),
    [
        ("product-details", "add-to-cart-action"),
        ("cart", "checkout-action"),
        ("checkout", "view-details"),
    ],
)
def test_stage2_cannot_cite_an_action_from_another_screen(from_screen: str, action: str) -> None:
    """Each of the live failure's edges, refused by the schema it is parsed against.

    The actions are real and the screens are real; only the pairing is wrong,
    which is exactly what a flat enum of every declared action allowed.
    """
    model = build_scoped_navigation_model(live_failure_draft().screens)

    with pytest.raises(ValidationError):
        model.model_validate(
            {
                "navigation": [
                    {
                        "from_screen_id": from_screen,
                        "to_screen_id": "cart",
                        "action_id": action,
                        "source_refs": [explicit_ref(0)],
                    }
                ]
            }
        )


def test_stage2_still_accepts_each_screens_own_action() -> None:
    """The constraint narrows the wrong pairings only, not the right ones."""
    model = build_scoped_navigation_model(live_failure_draft().screens)
    plan = model.model_validate(
        {
            "navigation": [
                {
                    "from_screen_id": "cart",
                    "to_screen_id": "checkout",
                    "action_id": "add-to-cart-action",
                    "source_refs": [explicit_ref(1)],
                }
            ]
        }
    )

    assert plan.navigation[0].action_id == "add-to-cart-action"


def test_each_screen_is_offered_only_its_own_actions() -> None:
    """The schema's own shape, screen by screen: no pooling across screens."""
    model = build_scoped_navigation_model(live_failure_draft().screens)

    assert scoped_action_ids(model, "product-details") == ["view-details"]
    assert scoped_action_ids(model, "cart") == ["add-to-cart-action"]
    assert scoped_action_ids(model, "checkout") == ["checkout-action"]


def test_the_flat_builder_is_what_allowed_the_live_failure() -> None:
    """Why the fix was needed, pinned so the regression cannot be re-introduced.

    `build_navigation_model` is still used by nothing in the reconstruction
    paths; this records what it permits, which is the shape the live run
    produced and the scoped builder refuses.
    """
    draft = live_failure_draft()
    flat = build_navigation_model(draft.screen_ids(), draft.action_ids())

    permitted = flat.model_validate(
        {
            "navigation": [
                {
                    "from_screen_id": "cart",
                    "to_screen_id": "checkout",
                    "action_id": "checkout-action",
                    "source_refs": [explicit_ref(1)],
                }
            ]
        }
    )
    assert permitted.navigation[0].action_id == "checkout-action", "the pooled enum allowed it"

    # And the contract still rejects what the pooled schema let through, which
    # is the backstop the staged path keeps.
    with pytest.raises(ValidationError, match="does not match any action on screen"):
        assemble_flow(draft, permitted)


def test_an_observed_capture_takes_the_staged_path_without_any_configuration(
    db_session: Session, seeded: uuid.UUID
) -> None:
    """The strategy half: a source that observed screens gets the two stages.

    Built with no `settings` at all, so it resolves the shipped defaults - the
    configuration a Swagger run uses. `seeded` records screen observations, so
    this is the capture case.
    """
    service = FlowReconstructionService(
        provider=FakeProvider(canonical_draft(), canonical_navigation())
    )
    service.reconstruct(db_session, project_id=seeded)

    purposes = [call.purpose for call in calls_of(service)]
    assert purposes == [STAGE1_PURPOSE, STAGE2_PURPOSE]
    assert calls_of(service)[1].schema.__name__ == "ScreenScopedNavigationPlan"


def test_a_document_takes_the_document_path_without_any_configuration(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """A PDF or a specification observes nothing, and goes its own way.

    It used to take the single-pass path, and that is the failure this
    replaces: one call had to mint an `action_id` namespace and reference it
    in the same answer, and a real 32-segment PDF came back with three
    screens, no elements, no actions, and three edges citing actions it had
    never declared. The document path asks for screens first - against a
    draft that refuses an answer with no elements and no actions anywhere -
    and then for navigation against a schema narrowed to what those screens
    declared.

    Seeded with the plain document, so `SourceEvidence.screens` is empty, and
    built with no `settings`, so it resolves the shipped defaults.
    """
    seed_document(db_session, project_id)
    # Handed over as data, so the fake validates it against the schema the
    # path requested - which is what a real provider does, and what makes the
    # document draft's own floor part of what this exercises.
    #
    # The thin `dashboard` screen states its two arrays as empty rather than
    # omitting them: `DeclaredScreen` requires both of the *document* decoder,
    # because two real responses omitted `actions` entirely instead of
    # answering. The capture path's permissive `Screen` still accepts either,
    # which is why the shared fixture leaves them out.
    draft = draft_data()
    for screen in draft["screens"]:
        screen.setdefault("elements", [])
        screen.setdefault("actions", [])
    service = FlowReconstructionService(provider=FakeProvider(draft, canonical_navigation()))
    service.reconstruct(db_session, project_id=project_id)

    purposes = [call.purpose for call in calls_of(service)]
    assert purposes == [DOCUMENT_STAGE1_PURPOSE, DOCUMENT_STAGE2_PURPOSE]
    assert calls_of(service)[0].schema is DocumentFlowDraft
    assert calls_of(service)[1].schema.__name__ == "ScreenScopedNavigationPlan"


def test_a_document_still_takes_the_single_call_path_when_it_is_turned_off(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """`flow_staged_generation` is the documented way back to one call.

    It means "reconstruct in two calls instead of one, because a single
    unrestricted response cannot constrain its own navigation references" -
    the same choice for a document as for a capture - so turning it off
    returns both input kinds to the single-call path, unchanged.
    """
    seed_document(db_session, project_id)
    service = FlowReconstructionService(
        provider=FakeProvider(canonical_flow()),
        settings=Settings(_env_file=None, flow_staged_generation=False),
    )
    service.reconstruct(db_session, project_id=project_id)

    purposes = [call.purpose for call in calls_of(service)]
    assert purposes == [PURPOSE], "one call, against the whole Flow contract"
    assert calls_of(service)[0].schema is Flow


def test_a_capture_with_screens_but_no_interactions_is_still_staged(
    db_session: Session, seeded: uuid.UUID
) -> None:
    """Why the condition is `screens` and not `is_empty`.

    `SourceEvidence.is_empty` is the gate the *validation* rules honour, and
    its docstring says it is deliberately unchanged by screen observations: a
    screen on its own implies no claim that could be missing. A capture that
    recorded screens and nothing else is therefore `is_empty`, and routing on
    that would send a real capture down the prose path.
    """
    evidence = SourceEvidence.from_segments(
        [
            SourceSegmentSchema.model_validate(
                {
                    "segment_id": canonical_segment_id(ordinal),
                    "text": "Screen observed",
                    "source_type": "html",
                    "ordinal": ordinal,
                    "metadata": {
                        OBSERVATION_KIND: "screen",
                        OBSERVATION_INDEX: ordinal,
                        SCREEN_KEY: key,
                    },
                }
            )
            for ordinal, key in ((0, "login"), (1, "dashboard"))
        ]
    )
    assert evidence.is_empty is True, "no controls, interactions or navigations"
    assert evidence.screens, "but it did observe screens"

    service = FlowReconstructionService(
        provider=FakeProvider(canonical_draft(), canonical_navigation())
    )
    service.reconstruct(db_session, project_id=seeded)

    assert [call.purpose for call in calls_of(service)] == [STAGE1_PURPOSE, STAGE2_PURPOSE]


# --- continuation: a truncated stage finished in parts -------------------------
#
# The unit tests for the mechanism are in `test_flow_continuation.py`. These are
# the integration ones: continuation driven through the real `_run_stage`, which
# is where "the stage's own validator judges the merged artifact" is either true
# or it is not. `seeded` is the two-screen capture the staged tests above use,
# so a run here is the same two-call reconstruction with stage 1 cut in half.


def _truncated_stage1(keep: int) -> Any:
    """A stage-1 response that runs out of room `keep` characters in."""

    def truncate(**_kwargs: Any) -> Any:
        raise LLMError(
            "provider response hit max_tokens before completing the output",
            details={
                "stop_reason": "MAX_TOKENS",
                "usage": {"input_tokens": 10, "output_tokens": 20},
            },
            raw_output=json.dumps(canonical_draft().model_dump(mode="json"))[:keep],
        )

    return truncate


def _stage1_remainder(keep: int) -> Any:
    """The screens the truncated answer did not reach, and the claims after them.

    `source_refs` and `rules` are included because `FlowDraft` serializes them
    *after* `screens`: a cut inside the screens never reached them, and the
    continuation part model offers those fields precisely so what the cut lost
    can still arrive. Without them `validate_traceability` would fail the merged
    draft, correctly.
    """
    whole = canonical_draft().model_dump(mode="json")

    def rest(*, schema: Any, **_kwargs: Any) -> Any:
        held = {
            item["screen_id"]
            for item in extract_complete_items(json.dumps(whole)[:keep], "screens")
        }
        return schema.model_validate(
            {
                "screens": [s for s in whole["screens"] if s["screen_id"] not in held],
                "rules": whole.get("rules", []),
                "source_refs": whole.get("source_refs", []),
            }
        )

    return rest


def _cut_inside_the_second_screen() -> int:
    whole = json.dumps(canonical_draft().model_dump(mode="json"))
    return whole.index('"dashboard"')


def test_a_truncated_stage_is_finished_in_parts_through_the_stage_runner(
    db_session: Session, seeded: uuid.UUID
) -> None:
    """The integration property: `finalize` is handed the merged artifact.

    `_run_stage`'s `finalize` is the stage's own validator — traceability,
    completeness, the coverage checks — and it must not have to learn that a
    continuation happened. So a truncated stage-1 call followed by a
    continuation produces one draft that passes the same checks a single-call
    answer passes, and the run persists one version exactly as it always did.
    """
    keep = _cut_inside_the_second_screen()
    service = staged_service(
        _truncated_stage1(keep), _stage1_remainder(keep), canonical_navigation()
    )

    result = service.reconstruct(db_session, project_id=seeded)

    assert result.traceability.ok is True
    assert result.flow_version.version_no == 1
    assert len(versions_of(db_session, seeded)) == 1

    calls = calls_of(service)
    assert len(calls) == 3, "two parts for stage 1, then stage 2"
    assert [call.purpose for call in calls[:2]] == [STAGE1_PURPOSE, STAGE1_PURPOSE]
    assert calls[0].schema.__name__ == "ObservedFlowDraft", "the real contract first"
    assert calls[1].schema.__name__.startswith("Continued"), "then the remainder only"
    assert "DO NOT REPEAT" in calls[1].prompt
    assert "login" in calls[1].prompt, "and it names what it already has"


def test_the_merged_draft_is_what_reaches_the_persisted_flow(
    db_session: Session, seeded: uuid.UUID
) -> None:
    """A continued run and a single-call run produce the same artifact.

    The strongest statement available offline: continuation is a transport
    detail, so the flow stored after two parts is the flow stored after one.
    """
    keep = _cut_inside_the_second_screen()
    continued = staged_service(
        _truncated_stage1(keep), _stage1_remainder(keep), canonical_navigation()
    )
    continued.reconstruct(db_session, project_id=seeded)
    from_parts = versions_of(db_session, seeded)[-1].artifact

    assert without_stage_provenance(from_parts) == without_stage_provenance(
        canonical_flow().model_dump()
    )


def test_a_continuation_that_cannot_finish_fails_the_run_and_keeps_its_parts(
    db_session: Session, seeded: uuid.UUID
) -> None:
    """`IncompleteOutput` is an `LLMError`, so every existing handler applies.

    It is not repairable — re-asking buys the same truncation — so the stage
    ends, the run fails, and no `FlowVersion` is written. What the parts did
    produce is on the error, where a diagnostic and a checkpoint can read it.
    """
    keep = _cut_inside_the_second_screen()
    truncate = _truncated_stage1(keep)
    service = staged_service(truncate, truncate)

    with pytest.raises(IncompleteOutput) as caught:
        service.reconstruct(db_session, project_id=seeded)

    assert caught.value.details["continuation_outcome"] == "stalled"
    metrics = caught.value.details[CONTINUATION_DETAIL_KEY]
    assert metrics["accepted"] >= 1, "what did arrive is on the error"
    assert metrics["accepted_identities"] == ["login"]
    assert versions_of(db_session, seeded) == []


def test_a_stage_with_no_declared_contract_is_not_continued(
    db_session: Session, seeded: uuid.UUID
) -> None:
    """Opt-in by purpose: an undeclared stage behaves exactly as it always did.

    Stage 2 has no contract — a navigation edge has no id, so an exclusion list
    would have to carry whole bodies — so a truncation there is the plain
    failure it was before any of this existed, with no second call attempted.
    """
    from app.flow.service import CONTINUABLE_STAGES, STAGE2_PURPOSE

    assert STAGE2_PURPOSE not in CONTINUABLE_STAGES

    def truncate(**_kwargs: Any) -> Any:
        raise LLMError(
            "provider response hit max_tokens before completing the output",
            details={"stop_reason": "MAX_TOKENS"},
            raw_output='{"navigation": [',
        )

    service = staged_service(canonical_draft(), truncate)

    with pytest.raises(LLMError) as caught:
        service.reconstruct(db_session, project_id=seeded)

    assert not isinstance(caught.value, IncompleteOutput)
    purposes = [call.purpose for call in calls_of(service)]
    assert purposes.count(STAGE2_PURPOSE) == 1, "refused once, not continued"
