"""A capture whose *answer* is too large for one call, not its question (F3).

The reported failure. A 108-segment walkthrough of a content-dense application
— a quarter of `flow_max_segments`, so nothing about its size looked unusual —
recorded 384 controls across 16 screens. `app.flow.completeness` requires an
element for every recorded control, so one stage-1 call was asked for 384
fully-cited elements. It answered with 46: complete (`stop_reason: STOP`,
14,761 of 32,000 output tokens), well-formed JSON, accepted by the provider's
own schema, and refused by the per-screen element floor in
`app.flow.staged.build_stage1_model`. At `FLOW_REPAIR_ATTEMPTS=0` that first
answer was the only answer, and the run ended as a 502 reading "provider output
did not match the requested schema".

Nothing in the pipeline could see the demand. Batching existed and would have
divided the capture into answerable units, but it was reached only above
`flow_max_segments` — a *catalogue* bound. Segment count measures the question;
what stage 1 must write is set by the screens' control inventory, and a dense
application records hundreds of controls in a handful of observations.

So the demand is now a planning dimension of its own, and these tests pin both
halves of that: a dense capture is divided and reconstructs, and a capture that
is merely long is still sent whole, exactly as it is today.

**The contract is not relaxed anywhere.** Every element floor, every
traceability rule and every completeness check still runs, on the same
artifacts, and a short answer is still refused — these tests assert that too.

Generic throughout: screens are `/d0`, controls are `b0`, and nothing keys on a
website, a URL shape or a workflow. No provider, no browser, no network.
"""

import json
import uuid
from typing import Any

import pytest
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.config import Settings
from app.core.errors import LLMError
from app.flow.batching import plan_screen_batches
from app.flow.completeness import SourceEvidence, primary_host_of
from app.flow.service import (
    STAGE1_PURPOSE,
    FlowReconstructionService,
)
from app.flow.staged import (
    ScreenRequirement,
    WalkthroughFlowDraft,
    build_stage1_model,
)
from app.llm.base import REPAIRABLE_OUTPUT
from app.llm.gemini import gemini_response_schema
from app.models.artifact import FlowVersion
from tests.completeness_fixtures import (
    merged_actions_draft_data,
    merged_actions_navigation_data,
    screen_action_responses,
)
from tests.fakes import FakeProvider
from tests.test_flow_evidence_aggregation import Walk
from tests.test_flow_long_walkthrough import scripted, settings_for
from tests.test_flow_staged import calls_of, seed_capture

SETTINGS = Settings(_env_file=None)


# --- captures ------------------------------------------------------------------


def dense_walk(screens: int = 4, controls: int = 25, repeats: int = 1) -> Walk:
    """Few observations, many controls: the shape that failed.

    `screens * controls` elements are demanded by a catalogue of roughly
    `screens * (1 + repeats)` segments, so every bound but the element one is
    left untouched.
    """
    walk = Walk()
    for index in range(screens):
        path = f"/d{index}"
        walk.screen(path, [("button", f"b{j}") for j in range(controls)])
        for _ in range(repeats):
            walk.act(path, "click", "button", "b0")
        if index:
            walk.nav(f"/d{index - 1}", path, None)
    return walk


def sparse_walk(screens: int = 4, controls: int = 2, repeats: int = 2) -> Walk:
    """The same pipeline, the same segment count, an ordinary control count."""
    return dense_walk(screens=screens, controls=controls, repeats=repeats)


def evidence_of(segments: list[Any]) -> SourceEvidence:
    return SourceEvidence.from_segments(segments, primary_host=primary_host_of(segments))


def demand_of(segments: list[Any]) -> int:
    return sum(count for _, count, _ in evidence_of(segments).screen_requirements())


def service_for(segments: list[Any], **overrides: Any) -> FlowReconstructionService:
    return FlowReconstructionService(
        provider=FakeProvider(*scripted(segments)), settings=settings_for(**overrides)
    )


def stage1_calls(service: FlowReconstructionService) -> list[Any]:
    return [c for c in calls_of(service) if getattr(c, "purpose", "") == STAGE1_PURPOSE]


# --- 1. the failure, reproduced on the contract that refused it ----------------


def test_one_call_cannot_satisfy_a_dense_captures_element_floor() -> None:
    """The exact rejection, offline: a plausible answer against the real schema.

    Not a re-enactment of one site's numbers — the capture is generic and the
    answer is the natural one a model gives when asked for far more elements
    than it can write: a few per screen. The floor refuses it, which is right,
    and that is precisely why the request must not be made in the first place.
    """
    walk = dense_walk()
    segments = walk.segments()
    evidence = evidence_of(segments)
    requirements = [ScreenRequirement(*entry) for entry in evidence.screen_requirements()]
    schema = build_stage1_model(requirements, base=WalkthroughFlowDraft)

    answer = merged_actions_draft_data(segments)
    for screen in answer["screens"]:
        screen["elements"] = screen["elements"][:2]

    with pytest.raises(ValidationError) as exc:
        schema.model_validate(answer)

    assert demand_of(segments) > SETTINGS.flow_batch_max_elements
    types = {error["type"] for error in exc.value.errors()}
    assert types == {"elements_below_recorded_controls"}


def test_the_whole_answer_is_what_no_single_call_was_sized_for() -> None:
    """The demand is a property of the capture, not of how long it is."""
    dense = dense_walk().segments()
    sparse = sparse_walk().segments()

    assert len(dense) < SETTINGS.flow_max_segments, "nothing about its size looked large"
    assert len(dense) <= len(sparse) + 4, "the two catalogues are comparable"
    assert demand_of(dense) > SETTINGS.flow_batch_max_elements
    assert demand_of(sparse) <= SETTINGS.flow_batch_max_elements


# --- 2. the fix: the work is divided, and only when it needs to be -------------


def test_a_dense_capture_is_divided_into_units_that_can_be_answered() -> None:
    segments = dense_walk().segments()
    batches = plan_screen_batches(
        evidence_of(segments),
        segments,
        max_segments=SETTINGS.flow_batch_max_segments,
        max_chars=SETTINGS.flow_batch_max_chars,
        max_elements=SETTINGS.flow_batch_max_elements,
    )

    assert len(batches) > 1
    for batch in batches:
        assert batch.element_demand <= SETTINGS.flow_batch_max_elements or batch.oversized
    assert sum(b.element_demand for b in batches) == demand_of(segments), "nothing dropped"


def test_a_dense_capture_reconstructs_end_to_end(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """The headline: what returned 502 now persists a flow.

    `FakeProvider` raises on an unscripted call, so the call sequence is
    enforced rather than assumed — the run makes exactly the calls the plan
    says it will.
    """
    walk = dense_walk()
    segments = walk.segments()
    seed_capture(db_session, project_id, segments)
    service = service_for(segments)

    response = service.reconstruct(db_session, project_id=project_id)

    assert response.flow_version is not None
    assert len(stage1_calls(service)) > 1, "divided into units"
    stored = db_session.query(FlowVersion).filter_by(project_id=project_id).all()
    assert len(stored) == 1, "one immutable version, actually persisted"


def test_every_recorded_control_is_represented_in_the_stored_flow(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Divided, not relaxed: the whole demand is still met, with citations."""
    walk = dense_walk()
    segments = walk.segments()
    seed_capture(db_session, project_id, segments)
    service = service_for(segments)

    response = service.reconstruct(db_session, project_id=project_id)
    flow = db_session.query(FlowVersion).filter_by(project_id=project_id).one().artifact

    elements = [e for screen in flow["screens"] for e in screen["elements"]]
    assert len(elements) == demand_of(segments)
    assert all(element["source_refs"] for element in elements), "every element cites"
    assert response.traceability is not None


def test_a_sparse_capture_of_the_same_size_still_takes_one_call(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Behaviour preservation, asserted by call count rather than by reading."""
    walk = sparse_walk()
    segments = walk.segments()
    seed_capture(db_session, project_id, segments)

    draft = merged_actions_draft_data(segments)
    service = FlowReconstructionService(
        provider=FakeProvider(
            draft,
            *screen_action_responses(draft, segments),
            merged_actions_navigation_data(segments),
        ),
        settings=settings_for(),
    )
    service.reconstruct(db_session, project_id=project_id)

    assert len(stage1_calls(service)) == 1


def test_a_long_but_shallow_capture_is_not_divided_by_the_new_dimension(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """A capture that is merely long keeps the single call it has today.

    The planner would divide it — its segment bound is an order of magnitude
    below the cap — and that is deliberately not the trigger: these captures
    reconstruct correctly in one call, so dividing them would buy nothing and
    cost three more calls a run.
    """
    walk = dense_walk(screens=12, controls=2, repeats=6)
    segments = walk.segments()
    assert len(segments) > SETTINGS.flow_batch_max_segments, "the planner would split it"
    assert demand_of(segments) <= SETTINGS.flow_batch_max_elements

    seed_capture(db_session, project_id, segments)
    draft = merged_actions_draft_data(segments)
    service = FlowReconstructionService(
        provider=FakeProvider(
            draft,
            *screen_action_responses(draft, segments),
            merged_actions_navigation_data(segments),
        ),
        settings=settings_for(),
    )
    service.reconstruct(db_session, project_id=project_id)

    assert len(stage1_calls(service)) == 1


def test_one_dense_screen_is_not_wrapped_in_batching_that_cannot_divide_it(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """A screen is never split, so a single dense screen is still one call."""
    walk = Walk()
    walk.screen("/only", [("button", f"b{j}") for j in range(80)])
    walk.act("/only", "click", "button", "b0")
    segments = walk.segments()
    assert demand_of(segments) > SETTINGS.flow_batch_max_elements

    seed_capture(db_session, project_id, segments)
    draft = merged_actions_draft_data(segments)
    service = FlowReconstructionService(
        provider=FakeProvider(
            draft,
            *screen_action_responses(draft, segments),
            merged_actions_navigation_data(segments),
        ),
        settings=settings_for(),
    )
    service.reconstruct(db_session, project_id=project_id)

    assert len(stage1_calls(service)) == 1, "one unit, so no batching machinery"


# --- 3. a short answer is still refused, per unit ------------------------------


def test_a_batch_that_under_declares_fails_the_run_and_stores_nothing(
    db_session: Session, project_id: uuid.UUID
) -> None:
    walk = dense_walk()
    segments = walk.segments()
    seed_capture(db_session, project_id, segments)

    responses = list(scripted(segments))
    first = json.loads(json.dumps(responses[0]))
    first["screens"][0]["elements"] = first["screens"][0]["elements"][:1]
    responses[0] = first

    service = FlowReconstructionService(provider=FakeProvider(*responses), settings=settings_for())
    with pytest.raises(LLMError):
        service.reconstruct(db_session, project_id=project_id)

    db_session.rollback()
    assert db_session.query(FlowVersion).filter_by(project_id=project_id).count() == 0


def test_repeated_failures_do_not_loop(db_session: Session, project_id: uuid.UUID) -> None:
    """One repair means exactly two calls for the stage, never an open loop."""
    walk = dense_walk()
    segments = walk.segments()
    seed_capture(db_session, project_id, segments)

    short = json.loads(json.dumps(scripted(segments)[0]))
    for screen in short["screens"]:
        screen["elements"] = screen["elements"][:1]

    service = FlowReconstructionService(
        provider=FakeProvider.always(short),
        settings=settings_for(flow_repair_attempts=1),
    )
    with pytest.raises(LLMError):
        service.reconstruct(db_session, project_id=project_id)

    assert len(calls_of(service)) == 2, "the first attempt and one repair, then stop"


def test_the_capture_repair_count_defaults_to_the_global_one() -> None:
    """Adding the lever must not move anything that was not asked to move."""
    from app.flow.service import STAGE1_PURPOSE as STAGE1
    from app.flow.service import _capture_call_limits

    assert SETTINGS.flow_capture_repair_attempts is None
    assert _capture_call_limits(SETTINGS)[STAGE1].repair_attempts is None


def test_the_capture_repair_count_overrides_the_global_when_set(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """One bounded repair for this stage alone, with the global still at zero."""
    walk = dense_walk()
    segments = walk.segments()
    seed_capture(db_session, project_id, segments)

    responses = list(scripted(segments))
    short = json.loads(json.dumps(responses[0]))
    short["screens"][0]["elements"] = short["screens"][0]["elements"][:1]

    service = FlowReconstructionService(
        provider=FakeProvider(short, *responses),
        settings=settings_for(flow_repair_attempts=0, flow_capture_repair_attempts=1),
    )
    response = service.reconstruct(db_session, project_id=project_id)

    assert response.flow_version is not None
    purposes = [getattr(c, "purpose", "") for c in calls_of(service)]
    assert purposes.count(f"{STAGE1_PURPOSE}_repair") == 1, "exactly one re-ask"


def test_a_short_batch_is_corrected_by_one_bounded_repair(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """The recoverable case: the rejection names what is missing, so a re-ask fixes it."""
    walk = dense_walk()
    segments = walk.segments()
    seed_capture(db_session, project_id, segments)

    responses = list(scripted(segments))
    short = json.loads(json.dumps(responses[0]))
    short["screens"][0]["elements"] = short["screens"][0]["elements"][:1]

    service = FlowReconstructionService(
        provider=FakeProvider(short, *responses),
        settings=settings_for(flow_repair_attempts=1),
    )
    response = service.reconstruct(db_session, project_id=project_id)

    assert response.flow_version is not None
    purposes = [getattr(c, "purpose", "") for c in calls_of(service)]
    assert purposes.count(STAGE1_PURPOSE) == len(stage1_calls(service))
    assert any(p.endswith("_repair") for p in purposes), "one repair round, and it worked"


# --- 4. what a failure says ----------------------------------------------------


def test_the_element_floor_reports_one_structured_shortfall_per_screen() -> None:
    """The diagnosis is data, not a sentence that has to be read by eye."""
    walk = dense_walk(screens=3, controls=25)
    segments = walk.segments()
    requirements = [
        ScreenRequirement(*entry) for entry in evidence_of(segments).screen_requirements()
    ]
    answer = merged_actions_draft_data(segments)
    for screen in answer["screens"]:
        screen["elements"] = screen["elements"][:4]

    with pytest.raises(ValidationError) as exc:
        build_stage1_model(requirements, base=WalkthroughFlowDraft).model_validate(answer)

    error = exc.value.errors()[0]
    assert error["type"] == "elements_below_recorded_controls"
    shortfalls = error["ctx"]["shortfalls"]
    assert len(shortfalls) == 3
    assert [item["path"] for item in shortfalls] == [
        "screens.0.elements",
        "screens.1.elements",
        "screens.2.elements",
    ]
    assert all(item["declared"] == 4 and item["required"] == 25 for item in shortfalls)
    assert error["ctx"]["elements_required"] == 75
    assert {item["screen_key"] for item in shortfalls} == {"d0", "d1", "d2"}


def test_the_shortfall_carries_no_page_text_or_label() -> None:
    """Counts, ids and keys only — a diagnostic is not a copy of the source."""
    walk = Walk()
    walk.screen("/secret", [("button", f"Confidential action {j}") for j in range(9)])
    walk.act("/secret", "click", "button", "Confidential action 0")
    segments = walk.segments()
    requirements = [
        ScreenRequirement(*entry) for entry in evidence_of(segments).screen_requirements()
    ]
    answer = merged_actions_draft_data(segments)
    answer["screens"][0]["elements"] = []

    with pytest.raises(ValidationError) as exc:
        build_stage1_model(requirements, base=WalkthroughFlowDraft).model_validate(answer)

    context = json.dumps(exc.value.errors()[0]["ctx"])
    assert "Confidential" not in context
    assert "secret" in context, "the screen key is named, which is how it is actionable"


def test_the_provider_carries_the_shortfall_into_its_output_problems() -> None:
    """End of the wire: what the service stores and a repair prompt reads.

    Driven through the real `GeminiProvider` against a fake SDK client, so the
    path from a validator's context to `details["output_problems"]` is the one
    production uses.
    """
    from tests.test_llm_gemini import FakeResponse, provider_for

    walk = dense_walk(screens=2, controls=25)
    segments = walk.segments()
    requirements = [
        ScreenRequirement(*entry) for entry in evidence_of(segments).screen_requirements()
    ]
    schema = build_stage1_model(requirements, base=WalkthroughFlowDraft)
    answer = merged_actions_draft_data(segments)
    for screen in answer["screens"]:
        screen["elements"] = screen["elements"][:3]

    provider = provider_for(FakeResponse(json.dumps(answer)))
    with pytest.raises(LLMError) as exc:
        provider.generate_structured(schema=schema, prompt="p", purpose=STAGE1_PURPOSE)

    details = exc.value.details
    assert details[REPAIRABLE_OUTPUT] is True
    problem = details["output_problems"][0]
    assert problem["type"] == "elements_below_recorded_controls"
    assert len(problem["ctx"]["shortfalls"]) == 2
    assert details["response_schema"] == schema.__name__
    assert len(details["response_schema_fingerprint"]) == 12


def test_a_stage_one_failure_never_carries_the_rejected_output_into_details() -> None:
    """The structured diagnosis grew; what may be stored did not."""
    from tests.test_llm_gemini import FakeResponse, provider_for

    walk = dense_walk(screens=2, controls=25)
    segments = walk.segments()
    requirements = [
        ScreenRequirement(*entry) for entry in evidence_of(segments).screen_requirements()
    ]
    answer = merged_actions_draft_data(segments)
    answer["name"] = "marker-4b19ac"
    for screen in answer["screens"]:
        screen["elements"] = []

    provider = provider_for(FakeResponse(json.dumps(answer)))
    with pytest.raises(LLMError) as exc:
        provider.generate_structured(
            schema=build_stage1_model(requirements, base=WalkthroughFlowDraft),
            prompt="p",
            purpose=STAGE1_PURPOSE,
        )

    assert "marker-4b19ac" in str(exc.value.raw_output), "the repair path can see it"
    assert "marker-4b19ac" not in json.dumps(exc.value.details), "storage cannot"


# --- 5. the sent schema does not grow with the capture -------------------------


def test_the_sent_stage_one_schema_is_the_same_whatever_the_density() -> None:
    """Dividing the work must not make the request itself scale.

    Two provider rejections on record turned on a schema that grew with the
    evidence (`minItems`, `prefixItems`). The element bound is enforced locally
    by Pydantic, exactly as the segment floor is, so the posted schema of a
    dense capture is byte-identical to a sparse one's.
    """
    sparse = [
        ScreenRequirement(*entry)
        for entry in evidence_of(sparse_walk().segments()).screen_requirements()
    ]
    dense = [
        ScreenRequirement(*entry)
        for entry in evidence_of(dense_walk().segments()).screen_requirements()
    ]
    assert len(sparse) == len(dense), "same screens, different density"

    first = gemini_response_schema(build_stage1_model(sparse, base=WalkthroughFlowDraft))
    second = gemini_response_schema(build_stage1_model(dense, base=WalkthroughFlowDraft))

    assert first == second
    assert "minItems" not in json.dumps(first)
    assert "prefixItems" not in json.dumps(first)


# --- 6. the neighbouring ways a stage-1 response can be unusable ---------------
#
# The reported failure was one of a family: an answer that reaches the parser
# and is refused. These run the *real* narrowed stage-1 schema over each
# neighbouring shape, so a change to the contract that quietly stopped refusing
# one of them fails here. The provider is the real `GeminiProvider` over a fake
# SDK client; nothing is mocked between the response text and the verdict.


def dense_schema(segments: list[Any]) -> Any:
    requirements = [
        ScreenRequirement(*entry) for entry in evidence_of(segments).screen_requirements()
    ]
    return build_stage1_model(requirements, base=WalkthroughFlowDraft)


def faithful_answer(segments: list[Any]) -> dict[str, Any]:
    """An answer that meets the whole contract, as a batch-sized ask would."""
    return json.loads(json.dumps(merged_actions_draft_data(segments)))


def ask(segments: list[Any], text: str) -> LLMError:
    """Push `text` through the provider against this capture's stage-1 schema."""
    from tests.test_llm_gemini import FakeResponse, provider_for

    provider = provider_for(FakeResponse(text))
    with pytest.raises(LLMError) as exc:
        provider.generate_structured(
            schema=dense_schema(segments), prompt="p", purpose=STAGE1_PURPOSE
        )
    return exc.value


def small_capture() -> list[Any]:
    """Inside the element bound, so only the mutation under test can fail it."""
    return dense_walk(screens=2, controls=3).segments()


def test_a_faithful_answer_to_a_bounded_unit_validates() -> None:
    """The control case: without it, every refusal below proves nothing."""
    from tests.test_llm_gemini import FakeResponse, provider_for

    segments = small_capture()
    provider = provider_for(FakeResponse(json.dumps(faithful_answer(segments))))

    result = provider.generate_structured(
        schema=dense_schema(segments), prompt="p", purpose=STAGE1_PURPOSE
    )

    assert len(result.parsed.screens) == 2
    assert all(screen.elements for screen in result.parsed.screens)


@pytest.mark.parametrize(
    ("label", "mutate", "expected"),
    [
        pytest.param(
            "wrong type",
            lambda a: a["screens"][0].__setitem__("elements", "three buttons"),
            "list_type",
            id="valid JSON, wrong field type",
        ),
        pytest.param(
            "missing property",
            lambda a: a["screens"][0].pop("elements"),
            "missing",
            id="a required property is absent",
        ),
        pytest.param(
            "bad enum",
            lambda a: a["screens"][0]["elements"][0]["source_refs"][0].__setitem__(
                "confidence", "probably"
            ),
            "enum",
            id="an unexpected enum value",
        ),
        pytest.param(
            "bad identifier",
            lambda a: a["screens"][0]["elements"][0].__setitem__("element_id", "not an id!"),
            "string_pattern_mismatch",
            id="an identifier the contract forbids",
        ),
        pytest.param(
            "empty label",
            lambda a: a["screens"][0]["elements"][0].__setitem__("label", ""),
            "string_too_short",
            id="an empty required string",
        ),
        pytest.param(
            "unknown key",
            lambda a: a["screens"][0].__setitem__("colour", "blue"),
            "extra_forbidden",
            id="a key the contract does not define",
        ),
    ],
)
def test_a_neighbouring_response_defect_is_refused_and_named(
    label: str, mutate: Any, expected: str
) -> None:
    segments = small_capture()
    answer = faithful_answer(segments)
    mutate(answer)

    error = ask(segments, json.dumps(answer))

    assert error.details[REPAIRABLE_OUTPUT] is True, f"{label} is worth re-asking"
    types = {problem["type"] for problem in error.details["output_problems"]}
    assert expected in types
    assert all(problem["path"] for problem in error.details["output_problems"])


def test_malformed_json_is_refused_as_a_syntax_problem() -> None:
    segments = small_capture()
    error = ask(segments, json.dumps(faithful_answer(segments))[:-40])

    assert error.details["output_problems"][0]["type"] == "json_invalid"
    assert error.details[REPAIRABLE_OUTPUT] is True
    assert error.raw_output, "the malformed text is what a repair has to correct"


def test_a_response_with_no_parts_at_all_is_refused_before_parsing() -> None:
    """An empty or part-less candidate: not a schema problem, and named as one."""
    from tests.test_llm_gemini import FakeResponse, provider_for

    segments = small_capture()
    provider = provider_for(FakeResponse(None))
    with pytest.raises(LLMError, match="no structured output") as exc:
        provider.generate_structured(
            schema=dense_schema(segments), prompt="p", purpose=STAGE1_PURPOSE
        )

    assert "output_problems" not in exc.value.details, "nothing was parsed to report on"
    assert exc.value.details["stop_reason"] == "STOP"


def test_a_truncated_response_is_not_offered_as_repairable() -> None:
    """Re-asking at the same ceiling truncates again; the diagnostic says so."""
    from app.diagnostics import FailureKind, diagnose
    from tests.test_llm_gemini import FakeResponse, provider_for

    segments = small_capture()
    provider = provider_for(
        FakeResponse(json.dumps(faithful_answer(segments))[:120], finish_reason="MAX_TOKENS")
    )
    with pytest.raises(LLMError) as exc:
        provider.generate_structured(
            schema=dense_schema(segments), prompt="p", purpose=STAGE1_PURPOSE
        )

    assert REPAIRABLE_OUTPUT not in exc.value.details
    diagnostic = diagnose(exc.value)
    assert diagnostic.kind is FailureKind.TRUNCATED_OUTPUT
    assert diagnostic.repairable is False and diagnostic.retryable is False


def test_a_response_that_parses_can_still_fail_traceability(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Schema-valid and semantically wrong: a citation to a segment not in scope."""
    walk = dense_walk()
    segments = walk.segments()
    seed_capture(db_session, project_id, segments)

    responses = list(scripted(segments))
    first = json.loads(json.dumps(responses[0]))
    first["screens"][0]["elements"][0]["source_refs"] = [
        {"segment_id": "seg-not-in-this-project", "confidence": "explicit"}
    ]
    responses[0] = first

    service = FlowReconstructionService(provider=FakeProvider(*responses), settings=settings_for())
    with pytest.raises(Exception) as exc:
        service.reconstruct(db_session, project_id=project_id)

    error = exc.value
    assert type(error).__name__ == "TraceabilityError"
    cited = json.dumps(error.details)
    assert "seg-not-in-this-project" in cited, "the diagnosis names the bad citation"
    db_session.rollback()
    assert db_session.query(FlowVersion).filter_by(project_id=project_id).count() == 0


def test_the_original_failure_survives_an_unsuccessful_repair(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """A repair that does not fix it must not replace the diagnosis with its own."""
    walk = dense_walk()
    segments = walk.segments()
    seed_capture(db_session, project_id, segments)

    short = json.loads(json.dumps(scripted(segments)[0]))
    for screen in short["screens"]:
        screen["elements"] = screen["elements"][:1]

    service = FlowReconstructionService(
        provider=FakeProvider.always(short),
        settings=settings_for(flow_repair_attempts=1),
    )
    with pytest.raises(LLMError) as exc:
        service.reconstruct(db_session, project_id=project_id)

    details = exc.value.details
    assert details["repair_attempted"] is True
    assert details["attempts_used"] == 2
    assert details["repair_attempts_allowed"] == 1
    assert details["failure_reason"] in ("validation_failed", "retries_exhausted")
    problem = details["output_problems"][0]
    assert problem["type"] == "elements_below_recorded_controls", "still the real cause"


# --- 7. the other two pipelines are not touched --------------------------------
#
# The element bound is a property of *observed screens*, which only a capture
# has. These assert that by construction rather than by inspection: a document
# and a transcript record no screens, so the projection the bound reads is
# empty and the trigger cannot fire for them.


def test_a_document_records_no_screens_so_the_demand_is_always_zero() -> None:
    from tests.test_flow_document_path import pdf_segments

    segments = pdf_segments()
    evidence = evidence_of(segments)

    assert evidence.screens == {}, "a document says nothing about screens"
    assert evidence.screen_requirements() == []
    assert demand_of(segments) == 0, "so no element bound can ever divide it"


def test_the_document_planner_has_no_element_dimension() -> None:
    """The two paths plan with different units, and that stays true."""
    import inspect

    from app.flow.document import plan_document_batches

    parameters = inspect.signature(plan_document_batches).parameters
    assert "max_elements" not in parameters
    assert {"max_segments", "max_chars"} <= set(parameters)


def test_the_document_navigation_schema_is_unchanged_by_any_of_this() -> None:
    """The PDF navigation optimisation is a different builder, left alone."""
    import inspect

    from app.flow.navigation_schema import run_with_schema_fallback

    source = inspect.getsource(run_with_schema_fallback)
    assert "element" not in source.lower() or "max_elements" not in source


def test_a_transcript_is_routed_before_the_capture_path_is_reached() -> None:
    """Routing is by recorded input kind, and the element bound is below it."""
    import inspect

    from app.flow.service import FlowReconstructionService as Service

    source = inspect.getsource(Service._generate_for)
    transcript = source.index("scope.is_transcript")
    staged = source.index("_uses_staged_generation")
    assert transcript < staged, "a conversation never reaches the capture branch"
    assert "flow_batch_max_elements" not in source
