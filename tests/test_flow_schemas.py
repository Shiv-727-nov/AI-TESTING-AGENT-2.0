"""M3 envelope schema, fixture and fake-provider tests (step 4).

Pure: no database, no network, no vendor SDK.
"""

import json
import subprocess
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from app.core.errors import LLMError
from app.flow.schemas import (
    ApprovalRecordSummary,
    ApprovalRequest,
    ApprovalResponse,
    ApprovedFlowDetail,
    CreatedBy,
    FlowEditRequest,
    FlowVersionDetail,
    FlowVersionSummary,
    LLMCallSummary,
    ReconstructRequest,
    ReconstructResponse,
    ReviewAction,
    RunStatus,
    SourceRefProblem,
    TokenUsage,
    TraceabilityCoverage,
    TraceabilityReport,
    summarize_flow,
)
from app.flow.traceability import Origin, ProblemKind, check_traceability
from app.llm.base import LLMProvider, LLMUsage
from app.schemas.flow import Flow
from tests.fakes import FakeProvider, RecordedCall
from tests.flow_fixtures import (
    ALLOWED_SEGMENT_IDS,
    CLAIM_COUNT,
    DISTINCT_CITED,
    REF_COUNT,
    approval_payload,
    canonical_flow,
    canonical_flow_data,
    edit_adding_ref,
    edit_adding_unsourced_element,
    edit_adding_unsourced_screen,
    edit_dropping_inherited_ref,
    edit_reducing_inherited_refs,
    edit_removing_a_rule,
    edit_renaming_a_screen,
    edit_request_payload,
    explicit_ref,
    flow_inferred_without_reason,
    flow_malformed_ref,
    flow_missing_refs,
    flow_other_project_ref,
    flow_unknown_ref,
    inferred_ref,
    ingested_segments,
    parent_with_two_refs,
    segment_id,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

NOW = datetime(2026, 9, 20, 12, 0, tzinfo=UTC)


def summary(**overrides: object) -> FlowVersionSummary:
    payload = {
        "id": uuid.uuid4(),
        "version_no": 1,
        "parent_version_id": None,
        "origin": Origin.AI_GENERATED,
        "is_current": True,
        "created_by": "ai:claude-opus-5",
        "created_at": NOW,
        "screen_count": 2,
        "rule_count": 2,
        "cited_segment_count": DISTINCT_CITED,
    }
    return FlowVersionSummary.model_validate(payload | overrides)


def report() -> TraceabilityReport:
    return TraceabilityReport.from_report(check_traceability(canonical_flow(), ALLOWED_SEGMENT_IDS))


# --- ReconstructRequest ----------------------------------------------------------


def test_request_accepts_no_document_ids() -> None:
    request = ReconstructRequest()
    assert request.document_ids is None
    assert request.created_by is None


def test_request_accepts_explicit_document_ids() -> None:
    ids = [uuid.uuid4(), uuid.uuid4()]
    request = ReconstructRequest.model_validate({"document_ids": [str(i) for i in ids]})
    assert request.document_ids == ids


def test_request_accepts_a_created_by_actor() -> None:
    assert ReconstructRequest(created_by="  reviewer@example.com  ").created_by == (
        "reviewer@example.com"
    )


def test_request_rejects_an_empty_document_id_list() -> None:
    """`[]` would silently mean 'no segments', so it is rejected at the edge."""
    with pytest.raises(ValidationError) as exc:
        ReconstructRequest(document_ids=[])
    assert exc.value.errors()[0]["type"] == "too_short"


@pytest.mark.parametrize("created_by", ["", "   ", "x" * 256])
def test_request_rejects_an_unusable_actor(created_by: str) -> None:
    with pytest.raises(ValidationError):
        ReconstructRequest(created_by=created_by)


def test_request_rejects_unknown_keys() -> None:
    with pytest.raises(ValidationError) as exc:
        ReconstructRequest.model_validate({"documentIds": []})
    assert exc.value.errors()[0]["type"] == "extra_forbidden"


def test_created_by_matches_the_column_width() -> None:
    assert ReconstructRequest(created_by="x" * 255).created_by == "x" * 255
    assert CreatedBy is not None


# --- SourceRefProblem -------------------------------------------------------------


@pytest.mark.parametrize(
    "kind",
    [
        "missing_refs",
        "unknown_segment",
        "malformed_segment_id",
        "missing_inference_reason",
        "dropped_refs",
    ],
)
def test_problem_accepts_each_allowed_kind(kind: str) -> None:
    problem = SourceRefProblem(path="screens[0]", kind=kind, detail="something went wrong")
    assert problem.kind == kind


def test_problem_rejects_an_unknown_kind() -> None:
    with pytest.raises(ValidationError):
        SourceRefProblem(path="screens[0]", kind="made_up", detail="nope")


def test_problem_kinds_match_the_validator() -> None:
    assert {member.value for member in ProblemKind} == {
        "missing_refs",
        "unknown_segment",
        "malformed_segment_id",
        "missing_inference_reason",
        # M4: raised by `app.flow.review`, transported by the same contract.
        "dropped_refs",
    }


def test_problem_accepts_a_malformed_segment_id_verbatim() -> None:
    """The reported ID must not be re-validated, or the report cannot describe
    the very thing it exists to report."""
    problem = SourceRefProblem(
        path="screens[0].source_refs[0]",
        kind=ProblemKind.MALFORMED_SEGMENT_ID,
        segment_id="the login section",
        detail="not canonical",
    )
    assert problem.segment_id == "the login section"


def test_problem_round_trips_from_the_validator() -> None:
    traced = check_traceability(flow_missing_refs(), ALLOWED_SEGMENT_IDS)
    problem = SourceRefProblem.from_problem(traced.problems[0])
    assert problem.kind is ProblemKind.MISSING_REFS
    assert problem.path == "screens[0].elements[1]"
    assert problem.segment_id is None


# --- TraceabilityReport -----------------------------------------------------------


def test_report_projects_the_validator_result() -> None:
    projected = report()
    assert projected.ok is True
    assert projected.problems == []
    assert projected.origin is Origin.AI_GENERATED
    assert projected.explicit_count == 9
    assert projected.inferred_count == 2
    assert len(projected.cited_segment_ids) == DISTINCT_CITED


def test_report_serializes_cleanly() -> None:
    payload = json.loads(report().model_dump_json())
    assert payload["ok"] is True
    assert payload["origin"] == "ai_generated"
    assert payload["coverage"]["claim_count"] == CLAIM_COUNT
    assert json.loads(json.dumps(payload)) == payload


def test_report_carries_every_problem() -> None:
    traced = check_traceability(flow_unknown_ref(), ALLOWED_SEGMENT_IDS)
    projected = TraceabilityReport.from_report(traced)
    assert projected.ok is False
    assert [p.kind.value for p in projected.problems] == ["unknown_segment"]
    assert projected.problems[0].segment_id == segment_id(99)


def test_coverage_bounds_are_enforced() -> None:
    with pytest.raises(ValidationError):
        TraceabilityCoverage(
            claim_count=1,
            claims_with_refs=1,
            claim_coverage=1.5,
            allowed_segment_count=1,
            cited_segment_count=1,
            segment_coverage=1.0,
        )


def test_report_round_trips_through_json() -> None:
    projected = report()
    assert TraceabilityReport.model_validate_json(projected.model_dump_json()) == projected


# --- flow versions -----------------------------------------------------------------


def test_summary_serializes_every_version_and_lineage_field() -> None:
    parent = uuid.uuid4()
    payload = json.loads(summary(version_no=2, parent_version_id=parent).model_dump_json())
    assert payload["version_no"] == 2
    assert payload["parent_version_id"] == str(parent)
    assert payload["origin"] == "ai_generated"
    assert payload["is_current"] is True
    assert payload["created_by"] == "ai:claude-opus-5"
    assert set(payload) == {
        "id",
        "version_no",
        "parent_version_id",
        "origin",
        "is_current",
        "created_by",
        "created_at",
        "screen_count",
        "rule_count",
        "cited_segment_count",
    }


def test_first_version_has_no_parent() -> None:
    assert summary().parent_version_id is None


def test_version_numbering_starts_at_one() -> None:
    with pytest.raises(ValidationError):
        summary(version_no=0)


def test_detail_contains_a_validated_flow() -> None:
    detail = FlowVersionDetail(**summary().model_dump(), flow=canonical_flow())
    assert isinstance(detail.flow, Flow)
    assert [s.screen_id for s in detail.flow.screens] == ["login", "dashboard"]
    assert detail.version_no == 1


def test_detail_round_trips_its_artifact() -> None:
    detail = FlowVersionDetail(**summary().model_dump(), flow=canonical_flow())
    restored = FlowVersionDetail.model_validate_json(detail.model_dump_json())
    assert restored.flow == canonical_flow()


def test_summarize_flow_counts_screens_rules_and_citations() -> None:
    counts = summarize_flow(canonical_flow())
    assert counts == {"screen_count": 2, "rule_count": 2, "cited_segment_count": DISTINCT_CITED}


# --- ReconstructResponse ------------------------------------------------------------


def response() -> ReconstructResponse:
    return ReconstructResponse(
        processing_run_id=uuid.uuid4(),
        status=RunStatus.SUCCEEDED,
        flow_version=summary(),
        traceability=report(),
        llm=LLMCallSummary(
            provider="anthropic",
            model="claude-opus-5",
            tokens=TokenUsage.from_usage(LLMUsage(input_tokens=1200, output_tokens=850)),
            latency_ms=3100,
        ),
    )


def test_response_contains_the_expected_nested_structures() -> None:
    payload = json.loads(response().model_dump_json())
    assert payload["status"] == "succeeded"
    assert payload["flow_version"]["version_no"] == 1
    assert payload["traceability"]["ok"] is True
    assert payload["llm"] == {
        "provider": "anthropic",
        "model": "claude-opus-5",
        "tokens": {
            "input_tokens": 1200,
            "output_tokens": 850,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
        },
        "latency_ms": 3100,
    }


def test_token_usage_mirrors_the_llm_usage_contract() -> None:
    usage = LLMUsage(input_tokens=3, output_tokens=4, cache_read_input_tokens=5)
    assert TokenUsage.from_usage(usage).model_dump() == usage.to_dict()


def test_run_status_mirrors_the_orm_enum() -> None:
    from app.models.enums import ProcessingRunStatus

    assert [m.value for m in RunStatus] == [m.value for m in ProcessingRunStatus]


def test_envelopes_are_never_part_of_the_stored_artifact() -> None:
    """`flow_versions.artifact` holds a bare Flow: the envelope keys must be
    rejected by the stored contract."""
    with pytest.raises(ValidationError):
        Flow.model_validate(canonical_flow_data() | {"traceability": {}})


# --- fixtures ------------------------------------------------------------------------


def test_canonical_fixture_validates_through_the_flow_schema() -> None:
    flow = canonical_flow()
    assert isinstance(flow, Flow)
    assert flow.referenced_segment_ids() == set(ALLOWED_SEGMENT_IDS)


def test_canonical_fixture_passes_traceability() -> None:
    result = check_traceability(canonical_flow(), ALLOWED_SEGMENT_IDS)
    assert result.ok is True
    assert result.coverage.claim_count == CLAIM_COUNT
    assert result.explicit_count + result.inferred_count == REF_COUNT


def test_existing_flow_validation_is_unchanged() -> None:
    """The stored contract still enforces its own cross-references."""
    from tests.factories import replaced

    with pytest.raises(ValidationError, match="does not match any screen_id"):
        Flow.model_validate(replaced(canonical_flow_data(), "entry_screen_id", value="nope"))


@pytest.mark.parametrize(
    ("builder", "expected"),
    [
        (flow_missing_refs, "missing_refs"),
        (flow_unknown_ref, "unknown_segment"),
        (flow_other_project_ref, "unknown_segment"),
        (flow_malformed_ref, "malformed_segment_id"),
        (flow_inferred_without_reason, "missing_inference_reason"),
    ],
)
def test_broken_fixtures_produce_their_problem(builder: object, expected: str) -> None:
    result = check_traceability(builder(), ALLOWED_SEGMENT_IDS)  # type: ignore[operator]
    assert [p.kind.value for p in result.problems] == [expected]


def test_ref_helpers_build_canonical_ids() -> None:
    assert explicit_ref(0) == {"segment_id": "seg_7f3a91_0000", "confidence": "explicit"}
    assert inferred_ref(3, None) == {"segment_id": "seg_7f3a91_0003", "confidence": "inferred"}
    assert inferred_ref(3)["inference_reason"]


def test_ingested_segments_match_the_allowed_ids() -> None:
    segments = ingested_segments()
    assert {s.segment_id for s in segments} == set(ALLOWED_SEGMENT_IDS)
    assert [s.ordinal for s in segments] == list(range(8))
    assert segments[3].page == 4
    assert segments[5].start_time == 20.0
    assert segments[5].metadata["speaker"] == "Bob"


def test_fixtures_are_deterministic() -> None:
    assert canonical_flow_data() == canonical_flow_data()
    assert ingested_segments() == ingested_segments()


# --- FakeProvider ---------------------------------------------------------------------


class Answer(BaseModel):
    value: str


def test_fake_satisfies_the_llm_provider_protocol() -> None:
    assert isinstance(FakeProvider(), LLMProvider)


def test_fake_returns_a_scripted_model() -> None:
    flow = canonical_flow()
    result = FakeProvider(flow).generate_structured(
        schema=Flow, prompt="p", purpose="flow_reconstruction"
    )
    assert result.parsed is flow
    assert (result.provider, result.model) == ("fake", "fake-model-1")
    assert result.usage.input_tokens == 1200
    assert result.latency_ms == 42


def test_fake_validates_a_scripted_dict_against_the_schema() -> None:
    result = FakeProvider(canonical_flow_data()).generate_structured(schema=Flow, prompt="p")
    assert isinstance(result.parsed, Flow)
    assert result.parsed == canonical_flow()


def test_fake_raises_llm_error_for_unvalidatable_output() -> None:
    """Mirrors a real provider: schema failure surfaces as LLMError."""
    with pytest.raises(LLMError, match="did not validate"):
        FakeProvider({"not": "a flow"}).generate_structured(schema=Flow, prompt="p")


def test_fake_raises_a_scripted_llm_error() -> None:
    with pytest.raises(LLMError, match="boom"):
        FakeProvider(LLMError("boom")).generate_structured(schema=Answer, prompt="p")


def test_failing_helper_raises_on_every_call() -> None:
    provider = FakeProvider.failing()
    for _ in range(3):
        with pytest.raises(LLMError):
            provider.generate_structured(schema=Answer, prompt="p")
    assert provider.call_count == 3


def test_fake_records_calls_deterministically() -> None:
    provider = FakeProvider.always(Answer(value="ok"))
    provider.generate_structured(
        schema=Answer,
        prompt="first",
        system="sys",
        model="m1",
        max_output_tokens=10,
        purpose="flow_reconstruction",
    )
    provider.generate_structured(schema=Answer, prompt="second", purpose="repair")

    assert provider.call_count == 2
    assert provider.prompts == ["first", "second"]
    assert provider.purposes == ["flow_reconstruction", "repair"]
    assert [c.index for c in provider.calls] == [0, 1]

    first = provider.calls[0]
    assert isinstance(first, RecordedCall)
    assert (first.schema, first.system, first.model, first.max_output_tokens) == (
        Answer,
        "sys",
        "m1",
        10,
    )
    assert provider.last_call.prompt == "second"


def test_fake_scripts_a_repair_round() -> None:
    """First call returns an unsourced flow, second a clean one."""
    provider = FakeProvider(flow_missing_refs(), canonical_flow())

    first = provider.generate_structured(schema=Flow, prompt="initial")
    second = provider.generate_structured(schema=Flow, prompt="repair")

    assert check_traceability(first.parsed, ALLOWED_SEGMENT_IDS).ok is False
    assert check_traceability(second.parsed, ALLOWED_SEGMENT_IDS).ok is True
    assert provider.call_count == 2


def test_fake_fails_loudly_on_an_unscripted_call() -> None:
    provider = FakeProvider(Answer(value="only one"))
    provider.generate_structured(schema=Answer, prompt="p")
    with pytest.raises(AssertionError, match="only 1 response"):
        provider.generate_structured(schema=Answer, prompt="p")


def test_fake_can_answer_from_a_callable() -> None:
    provider = FakeProvider(lambda *, schema, prompt, purpose: {"value": prompt.upper()})
    assert provider.generate_structured(schema=Answer, prompt="hi").parsed.value == "HI"


def test_fake_model_and_provider_name_are_overridable() -> None:
    provider = FakeProvider.always(Answer(value="x"), name="stub", model="stub-1")
    result = provider.generate_structured(schema=Answer, prompt="p")
    assert (provider.name, result.provider, result.model) == ("stub", "stub", "stub-1")


def test_fake_last_call_requires_a_call() -> None:
    with pytest.raises(AssertionError, match="never called"):
        _ = FakeProvider().last_call


def test_fake_rejects_unknown_keyword_arguments() -> None:
    with pytest.raises(TypeError, match="unexpected keyword"):
        FakeProvider(Answer(value="x"), temperature=0.0)


# --- layering ---------------------------------------------------------------------------


@pytest.mark.parametrize("module", ["app.flow.schemas", "tests.fakes", "tests.flow_fixtures"])
def test_pure_modules_import_no_database_or_vendor_sdk(module: str) -> None:
    code = (
        f"import sys; import {module}; "
        "print(sorted({m.split('.')[0] for m in sys.modules} & "
        "{'sqlalchemy', 'anthropic', 'fastapi', 'psycopg', 'alembic', 'starlette'}))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


# --- M4 review envelopes (step 1) --------------------------------------------------


def test_edit_request_requires_the_base_version() -> None:
    """Optimistic concurrency: an edit must say what it was based on."""
    with pytest.raises(ValidationError) as exc:
        FlowEditRequest.model_validate({"flow": canonical_flow_data()})
    assert ("base_version_no",) in [tuple(e["loc"]) for e in exc.value.errors()]


def test_edit_request_carries_a_validated_flow() -> None:
    request = FlowEditRequest.model_validate(
        {"flow": canonical_flow_data(), "base_version_no": 2, "created_by": "  reviewer  "}
    )
    assert isinstance(request.flow, Flow)
    assert request.base_version_no == 2
    assert request.created_by == "reviewer"


def test_edit_request_rejects_an_invalid_flow() -> None:
    """The envelope validates the artifact, so a broken edit never reaches the service."""
    from tests.factories import replaced

    with pytest.raises(ValidationError, match="does not match any screen_id"):
        FlowEditRequest.model_validate(
            {
                "flow": replaced(canonical_flow_data(), "entry_screen_id", value="nope"),
                "base_version_no": 1,
            }
        )


@pytest.mark.parametrize("base_version_no", [0, -1])
def test_edit_request_rejects_a_non_positive_base_version(base_version_no: int) -> None:
    with pytest.raises(ValidationError):
        FlowEditRequest.model_validate(
            {"flow": canonical_flow_data(), "base_version_no": base_version_no}
        )


def test_edit_request_rejects_unknown_keys() -> None:
    with pytest.raises(ValidationError) as exc:
        FlowEditRequest.model_validate(
            {"flow": canonical_flow_data(), "base_version_no": 1, "patch": []}
        )
    assert exc.value.errors()[0]["type"] == "extra_forbidden"


# --- approval ------------------------------------------------------------------------


@pytest.mark.parametrize("action", ["approved", "rejected", "changes_requested"])
def test_approval_request_accepts_each_action(action: str) -> None:
    request = ApprovalRequest.model_validate(approval_payload(action=action))
    assert request.action == action


def test_approval_request_rejects_an_unknown_action() -> None:
    with pytest.raises(ValidationError):
        ApprovalRequest.model_validate(approval_payload(action="merged"))


def test_review_action_mirrors_the_orm_enum() -> None:
    from app.models.enums import ApprovalAction

    assert [m.value for m in ReviewAction] == [m.value for m in ApprovalAction]


@pytest.mark.parametrize("actor", ["", "   ", "x" * 256])
def test_approval_request_rejects_an_unusable_actor(actor: str) -> None:
    """`approval_records.actor` is NOT NULL VARCHAR(255)."""
    with pytest.raises(ValidationError):
        ApprovalRequest.model_validate(approval_payload(actor=actor))


def test_approval_request_actor_is_stripped() -> None:
    request = ApprovalRequest.model_validate(approval_payload(actor="  reviewer  "))
    assert request.actor == "reviewer"


def test_approval_request_comment_is_optional() -> None:
    assert ApprovalRequest.model_validate(approval_payload()).comment is None


def test_approval_response_serializes_cleanly() -> None:
    record = ApprovalRecordSummary(
        id=uuid.uuid4(),
        artifact_version_id=uuid.uuid4(),
        action=ReviewAction.APPROVED,
        actor="reviewer@example.com",
        comment="looks right",
        created_at=NOW,
        version_no=2,
    )
    response = ApprovalResponse(approval=record, flow_version=summary(version_no=2))
    payload = json.loads(response.model_dump_json())

    assert payload["approval"]["action"] == "approved"
    assert payload["approval"]["version_no"] == 2
    assert payload["flow_version"]["version_no"] == 2
    assert json.loads(json.dumps(payload)) == payload


def test_approval_summary_version_no_is_optional() -> None:
    """`approval_records` stores only the version UUID; version_no is joined in."""
    record = ApprovalRecordSummary(
        id=uuid.uuid4(),
        artifact_version_id=uuid.uuid4(),
        action=ReviewAction.REJECTED,
        actor="reviewer",
        created_at=NOW,
    )
    assert record.version_no is None


def test_approved_flow_detail_carries_flow_and_approval() -> None:
    record = ApprovalRecordSummary(
        id=uuid.uuid4(),
        artifact_version_id=uuid.uuid4(),
        action=ReviewAction.APPROVED,
        actor="reviewer",
        created_at=NOW,
        version_no=1,
    )
    detail = ApprovedFlowDetail(**summary().model_dump(), flow=canonical_flow(), approval=record)
    assert isinstance(detail.flow, Flow)
    assert detail.approval.action is ReviewAction.APPROVED
    assert detail.version_no == 1


def test_review_envelopes_are_never_stored_in_the_artifact() -> None:
    """Same rule as the M3 envelopes: `Flow` forbids extra keys."""
    with pytest.raises(ValidationError):
        Flow.model_validate(canonical_flow_data() | {"approval": {}})


# --- edit fixtures ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "builder",
    [
        edit_dropping_inherited_ref,
        edit_reducing_inherited_refs,
        edit_adding_ref,
        edit_adding_unsourced_screen,
        edit_adding_unsourced_element,
        edit_removing_a_rule,
        edit_renaming_a_screen,
    ],
)
def test_every_edit_fixture_is_schema_valid(builder: object) -> None:
    """Step 2 must test non-regression, not Flow's own cross-reference rules."""
    flow = builder()  # type: ignore[operator]
    assert isinstance(flow, Flow)
    assert Flow.model_validate(flow.model_dump(mode="json")) == flow


def test_dropping_fixture_actually_drops_a_surviving_items_refs() -> None:
    parent = canonical_flow()
    edited = edit_dropping_inherited_ref()
    assert parent.screens[0].elements[0].source_refs != []
    assert edited.screens[0].elements[0].source_refs == []
    assert edited.screens[0].elements[0].element_id == "email", "the item must survive"


def test_reducing_fixture_pairs_with_its_own_parent() -> None:
    """The reduction is only meaningful against `parent_with_two_refs()`."""
    parent = parent_with_two_refs()
    edited = edit_reducing_inherited_refs()

    assert len(parent.screens[0].elements[0].source_refs) == 2
    assert len(edited.screens[0].elements[0].source_refs) == 1
    assert edited.screens[0].elements[0].element_id == "email", "the item must survive"
    assert len(canonical_flow().screens[0].elements[0].source_refs) == 1, (
        "canonical_flow() cannot be the parent for a reduction fixture"
    )


def test_adding_fixture_only_adds() -> None:
    parent = canonical_flow()
    edited = edit_adding_ref()
    assert len(edited.screens[0].elements[0].source_refs) > len(
        parent.screens[0].elements[0].source_refs
    )


def test_new_item_fixtures_are_unsourced() -> None:
    screen = edit_adding_unsourced_screen().screens[-1]
    assert screen.screen_id == "settings" and screen.source_refs == []

    element = edit_adding_unsourced_element().screens[0].elements[-1]
    assert element.element_id == "remember-me" and element.source_refs == []


def test_removal_fixture_deletes_an_unreferenced_rule() -> None:
    assert canonical_flow().rules != []
    assert edit_removing_a_rule().rules == []


def test_edit_fixtures_are_deterministic() -> None:
    assert edit_adding_ref() == edit_adding_ref()
    assert edit_request_payload(canonical_flow()) == edit_request_payload(canonical_flow())


def test_payload_builders_shape_the_request_bodies() -> None:
    edit = edit_request_payload(canonical_flow(), base_version_no=3, created_by="reviewer")
    assert FlowEditRequest.model_validate(edit).base_version_no == 3

    approval = approval_payload(version_no=2, action="changes_requested", comment="fix login")
    parsed = ApprovalRequest.model_validate(approval)
    assert parsed.action is ReviewAction.CHANGES_REQUESTED
    assert parsed.comment == "fix login"
