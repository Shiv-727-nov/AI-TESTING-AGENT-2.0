"""The test-generation service (M5, step 5).

    approved FlowVersion + SourceSegments
      -> prompt -> LLM -> TestSuite
      -> traceability -> screen references -> suite shape
      -> TestCaseVersion -> ProcessingRun.test_case_version_id

**No network and no key.** Every test injects `tests.fakes.FakeProvider`, whose
responses are scripted in order, which is what makes the single repair round
observable: script the first call to return a suite a validator rejects and the
second to return a clean one, then assert the provider was called twice and the
purposes were `test_generation` then `test_generation_repair`.

The gate is exercised against a real `approval_records` row written by the real
`FlowApprovalService` (see `tests.testgen_fixtures`), never a hand-made one.

Needs PostgreSQL; skips without it.
"""

import json
import uuid
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.config import Settings
from app.core.errors import (
    AppError,
    BudgetExceededError,
    LLMError,
    NotFoundError,
    TestSuiteValidationError,
    TraceabilityError,
)
from app.flow.continuation import IncompleteOutput
from app.llm.base import REPAIRABLE_OUTPUT
from app.llm.truncation import extract_complete_items
from app.models import LLMCall, ProcessingRun
from app.models.artifact import TestCaseVersion as SuiteVersionRow
from app.models.enums import ArtifactOrigin, LLMCallStatus, ProcessingRunStatus
from app.schemas.flow import Flow
from app.schemas.testing import TestSuite
from app.testgen.prompt import PROMPT_VERSION
from app.testgen.schemas import GeneratedTestSuite
from app.testgen.service import (
    MAX_REPAIR_ATTEMPTS,
    PURPOSE,
    REPAIR_PURPOSE,
    TestGenerationService,
)
from tests.fakes import FakeProvider
from tests.testgen_fixtures import (
    FIXTURE_SCREEN_IDS,
    FOREIGN_SEGMENT_ID,
    QA_CASES_PER_SCREEN,
    Seeded,
    approve_flow,
    developer_only_suite,
    qa_only_suite,
    seed_approved,
    seed_unapproved,
    suite_citing_a_foreign_segment,
    suite_citing_a_malformed_segment,
    suite_referencing_an_absent_screen,
    suite_with_an_inferred_ref_missing_its_reason,
    suite_with_an_unsourced_case,
    superseding_flow_data,
    valid_suite_payload,
)

#: What `valid_suite_payload` produces, derived rather than restated: QA
#: coverage is per screen, so the happy-path suite's size follows the
#: fixture flow's screen count instead of being a number to re-edit here.
EXPECTED_QA_COUNT = len(FIXTURE_SCREEN_IDS) * QA_CASES_PER_SCREEN
EXPECTED_DEVELOPER_COUNT = 2
#: One traceable claim per case: `app.testgen.traceability` counts cases,
#: not citations.
EXPECTED_CLAIM_COUNT = EXPECTED_QA_COUNT + EXPECTED_DEVELOPER_COUNT

PROJECT_ROOT = Path(__file__).resolve().parent.parent

pytestmark = pytest.mark.usefixtures("db_session")


def settings(**overrides: object) -> Settings:
    """Code defaults, not the developer's `.env`, plus explicit overrides."""
    # The provider is a `FakeProvider`; the settings say so, so no real
    # provider's model name is requested of it.
    overrides.setdefault("llm_provider", "offline-fake")
    return Settings(_env_file=None, testgen_max_gap_fill_passes=0, **overrides)


def service(provider: FakeProvider, **overrides: object) -> TestGenerationService:
    return TestGenerationService(provider=provider, settings=settings(**overrides))


#: The configuration that **enables the repair round**. The live default is one
#: provider call (`testgen_max_provider_calls_per_run=1`), so a test that wants
#: to observe a repair has to say so — which is the point: it makes every
#: second-call test state the cost it is opting into.
REPAIR_ENABLED = {
    "testgen_max_provider_calls_per_run": 2,
    "testgen_max_output_tokens_per_run": 24_000,
}


def repairing_service(provider: FakeProvider, **overrides: object) -> TestGenerationService:
    """A service configured to afford one repair call."""
    return service(provider, **{**REPAIR_ENABLED, **overrides})


@pytest.fixture
def seeded(db_session: Session) -> Seeded:
    return seed_approved(db_session)


def runs_for(db_session: Session, project_id: uuid.UUID) -> list[ProcessingRun]:
    return list(
        db_session.execute(
            sa.select(ProcessingRun)
            .where(ProcessingRun.project_id == project_id)
            .order_by(ProcessingRun.started_at)
        ).scalars()
    )


def versions_for(db_session: Session, project_id: uuid.UUID) -> list[SuiteVersionRow]:
    return list(
        db_session.execute(
            sa.select(SuiteVersionRow)
            .where(SuiteVersionRow.project_id == project_id)
            .order_by(SuiteVersionRow.version_no)
        ).scalars()
    )


def calls_for(db_session: Session, project_id: uuid.UUID) -> list[LLMCall]:
    return list(
        db_session.execute(
            sa.select(LLMCall)
            .where(LLMCall.project_id == project_id)
            .order_by(LLMCall.created_at, LLMCall.purpose)
        ).scalars()
    )


# --- 1. happy path -----------------------------------------------------------------


def test_an_approved_flow_and_segments_produce_version_one(
    db_session: Session, seeded: Seeded
) -> None:
    provider = FakeProvider(valid_suite_payload(seeded))
    response = service(provider).generate(db_session, project_id=seeded.project_id)

    assert response.test_suite_version.version_no == 1
    assert response.status.value == "succeeded"
    assert provider.call_count == 1

    stored = versions_for(db_session, seeded.project_id)
    assert len(stored) == 1
    assert (
        TestSuite.model_validate(stored[0].artifact).qa[0].test_id
        == valid_suite_payload(seeded)["qa"][0]["test_id"]
    )


def test_the_generated_suite_holds_both_kinds_of_case(db_session: Session, seeded: Seeded) -> None:
    provider = FakeProvider(valid_suite_payload(seeded))
    response = service(provider).generate(db_session, project_id=seeded.project_id)

    assert response.test_suite_version.qa_count == EXPECTED_QA_COUNT
    assert response.test_suite_version.developer_count == EXPECTED_DEVELOPER_COUNT


def test_the_response_reports_the_traceability_that_admitted_the_suite(
    db_session: Session, seeded: Seeded
) -> None:
    provider = FakeProvider(valid_suite_payload(seeded))
    response = service(provider).generate(db_session, project_id=seeded.project_id)

    assert response.traceability.ok
    assert response.traceability.problems == []
    assert response.traceability.coverage.claim_count == EXPECTED_CLAIM_COUNT
    assert response.traceability.coverage.claim_coverage == 1.0
    assert response.traceability.origin.value == "ai_generated"


def test_the_response_names_the_approved_flow_it_generated_against(
    db_session: Session, seeded: Seeded
) -> None:
    provider = FakeProvider(valid_suite_payload(seeded))
    response = service(provider).generate(db_session, project_id=seeded.project_id)

    assert response.flow_version_id == seeded.approved_version_id
    assert response.flow_version_no == seeded.approved_version_no


def test_the_response_reports_the_provider_and_its_cost(
    db_session: Session, seeded: Seeded
) -> None:
    provider = FakeProvider(valid_suite_payload(seeded))
    response = service(provider).generate(db_session, project_id=seeded.project_id)

    assert response.llm.provider == "fake"
    assert response.llm.model == "fake-model-1"
    assert response.llm.tokens.input_tokens == 1200
    assert response.llm.tokens.output_tokens == 850


def test_the_suite_schema_is_what_the_provider_was_asked_for(
    db_session: Session, seeded: Seeded
) -> None:
    provider = FakeProvider(valid_suite_payload(seeded))
    service(provider).generate(db_session, project_id=seeded.project_id)

    # The strict generation contract, which subclasses the stored one.
    # The per-run contract built by `app.testgen.references`: still the strict
    # generation schema - both case lists required and non-empty - and
    # additionally bound to this request's source catalogue, so a citation
    # outside it cannot be emitted. A live run spent both of its calls emitting
    # the literal string "segment_id" through the unbound contract.
    assert issubclass(provider.last_call.schema, GeneratedTestSuite)
    assert issubclass(provider.last_call.schema, TestSuite)
    assert provider.last_call.schema.__name__ == "CitedTestSuite"


def test_the_prompt_carries_the_approved_flow_and_the_catalogue(
    db_session: Session, seeded: Seeded
) -> None:
    """Requirement 6: generation goes through `app.testgen.prompt`."""
    provider = FakeProvider(valid_suite_payload(seeded))
    service(provider).generate(db_session, project_id=seeded.project_id)

    prompt = provider.last_call.prompt
    assert "APPROVED FLOW" in prompt
    assert "[login] Login" in prompt
    assert f"[{seeded.seg(1)}]" in prompt
    assert "Testing scope: Authentication Screens" in prompt
    assert "Application: ShopSphere" in prompt
    # And the system prompt is the test-generation one, not the flow's.
    assert "TEST RULES" in (provider.last_call.system or "")


def test_the_per_purpose_budget_controls_are_passed_to_the_provider(
    db_session: Session, seeded: Seeded
) -> None:
    provider = FakeProvider(valid_suite_payload(seeded))
    service(provider).generate(db_session, project_id=seeded.project_id)

    assert provider.last_call.max_output_tokens == 16_000
    assert provider.last_call.thinking_level == "low"


def test_generation_runs_on_the_configured_tests_model(db_session: Session, seeded: Seeded) -> None:
    """GEMINI_MODEL_TESTS is honoured, not silently replaced by the flow model."""
    provider = FakeProvider(valid_suite_payload(seeded))
    service(
        provider,
        llm_provider="gemini",
        gemini_model_flow="gemini-3.8-flash",
        gemini_model_tests="gemini-3.6-flash",
    ).generate(db_session, project_id=seeded.project_id)

    assert provider.last_call.model == "gemini-3.6-flash"


# --- 2. the gate: no approved flow -------------------------------------------------


def test_generation_is_refused_when_no_flow_has_been_approved(db_session: Session) -> None:
    unapproved = seed_unapproved(db_session)
    provider = FakeProvider(valid_suite_payload(unapproved))

    with pytest.raises(NotFoundError) as exc:
        service(provider).generate(db_session, project_id=unapproved.project_id)

    assert "no approved flow" in exc.value.message
    assert provider.call_count == 0, "the provider must never be reached"
    assert versions_for(db_session, unapproved.project_id) == []


def test_a_refused_generation_opens_no_processing_run(db_session: Session) -> None:
    """There is nothing to record a run about: the work never started."""
    unapproved = seed_unapproved(db_session)
    with pytest.raises(NotFoundError):
        service(FakeProvider()).generate(db_session, project_id=unapproved.project_id)

    assert runs_for(db_session, unapproved.project_id) == []


def test_an_unknown_project_is_not_found(db_session: Session) -> None:
    provider = FakeProvider()
    with pytest.raises(NotFoundError):
        service(provider).generate(db_session, project_id=uuid.uuid4())
    assert provider.call_count == 0


def test_a_rejection_is_not_an_approval(db_session: Session, seeded: Seeded) -> None:
    """`approval_records` is append-only, so this is about reading it correctly."""
    from app.flow.approval_service import FlowApprovalService
    from app.flow.schemas import ApprovalRequest, ReviewAction

    # A project whose only verdict is a rejection must not be generable.
    rejected = seed_unapproved(db_session)
    FlowApprovalService().submit_approval(
        db_session,
        project_id=rejected.project_id,
        request=ApprovalRequest(version_no=1, action=ReviewAction.REJECTED, actor="human:reviewer"),
    )

    with pytest.raises(NotFoundError):
        service(FakeProvider()).generate(db_session, project_id=rejected.project_id)


def test_project_status_is_not_the_gate_and_is_never_written(
    db_session: Session, seeded: Seeded
) -> None:
    """Requirement: the gate is the approval record; status handling is untouched."""
    from app.models import Project

    project = db_session.get(Project, seeded.project_id)
    assert project is not None
    before = project.status

    provider = FakeProvider(valid_suite_payload(seeded))
    service(provider).generate(db_session, project_id=seeded.project_id)

    db_session.refresh(project)
    assert project.status is before


# --- 3. approved, not current ------------------------------------------------------


def test_generation_uses_the_approved_flow_not_the_current_one(
    db_session: Session, seeded: Seeded
) -> None:
    """A later, unapproved version must not be what tests are written against.

    The superseding flow renames `login` to `signin`. The scripted suite cites
    `login`, so if the service had read the *current* flow the screen-reference
    gate would reject it.
    """
    from app.flow.versioning import append_version as append_flow_version

    newer = Flow.model_validate(superseding_flow_data(seeded.seg))
    current = append_flow_version(
        db_session,
        project_id=seeded.project_id,
        flow=newer,
        origin=ArtifactOrigin.HUMAN_EDITED,
        created_by="human:reviewer",
    )
    assert current.version_no == 2 and current.is_current

    provider = FakeProvider(valid_suite_payload(seeded))
    response = service(provider).generate(db_session, project_id=seeded.project_id)

    assert response.flow_version_no == 1, "the approved version, not the current one"
    assert response.flow_version_id == seeded.approved_version_id
    assert "[login] Login" in provider.last_call.prompt
    assert "[signin]" not in provider.last_call.prompt


def test_the_newest_approval_wins_when_a_second_version_is_approved(
    db_session: Session, seeded: Seeded
) -> None:
    newer = Flow.model_validate(superseding_flow_data(seeded.seg))
    approve_flow(db_session, seeded.project_id, newer)

    # The superseding flow renames `login` to `signin`, so its screen set is
    # ("signin", "dashboard") — and every one of its screens still owes QA
    # cases, so the suite is built for that set rather than relabelled onto
    # one screen.
    payload = valid_suite_payload(seeded, screens=("signin", "dashboard"))
    payload["developer"][0]["screen_id"] = "signin"

    provider = FakeProvider(payload)
    response = service(provider).generate(db_session, project_id=seeded.project_id)

    assert response.flow_version_no == 2
    assert "[signin] Sign in" in provider.last_call.prompt


# --- 4. traceability failure -------------------------------------------------------


def test_an_unsourced_case_is_rejected_and_writes_no_version(
    db_session: Session, seeded: Seeded
) -> None:
    provider = FakeProvider.always(suite_with_an_unsourced_case(seeded))

    with pytest.raises(TraceabilityError):
        service(provider).generate(db_session, project_id=seeded.project_id)

    assert versions_for(db_session, seeded.project_id) == []


def test_a_failed_run_records_the_diagnosis(db_session: Session, seeded: Seeded) -> None:
    provider = FakeProvider.always(suite_with_an_unsourced_case(seeded))
    with pytest.raises(TraceabilityError):
        service(provider).generate(db_session, project_id=seeded.project_id)

    run = runs_for(db_session, seeded.project_id)[-1]
    assert run.status is ProcessingRunStatus.FAILED
    assert run.completed_at is not None
    assert run.test_case_version_id is None
    assert run.error_message is not None
    assert run.error_details is not None
    assert run.error_details["code"] == "traceability_error"
    assert run.error_details["details"]["problem_kinds"] == {"missing_refs": 1}
    assert run.error_details["details"]["problems"][0]["path"] == "qa[0]"


def test_the_stored_diagnosis_is_json_and_carries_no_source_text(
    db_session: Session, seeded: Seeded
) -> None:
    provider = FakeProvider.always(suite_with_an_unsourced_case(seeded))
    with pytest.raises(TraceabilityError):
        service(provider).generate(db_session, project_id=seeded.project_id)

    run = runs_for(db_session, seeded.project_id)[-1]
    blob = json.dumps(run.error_details)
    assert json.loads(blob) == run.error_details
    for secret in ("CorrectHorse1", "The dashboard is displayed", "Enter a valid email"):
        assert secret not in blob


def test_an_inferred_reference_without_a_reason_is_rejected(
    db_session: Session, seeded: Seeded
) -> None:
    provider = FakeProvider.always(suite_with_an_inferred_ref_missing_its_reason(seeded))

    with pytest.raises(TraceabilityError) as exc:
        service(provider).generate(db_session, project_id=seeded.project_id)

    kinds = exc.value.details["problem_kinds"]
    assert "missing_inference_reason" in kinds
    assert versions_for(db_session, seeded.project_id) == []


# --- 5. unknown screen reference ---------------------------------------------------


def test_a_case_citing_an_absent_screen_is_rejected(db_session: Session, seeded: Seeded) -> None:
    provider = FakeProvider.always(suite_referencing_an_absent_screen(seeded))

    with pytest.raises(TestSuiteValidationError) as exc:
        service(provider).generate(db_session, project_id=seeded.project_id)

    assert exc.value.details["unknown_screen_ids"] == ["checkout"]
    assert exc.value.details["declared_screen_ids"] == ["dashboard", "login"]
    assert versions_for(db_session, seeded.project_id) == []


def test_the_screen_problem_names_the_case_that_caused_it(
    db_session: Session, seeded: Seeded
) -> None:
    provider = FakeProvider.always(suite_referencing_an_absent_screen(seeded))
    with pytest.raises(TestSuiteValidationError) as exc:
        service(provider).generate(db_session, project_id=seeded.project_id)

    assert any("qa[1]" in line for line in exc.value.problems)


def test_a_developer_case_citing_an_absent_screen_is_rejected(
    db_session: Session, seeded: Seeded
) -> None:
    payload = valid_suite_payload(seeded)
    payload["developer"][0]["screen_id"] = "nowhere"
    provider = FakeProvider.always(payload)

    with pytest.raises(TestSuiteValidationError) as exc:
        service(provider).generate(db_session, project_id=seeded.project_id)

    assert exc.value.details["unknown_screen_ids"] == ["nowhere"]
    assert any("developer[0]" in line for line in exc.value.problems)


def test_a_suite_missing_developer_cases_is_refused_by_the_schema(
    db_session: Session, seeded: Seeded
) -> None:
    """The first line of defence, added after a live run omitted `developer`.

    `GeneratedTestSuite` marks both lists required and non-empty, so a QA-only
    response never parses — the provider rejects it as a schema violation
    rather than the service accepting a suite it then has to argue with. The
    stored contract stays permissive, which is why the payload below is still a
    valid `TestSuite`.
    """
    payload = qa_only_suite(seeded)
    assert TestSuite.model_validate(payload), "still valid as a stored artifact"
    with pytest.raises(ValidationError):
        GeneratedTestSuite.model_validate(payload)

    provider = FakeProvider.always(payload)
    with pytest.raises(LLMError) as exc:
        service(provider).generate(db_session, project_id=seeded.project_id)

    assert exc.value.details["schema"] == "CitedTestSuite", (
        "the strict generation contract, narrowed to this request's catalogue"
    )
    assert versions_for(db_session, seeded.project_id) == []


def test_a_suite_missing_qa_cases_is_refused_by_the_schema(
    db_session: Session, seeded: Seeded
) -> None:
    provider = FakeProvider.always(developer_only_suite(seeded))
    with pytest.raises(LLMError):
        service(provider).generate(db_session, project_id=seeded.project_id)

    assert versions_for(db_session, seeded.project_id) == []


def test_the_service_gate_still_rejects_a_one_sided_suite(
    db_session: Session, seeded: Seeded
) -> None:
    """The deterministic check is kept, and is still the authority.

    It is now a second line of defence rather than the first — nothing a
    provider returns can reach it, because the schema refuses a one-sided suite
    earlier. Exercised directly so it cannot rot: the service, not the vendor's
    schema compliance, decides what is acceptable.
    """
    from app.testgen.service import TestGenerationService

    gate = TestGenerationService(provider=FakeProvider(), settings=settings())
    one_sided = TestSuite.model_validate(qa_only_suite(seeded))

    with pytest.raises(TestSuiteValidationError) as exc:
        gate._check_against_flow(one_sided, flow=seeded.flow)

    assert exc.value.details["missing_case_kinds"] == ["developer"]


def test_the_failed_run_records_a_screen_reference_failure(
    db_session: Session, seeded: Seeded
) -> None:
    provider = FakeProvider.always(suite_referencing_an_absent_screen(seeded))
    with pytest.raises(TestSuiteValidationError):
        service(provider).generate(db_session, project_id=seeded.project_id)

    run = runs_for(db_session, seeded.project_id)[-1]
    assert run.status is ProcessingRunStatus.FAILED
    assert run.error_details["code"] == "test_suite_validation_error"
    assert run.error_details["details"]["unknown_screen_ids"] == ["checkout"]


# --- 6. foreign / invalid segment references ---------------------------------------


def test_a_foreign_segment_citation_is_rejected(db_session: Session, seeded: Seeded) -> None:
    provider = FakeProvider.always(suite_citing_a_foreign_segment(seeded))

    # `testgen_source_ref_enum_max=0` keeps the POST-GENERATION validator as the
    # gate under test. Since `app.testgen.references`, a small catalogue is also
    # sent to the provider as an `enum` and refuses a bad ID one layer earlier -
    # a stronger guard, covered by `tests/test_testgen_reference_contract.py`.
    # This test is about the validator, so it pins the configuration in which
    # the validator is what answers.
    with pytest.raises(TraceabilityError) as exc:
        service(provider, testgen_source_ref_enum_max=0).generate(
            db_session, project_id=seeded.project_id
        )

    problems = exc.value.details["problems"]
    assert problems[0]["kind"] == "unknown_segment"
    assert problems[0]["segment_id"] == FOREIGN_SEGMENT_ID
    assert versions_for(db_session, seeded.project_id) == []


def test_a_malformed_segment_id_is_rejected(db_session: Session, seeded: Seeded) -> None:
    provider = FakeProvider.always(suite_citing_a_malformed_segment(seeded))

    # **A malformed ID is now refused at the contract boundary, at every
    # setting.** `app.testgen.references.CitedSourceRef` applies the canonical
    # `seg_<doc>_<ordinal>` rule when the response is *parsed*, independently of
    # whether the catalogue was small enough to send as an `enum` - so this
    # never reaches the traceability validator from a generation any more. That
    # is the point of the change: a live run emitted the literal string
    # "segment_id" and paid for both of its calls before the validator saw it.
    #
    # The validator's own `malformed_segment_id` verdict still has its direct
    # test in `tests/test_testgen_source_refs.py`, where it is checked against
    # the validator rather than through the service.
    with pytest.raises(LLMError) as exc:
        service(provider, testgen_source_ref_enum_max=0).generate(
            db_session, project_id=seeded.project_id
        )

    assert exc.value.details["schema"] == "CitedTestSuite"
    problems = exc.value.details["output_problems"]
    assert any("source_refs" in problem["path"] for problem in problems), "the exact path"
    assert any("canonical segment ID" in problem["message"] for problem in problems)
    assert versions_for(db_session, seeded.project_id) == []


def test_another_projects_segment_is_foreign(db_session: Session, seeded: Seeded) -> None:
    """The allowed set is project-scoped, so a real ID from elsewhere still fails."""
    other = seed_approved(db_session)
    payload = valid_suite_payload(seeded)
    payload["qa"][0]["source_refs"] = [{"segment_id": other.seg(1), "confidence": "explicit"}]
    provider = FakeProvider.always(payload)

    # `testgen_source_ref_enum_max=0` keeps the POST-GENERATION validator as the
    # gate under test. Since `app.testgen.references`, a small catalogue is also
    # sent to the provider as an `enum` and refuses a bad ID one layer earlier -
    # a stronger guard, covered by `tests/test_testgen_reference_contract.py`.
    # This test is about the validator, so it pins the configuration in which
    # the validator is what answers.
    with pytest.raises(TraceabilityError) as exc:
        service(provider, testgen_source_ref_enum_max=0).generate(
            db_session, project_id=seeded.project_id
        )

    assert exc.value.details["problems"][0]["segment_id"] == other.seg(1)


# --- 7. bounded repair -------------------------------------------------------------


def test_the_bound_is_one_repair_and_is_not_configurable() -> None:
    assert MAX_REPAIR_ATTEMPTS == 1
    assert not hasattr(settings(), "testgen_repair_attempts")


def test_a_rejected_suite_is_repaired_once_and_then_accepted(
    db_session: Session, seeded: Seeded
) -> None:
    provider = FakeProvider(
        suite_with_an_unsourced_case(seeded),  # rejected
        valid_suite_payload(seeded),  # accepted
    )
    response = repairing_service(provider).generate(db_session, project_id=seeded.project_id)

    assert provider.call_count == 2
    assert response.test_suite_version.version_no == 1
    assert len(versions_for(db_session, seeded.project_id)) == 1


def test_the_repair_prompt_states_what_was_wrong_and_shows_the_rejected_suite(
    db_session: Session, seeded: Seeded
) -> None:
    provider = FakeProvider(suite_referencing_an_absent_screen(seeded), valid_suite_payload(seeded))
    repairing_service(provider).generate(db_session, project_id=seeded.project_id)

    repair = provider.calls[1].prompt
    assert "PREVIOUS ATTEMPT WAS REJECTED" in repair
    assert "This is the test suite you returned last time:" in repair
    assert "checkout" in repair
    assert "CORRECT IT" in repair
    # The catalogue and the approved flow are resent: the seam is single-shot.
    assert "APPROVED FLOW" in repair
    assert f"[{seeded.seg(1)}]" in repair


def test_a_second_failure_is_not_repaired_again(db_session: Session, seeded: Seeded) -> None:
    """Exactly two calls, then the failure propagates. Never an open loop."""
    provider = FakeProvider.always(suite_with_an_unsourced_case(seeded))

    with pytest.raises(TraceabilityError):
        repairing_service(provider).generate(db_session, project_id=seeded.project_id)

    assert provider.call_count == 2
    assert versions_for(db_session, seeded.project_id) == []


def test_the_successful_run_records_how_many_repairs_it_used(
    db_session: Session, seeded: Seeded
) -> None:
    provider = FakeProvider(suite_with_an_unsourced_case(seeded), valid_suite_payload(seeded))
    repairing_service(provider).generate(db_session, project_id=seeded.project_id)

    run = runs_for(db_session, seeded.project_id)[-1]
    assert run.input_summary["provider_calls"] == 2
    assert run.input_summary["repairs_used"] == 1
    assert run.input_summary["max_repair_attempts"] == 1


def test_a_repaired_run_reports_the_cost_of_both_calls(db_session: Session, seeded: Seeded) -> None:
    provider = FakeProvider(suite_with_an_unsourced_case(seeded), valid_suite_payload(seeded))
    response = repairing_service(provider).generate(db_session, project_id=seeded.project_id)

    assert response.llm.tokens.input_tokens == 2400
    assert response.llm.tokens.output_tokens == 1700


def test_an_infrastructure_failure_is_never_repaired(db_session: Session, seeded: Seeded) -> None:
    """Re-asking does not fix auth, a rate limit or a timeout."""
    provider = FakeProvider(
        LLMError("rate limited", details={"provider": "fake"}),
        valid_suite_payload(seeded),
    )
    with pytest.raises(LLMError):
        service(provider).generate(db_session, project_id=seeded.project_id)

    assert provider.call_count == 1, "no second call was bought"
    assert versions_for(db_session, seeded.project_id) == []


def test_a_repairable_provider_output_failure_is_repaired(
    db_session: Session, seeded: Seeded
) -> None:
    provider = FakeProvider(
        LLMError(
            "output did not validate",
            details={"provider": "fake", REPAIRABLE_OUTPUT: True},
        ),
        valid_suite_payload(seeded),
    )
    response = repairing_service(provider).generate(db_session, project_id=seeded.project_id)

    assert provider.call_count == 2
    assert response.test_suite_version.version_no == 1


# --- 8. the LLM audit --------------------------------------------------------------


def test_a_single_generation_is_audited_with_the_generation_purpose(
    db_session: Session, seeded: Seeded
) -> None:
    provider = FakeProvider(valid_suite_payload(seeded))
    service(provider).generate(db_session, project_id=seeded.project_id)

    calls = calls_for(db_session, seeded.project_id)
    assert [call.purpose for call in calls] == [PURPOSE]
    assert calls[0].status is LLMCallStatus.SUCCEEDED
    assert calls[0].provider == "fake"
    assert calls[0].model == "fake-model-1"
    assert calls[0].input_tokens == 1200
    assert calls[0].output_tokens == 850


def test_the_purposes_are_the_two_the_requirement_names() -> None:
    assert PURPOSE == "test_generation"
    assert REPAIR_PURPOSE == "test_generation_repair"


def test_a_repair_round_audits_both_purposes_in_order(db_session: Session, seeded: Seeded) -> None:
    provider = FakeProvider(suite_with_an_unsourced_case(seeded), valid_suite_payload(seeded))
    repairing_service(provider).generate(db_session, project_id=seeded.project_id)

    calls = calls_for(db_session, seeded.project_id)
    assert {call.purpose for call in calls} == {PURPOSE, REPAIR_PURPOSE}
    assert provider.purposes == [PURPOSE, REPAIR_PURPOSE]


def test_the_rejected_call_is_audited_too(db_session: Session, seeded: Seeded) -> None:
    """It completed and was billed; only its output was unusable."""
    provider = FakeProvider(suite_with_an_unsourced_case(seeded), valid_suite_payload(seeded))
    repairing_service(provider).generate(db_session, project_id=seeded.project_id)

    initial = [c for c in calls_for(db_session, seeded.project_id) if c.purpose == PURPOSE]
    assert len(initial) == 1
    assert initial[0].status is LLMCallStatus.SUCCEEDED


def test_the_audit_row_records_shape_not_content(db_session: Session, seeded: Seeded) -> None:
    provider = FakeProvider(valid_suite_payload(seeded))
    service(provider).generate(db_session, project_id=seeded.project_id)

    call = calls_for(db_session, seeded.project_id)[0]
    assert call.request_metadata["prompt_version"] == PROMPT_VERSION
    assert call.request_metadata["segment_count"] == 5
    assert call.request_metadata["screen_count"] == 2
    assert call.request_metadata["attempt"] == 0
    assert call.request_metadata["max_output_tokens"] == 16_000
    assert call.request_metadata["thinking_level"] == "low"

    blob = json.dumps({**call.request_metadata, **call.response_metadata})
    for secret in ("APPROVED FLOW", "CorrectHorse1", seeded.seg(1)):
        assert secret not in blob


def test_a_failed_provider_call_is_audited_as_failed(db_session: Session, seeded: Seeded) -> None:
    provider = FakeProvider(
        LLMError(
            "truncated",
            details={
                "provider": "fake",
                "model": "fake-model-1",
                "usage": {"input_tokens": 900, "output_tokens": 16000},
            },
        )
    )
    with pytest.raises(LLMError):
        service(provider).generate(db_session, project_id=seeded.project_id)

    call = calls_for(db_session, seeded.project_id)[0]
    assert call.status is LLMCallStatus.FAILED
    assert call.purpose == PURPOSE
    assert call.error_type == "LLMError"
    assert call.error_message == "truncated"
    # The spend a failed call still incurred.
    assert call.input_tokens == 900
    assert call.output_tokens == 16000


def test_the_audit_rows_are_linked_to_the_run(db_session: Session, seeded: Seeded) -> None:
    provider = FakeProvider(valid_suite_payload(seeded))
    response = service(provider).generate(db_session, project_id=seeded.project_id)

    call = calls_for(db_session, seeded.project_id)[0]
    assert call.processing_run_id == response.processing_run_id
    assert call.project_id == seeded.project_id


# --- 9. budget guard ---------------------------------------------------------------


def test_an_exhausted_output_budget_prevents_the_provider_call(
    db_session: Session, seeded: Seeded
) -> None:
    """Requirement 18: the guard runs BEFORE the call, so a refusal costs nothing.

    The output dimension, which a configuration can legitimately exhaust: the
    per-run ceiling is below what one call's per-purpose ceiling would reserve.

    Enforcement is stated explicitly, because a *usage* ceiling now refuses
    only where the deployment has said ceilings may refuse. The call bound is
    not covered by that and still holds either way — see
    `RunBudget.enforce_output_tokens`.
    """
    provider = FakeProvider(valid_suite_payload(seeded))

    with pytest.raises(BudgetExceededError) as exc:
        service(
            provider,
            testgen_max_output_tokens_per_run=100,
            testgen_max_output_tokens=16_000,
            llm_budget_enforced=True,
        ).generate(db_session, project_id=seeded.project_id)

    assert provider.call_count == 0, "refused before the provider was touched"
    assert exc.value.details["limit"] == "output_tokens"
    assert exc.value.details["stage"] == "run_budget"
    assert versions_for(db_session, seeded.project_id) == []


def test_an_unenforced_output_ceiling_does_not_stop_the_run(
    db_session: Session, seeded: Seeded
) -> None:
    """The same configuration, with enforcement off, generates.

    A deployment that sets `LLM_BUDGET_ENFORCED=false` is saying its ceilings
    report rather than refuse. The token ceiling used to refuse anyway, which
    stopped generations the operator had not asked to stop — and did it at the
    *second* call, after the first was paid for.
    """
    provider = FakeProvider(valid_suite_payload(seeded))

    response = service(
        provider,
        testgen_max_output_tokens_per_run=100,
        testgen_max_output_tokens=16_000,
        llm_budget_enforced=False,
    ).generate(db_session, project_id=seeded.project_id)

    assert provider.call_count == 1
    assert response.test_suite_version.version_no == 1


def test_the_call_bound_holds_whatever_the_spending_policy_is(
    db_session: Session, seeded: Seeded
) -> None:
    """Bounded retries are a reliability guard, not a spending ceiling.

    Turning enforcement off must not turn a bounded repair loop into an
    unbounded one, so `max_calls` refuses regardless.
    """
    # One call allowed, and a first answer the gate refuses: the repair is the
    # second call, and the bound is what stops it.
    provider = FakeProvider(suite_with_an_unsourced_case(seeded), valid_suite_payload(seeded))

    with pytest.raises(AppError):
        service(
            provider,
            testgen_max_provider_calls_per_run=1,
            llm_budget_enforced=False,
        ).generate(db_session, project_id=seeded.project_id)

    assert provider.call_count == 1, "the bound held with spending unenforced"


def test_the_default_buys_exactly_one_repair_and_then_stops(
    db_session: Session, seeded: Seeded
) -> None:
    """The live configuration: two calls at most, whatever goes wrong.

    `FakeProvider.always` returns the same untraceable suite to both, so the
    repair is attempted once and the run then ends on the bound. The failure
    that surfaces is the validation problem itself, not a budget refusal
    layered on top of it — the service checks affordability before deciding to
    repair, so the diagnosis stays the useful one.
    """
    provider = FakeProvider.always(suite_with_an_unsourced_case(seeded))

    with pytest.raises(TraceabilityError):
        service(provider).generate(db_session, project_id=seeded.project_id)

    assert provider.call_count == 2, "the generation and one repair, then stop"
    assert versions_for(db_session, seeded.project_id) == []


def test_a_second_failure_never_buys_a_third_call(db_session: Session, seeded: Seeded) -> None:
    """The bound, stated as its own contract.

    Enumerated by a `range` over `MAX_REPAIR_ATTEMPTS`, so no configuration
    makes this a loop: raising the call budget cannot buy a third attempt.
    """
    provider = FakeProvider.always(suite_with_an_unsourced_case(seeded))

    with pytest.raises(TraceabilityError):
        service(
            provider,
            testgen_max_provider_calls_per_run=5,
            testgen_max_output_tokens_per_run=80_000,
        ).generate(db_session, project_id=seeded.project_id)

    assert provider.call_count == 2, "the bound is the code, not the budget"
    assert versions_for(db_session, seeded.project_id) == []


def test_a_budget_refusal_is_recorded_on_the_run(db_session: Session, seeded: Seeded) -> None:
    provider = FakeProvider(valid_suite_payload(seeded))
    with pytest.raises(BudgetExceededError):
        service(
            provider,
            testgen_max_output_tokens_per_run=100,
            testgen_max_output_tokens=16_000,
            llm_budget_enforced=True,
        ).generate(db_session, project_id=seeded.project_id)

    run = runs_for(db_session, seeded.project_id)[-1]
    assert run.status is ProcessingRunStatus.FAILED
    assert run.error_details["code"] == "budget_exceeded"
    assert run.error_details["details"]["stage"] == "run_budget"
    assert run.test_case_version_id is None


def test_the_successful_run_records_both_budget_levels(db_session: Session, seeded: Seeded) -> None:
    provider = FakeProvider(valid_suite_payload(seeded))
    service(provider).generate(db_session, project_id=seeded.project_id)

    summary = runs_for(db_session, seeded.project_id)[-1].input_summary
    assert summary["run_budget"]["calls_made"] == 1, "a valid first response needs no repair"
    assert summary["run_budget"]["calls_allowed"] == 2
    assert summary["run_budget"]["output_tokens"] == 850
    assert "project_budget" in summary


def test_the_run_budget_is_fresh_for_each_generation(db_session: Session, seeded: Seeded) -> None:
    """A service used twice must not have the first run starve the second."""
    other = seed_approved(db_session)
    svc = TestGenerationService(
        provider=FakeProvider(valid_suite_payload(seeded), valid_suite_payload(other)),
        settings=settings(),
    )
    svc.generate(db_session, project_id=seeded.project_id)
    second = svc.generate(db_session, project_id=other.project_id)

    assert second.test_suite_version.version_no == 1


# --- 10. the processing run --------------------------------------------------------


def test_a_successful_generation_populates_test_case_version_id(
    db_session: Session, seeded: Seeded
) -> None:
    provider = FakeProvider(valid_suite_payload(seeded))
    response = service(provider).generate(db_session, project_id=seeded.project_id)

    run = db_session.get(ProcessingRun, response.processing_run_id)
    assert run is not None
    assert run.test_case_version_id == response.test_suite_version.id
    assert run.test_case_version is not None
    assert run.status is ProcessingRunStatus.SUCCEEDED
    assert run.completed_at is not None
    # A generation run produced no flow, so the flow column stays null.
    assert run.flow_version_id is None


def test_the_run_records_what_it_generated_from(db_session: Session, seeded: Seeded) -> None:
    provider = FakeProvider(valid_suite_payload(seeded))
    response = service(provider).generate(db_session, project_id=seeded.project_id)

    summary = db_session.get(ProcessingRun, response.processing_run_id).input_summary
    assert summary["stage"] == "test_generation"
    assert summary["flow_version_id"] == str(seeded.approved_version_id)
    assert summary["flow_version_no"] == 1
    assert summary["segment_count"] == 5
    assert summary["document_count"] == 1
    assert summary["prompt_versions"] == {"test_generation": PROMPT_VERSION}
    assert uuid.UUID(summary["approval_id"])


def test_the_run_is_linked_to_the_documents_it_read(db_session: Session, seeded: Seeded) -> None:
    provider = FakeProvider(valid_suite_payload(seeded))
    response = service(provider).generate(db_session, project_id=seeded.project_id)

    run = db_session.get(ProcessingRun, response.processing_run_id)
    assert [document.id for document in run.documents] == [seeded.document_id]


def test_a_project_with_no_segments_is_refused(db_session: Session) -> None:
    from app.models import Project, Website

    website = Website(name=f"Empty {uuid.uuid4().hex[:8]}", base_url="https://e.test")
    project = Project(website=website, name="Nothing ingested")
    db_session.add(project)
    db_session.flush()
    approve_flow(
        db_session,
        project.id,
        Flow.model_validate(
            {
                "name": "Imagined",
                "screens": [{"screen_id": "only", "name": "Only", "source_refs": []}],
                "source_refs": [],
            }
        ),
        # A flow citing nothing can only exist as a human edit: approving an
        # AI-generated one would fail traceability before this test began.
        origin=ArtifactOrigin.HUMAN_EDITED,
    )

    provider = FakeProvider()
    with pytest.raises(AppError, match="no source segments"):
        service(provider).generate(db_session, project_id=project.id)
    assert provider.call_count == 0


# --- 11. the TestCaseVersion -------------------------------------------------------


def test_the_version_records_origin_actor_and_lineage(db_session: Session, seeded: Seeded) -> None:
    provider = FakeProvider(valid_suite_payload(seeded))
    service(provider).generate(db_session, project_id=seeded.project_id)

    version = versions_for(db_session, seeded.project_id)[0]
    assert version.project_id == seeded.project_id
    assert version.origin is ArtifactOrigin.AI_GENERATED
    assert version.created_by == "ai:fake-model-1"
    assert version.version_no == 1
    assert version.parent_version_id is None
    assert version.is_current is True


def test_the_actor_names_the_model_that_answered(db_session: Session, seeded: Seeded) -> None:
    provider = FakeProvider(valid_suite_payload(seeded), model="gemini-3-flash-preview")
    service(provider).generate(db_session, project_id=seeded.project_id)

    assert versions_for(db_session, seeded.project_id)[0].created_by == (
        "ai:gemini-3-flash-preview"
    )


def test_an_explicit_actor_is_recorded_beside_the_model(
    db_session: Session, seeded: Seeded
) -> None:
    provider = FakeProvider(valid_suite_payload(seeded))
    service(provider).generate(
        db_session, project_id=seeded.project_id, created_by="pipeline:nightly"
    )

    # R-27: an AI-written suite never reads as written by whoever asked.
    created_by = versions_for(db_session, seeded.project_id)[0].created_by
    assert created_by.startswith("ai:")
    assert created_by.endswith("(requested by pipeline:nightly)")


def test_a_second_generation_chains_and_promotes(db_session: Session, seeded: Seeded) -> None:
    """Lineage and `is_current` come from the existing versioning utilities."""
    first = service(FakeProvider(valid_suite_payload(seeded))).generate(
        db_session, project_id=seeded.project_id
    )
    second = service(
        FakeProvider(
            qa_only_suite(seeded) | {"developer": valid_suite_payload(seeded)["developer"][:1]}
        )
    ).generate(db_session, project_id=seeded.project_id)

    rows = versions_for(db_session, seeded.project_id)
    assert [row.version_no for row in rows] == [1, 2]
    assert rows[0].is_current is False
    assert rows[1].is_current is True
    assert rows[1].parent_version_id == first.test_suite_version.id
    assert second.test_suite_version.version_no == 2


def test_the_stored_artifact_is_exactly_the_suite_dump(db_session: Session, seeded: Seeded) -> None:
    payload = valid_suite_payload(seeded)
    provider = FakeProvider(payload)
    service(provider).generate(db_session, project_id=seeded.project_id)

    version = versions_for(db_session, seeded.project_id)[0]
    assert version.artifact == TestSuite.model_validate(payload).model_dump(mode="json")


def test_the_version_summary_counts_the_suite(db_session: Session, seeded: Seeded) -> None:
    provider = FakeProvider(valid_suite_payload(seeded))
    response = service(provider).generate(db_session, project_id=seeded.project_id)

    summary = response.test_suite_version
    assert (summary.qa_count, summary.developer_count) == (
        EXPECTED_QA_COUNT,
        EXPECTED_DEVELOPER_COUNT,
    )
    assert summary.cited_segment_count == len(
        {
            ref["segment_id"]
            for kind in ("qa", "developer")
            for case in valid_suite_payload(seeded)[kind]
            for ref in case["source_refs"]
        }
    )
    assert summary.origin.value == "ai_generated"


def test_a_suite_with_non_ascii_cases_persists_intact(db_session: Session, seeded: Seeded) -> None:
    """A Hinglish or Tamil suite must survive generation and storage."""
    payload = valid_suite_payload(seeded)
    payload["qa"][0]["title"] = "वैध क्रेडेंशियल से उपयोगकर्ता साइन इन होता है"
    payload["qa"][0]["expected_result"] = "டாஷ்போர்டு பக்கம் காட்டப்படும்"
    provider = FakeProvider(payload)

    service(provider).generate(db_session, project_id=seeded.project_id)
    stored = TestSuite.model_validate(versions_for(db_session, seeded.project_id)[0].artifact)

    assert stored.qa[0].title == "वैध क्रेडेंशियल से उपयोगकर्ता साइन इन होता है"
    assert stored.qa[0].expected_result == "டாஷ்போர்டு பக்கம் காட்டப்படும்"


# --- 12. the approved flow is not mutated ------------------------------------------


def test_generation_does_not_mutate_the_approved_flow(db_session: Session, seeded: Seeded) -> None:
    from app.models import FlowVersion

    version = db_session.get(FlowVersion, seeded.approved_version_id)
    assert version is not None
    before = json.dumps(version.artifact, sort_keys=True)

    service(FakeProvider(valid_suite_payload(seeded))).generate(
        db_session, project_id=seeded.project_id
    )

    db_session.expire(version)
    assert json.dumps(version.artifact, sort_keys=True) == before
    assert version.is_current is True
    assert version.version_no == seeded.approved_version_no


def test_generation_writes_no_flow_version(db_session: Session, seeded: Seeded) -> None:
    from app.models import FlowVersion

    def flow_count() -> int:
        return db_session.execute(
            sa.select(sa.func.count())
            .select_from(FlowVersion.__table__)
            .where(FlowVersion.project_id == seeded.project_id)
        ).scalar_one()

    before = flow_count()
    service(FakeProvider(valid_suite_payload(seeded))).generate(
        db_session, project_id=seeded.project_id
    )
    assert flow_count() == before


def test_generation_writes_no_approval_record(db_session: Session, seeded: Seeded) -> None:
    """Generating tests is not an approval of anything."""
    from app.models import ApprovalRecord

    def approval_count() -> int:
        return db_session.execute(
            sa.select(sa.func.count())
            .select_from(ApprovalRecord.__table__)
            .where(ApprovalRecord.project_id == seeded.project_id)
        ).scalar_one()

    before = approval_count()
    service(FakeProvider(valid_suite_payload(seeded))).generate(
        db_session, project_id=seeded.project_id
    )
    assert approval_count() == before


def test_the_in_memory_flow_object_is_not_mutated(db_session: Session, seeded: Seeded) -> None:
    before = seeded.flow.model_dump(mode="json")
    service(FakeProvider(valid_suite_payload(seeded))).generate(
        db_session, project_id=seeded.project_id
    )
    assert seeded.flow.model_dump(mode="json") == before


# --- transaction discipline --------------------------------------------------------


def test_the_service_commits_only_to_make_a_run_resumable(
    db_session: Session, seeded: Seeded, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The caller owns the transaction, with exactly one documented exception.

    The rule was "the service never commits", and the reason it has moved is
    the same one that moved it for `app.flow.service` in M3. A refused draft
    is written to `processing_run_chunks`, which references
    `processing_runs.id`, on a session of its own — because a draft written on
    the generation's session would be rolled back with it, which is the whole
    failure durable drafts exist to fix. A live ParcelPilot repair lost its
    connection after a complete 110-case suite had been generated, and the run
    took the suite down with it.

    So the run row is committed once, before the first call, by
    `_resumable_store`. Everything else about the transaction is unchanged:
    the suite version, the run's completion and its spend are all still the
    caller's to commit, and `app.api.v1.tests` still commits on success only.

    Pinned by *count* over the module's literal text, so an accidental commit
    anywhere else still fails this test.
    """
    committed: list[bool] = []
    monkeypatch.setattr(type(db_session), "commit", lambda self: committed.append(True))

    service(FakeProvider(valid_suite_payload(seeded))).generate(
        db_session, project_id=seeded.project_id
    )

    assert len(committed) <= 1, "at most the one commit, never two"

    source = (PROJECT_ROOT / "app" / "testgen" / "service.py").read_text(encoding="utf-8")
    assert source.count("session.commit()") == 1, "exactly one commit in the module"
    before = source.split("session.commit()")[0]
    assert "_resumable_store" in before, "and it is the documented one"


def test_a_resumable_run_is_committed_before_the_first_call(
    db_session: Session, seeded: Seeded, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The one commit happens before anything is asked for, not after.

    A draft saved mid-failure can only cite a run row that already exists, so
    the commit has to precede the first provider call. `tests/
    test_testgen_draft_resume.py` drives the durability this buys; this pins
    the ordering that makes it possible.
    """
    order: list[str] = []
    monkeypatch.setattr(type(db_session), "commit", lambda self: order.append("commit"))

    provider = FakeProvider(valid_suite_payload(seeded))
    original = provider.generate_structured

    def record(**kwargs: object) -> object:
        order.append("call")
        return original(**kwargs)

    provider.generate_structured = record  # type: ignore[method-assign]
    service(provider).generate(db_session, project_id=seeded.project_id)

    assert order and order[0] == "commit", order


# --- continuation: a suite finished in parts -----------------------------------
#
# The unit tests for the mechanism are in `test_flow_continuation.py`. These are
# the integration ones, through the real `generate`.
#
# Why generation needs this at all is on record: on 2026-10-23 the generation
# went out at 40,000 tokens, the repair at 16,000, and the repair truncated at
# 15,983 — unrecoverable the moment it was sent, with every case it had written
# discarded. A suite is the largest single output in the system.


def _suite_cut_at(payload: dict[str, Any], marker: str) -> tuple[Any, int]:
    """A `MAX_TOKENS` failure whose text stops just before `marker`."""
    text = json.dumps(payload)
    keep = text.index(marker)

    def truncate(**_kwargs: Any) -> Any:
        raise LLMError(
            "provider response hit max_tokens before completing the output",
            details={
                "stop_reason": "MAX_TOKENS",
                "usage": {"input_tokens": 1_000, "output_tokens": 16_000},
            },
            raw_output=text[:keep],
        )

    return truncate, keep


def _suite_remainder(payload: dict[str, Any], keep: int) -> Any:
    """The cases the truncated answer did not reach, as a continuation part."""
    text = json.dumps(payload)

    def rest(*, schema: Any, **_kwargs: Any) -> Any:
        held = {
            case["test_id"]
            for name in ("qa", "developer")
            for case in extract_complete_items(text[:keep], name)
        }
        return schema.model_validate(
            {
                "qa": [c for c in payload["qa"] if c["test_id"] not in held],
                "developer": [c for c in payload["developer"] if c["test_id"] not in held],
            }
        )

    return rest


def test_a_truncated_suite_is_finished_in_parts(db_session: Session, seeded: Seeded) -> None:
    """The integration property: `_validate` judges the merged suite.

    Every validator the single-call path runs — traceability, the quality gate,
    the size limits, executability — runs on the total, and does not know a
    continuation happened.
    """
    payload = valid_suite_payload(seeded)
    truncate, keep = _suite_cut_at(payload, payload["developer"][0]["test_id"])
    provider = FakeProvider(truncate, _suite_remainder(payload, keep))

    response = service(provider).generate(db_session, project_id=seeded.project_id)

    assert response.test_suite_version.version_no == 1
    assert response.status.value == "succeeded"
    assert provider.call_count == 2, "two parts, one attempt"

    stored = versions_for(db_session, seeded.project_id)
    assert len(stored) == 1
    suite = stored[0].artifact
    assert [c["test_id"] for c in suite["qa"]] == [c["test_id"] for c in payload["qa"]]
    assert [c["test_id"] for c in suite["developer"]] == [
        c["test_id"] for c in payload["developer"]
    ]


def test_the_continuation_asks_only_for_the_cases_still_missing(
    db_session: Session, seeded: Seeded
) -> None:
    """The QA cases that arrived whole are excluded, not paid for twice."""
    payload = valid_suite_payload(seeded)
    truncate, keep = _suite_cut_at(payload, payload["developer"][0]["test_id"])
    provider = FakeProvider(truncate, _suite_remainder(payload, keep))

    service(provider).generate(db_session, project_id=seeded.project_id)

    second = provider.calls[1].prompt
    assert "DO NOT REPEAT" in second
    assert "In `qa`:" in second
    for case in payload["qa"]:
        assert f"- {case['test_id']}" in second, case["test_id"]
    assert provider.calls[1].schema.__name__.startswith("Continued")
    assert provider.calls[0].purpose == provider.calls[1].purpose, "one attempt"


def test_a_suite_continuation_that_cannot_finish_fails_the_run(
    db_session: Session, seeded: Seeded
) -> None:
    """Still not repairable, so the run ends and no version is written."""
    payload = valid_suite_payload(seeded)
    truncate, _ = _suite_cut_at(payload, payload["developer"][0]["test_id"])
    provider = FakeProvider(truncate, truncate)

    with pytest.raises(IncompleteOutput) as caught:
        service(provider).generate(db_session, project_id=seeded.project_id)

    assert caught.value.details["continuation_outcome"] == "stalled"
    metrics = caught.value.details["continuation"]
    assert metrics["accepted_by_collection"]["qa"] >= 1, "the QA cases are on the error"
    assert versions_for(db_session, seeded.project_id) == []


def test_every_part_of_a_continued_generation_is_audited(
    db_session: Session, seeded: Seeded
) -> None:
    """A continuation costs nothing in audit fidelity.

    Each part is its own `llm_calls` row, because each is its own provider
    request with its own tokens — and the run's money ceiling is enforced per
    part, where it is enforced for every other call.
    """
    payload = valid_suite_payload(seeded)
    truncate, keep = _suite_cut_at(payload, payload["developer"][0]["test_id"])
    provider = FakeProvider(truncate, _suite_remainder(payload, keep))

    service(provider).generate(db_session, project_id=seeded.project_id)

    recorded = calls_for(db_session, seeded.project_id)
    assert len(recorded) == 2, "one row per part"
    assert {call.status.value for call in recorded} == {"failed", "succeeded"}


def test_a_continuation_cannot_spend_past_the_run_s_call_ceiling(
    db_session: Session, seeded: Seeded
) -> None:
    """A continuation part is a provider call and is admitted like any other.

    This is what makes "there is no `max_parts`" safe to say: the bound is the
    run's own *configured* ceiling, enforced where every other call is
    enforced, so an answer that needs more parts than the run was funded for
    stops at the ceiling instead of looping. Nothing is persisted.
    """
    payload = valid_suite_payload(seeded)
    truncate, keep = _suite_cut_at(payload, payload["developer"][0]["test_id"])
    # One call allowed, and the first one truncates - so the continuation needs
    # a second the run has not been funded for.
    # `llm_budget_enforced` is what turns the ceilings from accounting into
    # admission - `RunBudget` is built with `enforce_calls` set from it - so a
    # test about refusal has to ask for enforcement, exactly as a deployment
    # does.
    svc = service(
        FakeProvider(truncate, _suite_remainder(payload, keep)),
        testgen_max_provider_calls_per_run=1,
        llm_budget_enforced=True,
    )

    with pytest.raises(AppError) as caught:
        svc.generate(db_session, project_id=seeded.project_id)

    assert not isinstance(caught.value, IncompleteOutput), (
        "stopped by the ceiling, not by the continuation running out of progress"
    )
    assert versions_for(db_session, seeded.project_id) == []


def test_a_suite_assembled_from_parts_is_approvable_on_the_same_terms(
    db_session: Session, seeded: Seeded
) -> None:
    """The end-to-end positive control: continuation is transport, not status.

    A suite built from two provider responses faces every gate a single-response
    suite faces - both collections present, traceability, the quality gate - and
    is signed off identically. If continuation could produce something that
    merely *looked* complete, this is where it would show.
    """
    from app.flow.schemas import ApprovalRequest, ReviewAction
    from app.testgen.approval_service import TestSuiteApprovalService

    payload = valid_suite_payload(seeded)
    truncate, keep = _suite_cut_at(payload, payload["developer"][0]["test_id"])
    provider = FakeProvider(truncate, _suite_remainder(payload, keep))

    service(provider).generate(db_session, project_id=seeded.project_id)
    stored = versions_for(db_session, seeded.project_id)
    assert len(stored) == 1

    record = TestSuiteApprovalService().submit_approval(
        db_session,
        project_id=seeded.project_id,
        request=ApprovalRequest(
            version_no=stored[0].version_no, action=ReviewAction.APPROVED, actor="reviewer"
        ),
    )

    assert record is not None
    artifact = stored[0].artifact
    assert [c["test_id"] for c in artifact["qa"]] == [c["test_id"] for c in payload["qa"]]
    assert [c["test_id"] for c in artifact["developer"]] == [
        c["test_id"] for c in payload["developer"]
    ]
