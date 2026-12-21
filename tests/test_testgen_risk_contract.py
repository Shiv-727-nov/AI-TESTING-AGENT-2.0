"""The recurring `thin_risk` failure, and the two things that end it.

The fourth real run against the authentication/account-dashboard flow cleared
objectives, assertions and citations - the three previous fixes held - and was
refused for one kind alone:

    thin_risk: 5
        QA-HOME-001   critical, no risk      QA-RESET-001  high, no risk
        QA-HOME-002   high, no risk          QA-RESET-002  high, no risk
        QA-DASH-001   critical, no risk

**Why it survived three rounds of fixing.** `risk` was the one field that could
not be made required the way `objective`, `assertions` and `source_refs` were.
It is owed only by a case claiming `critical` or `high`, and
`gemini_response_schema` emits no conditional keywords - so the previous round
judged the options to be "required of every case" (which would oblige a `low`
case to carry a rationale it does not need, teaching the model to invent one)
or "optional". It chose optional, and an optional field is one a constrained
decoder may simply omit.

That reasoning was right about the danger and wrong about the options. The
third choice is **required and nullable**: the key must be emitted, so omission
is impossible, while `null` stays legal for a case that owes nothing. The model
is made to *decide* rather than allowed to skip. `thin_fields` still judges
whether `null` was an acceptable answer, because that depends on the priority
the case chose and no schema here can express the dependency.

**And a deterministic fallback, for when the model still will not decide.**
After the bounded repair is spent, if everything still blocking is an urgent
case with no risk, the priority is lowered to `medium` rather than the suite
being refused. That is the contract's own answer - the prompt has told the
model to do exactly this since v19 - applied by the service when the model
does not. It writes no impact, no likelihood and no rationale, it never raises
a priority, it leaves a case whose risk is present alone, and every downgrade
is reported as a `priority_downgraded` warning naming the test ID.

**This is the one place the service changes what the model returned**, against
the rule `_check_quality` states for everywhere else ("Nothing is trimmed,
rewritten or synthesised"). The conflict is deliberate and reported; the
exception is drawn as narrowly as it can be, and `test_any_other_blocking_kind_still_refuses_the_suite`
is what holds it there.

Offline and deterministic: `FakeProvider` only, no key, no network.
"""

import uuid
from typing import Any

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.config import Settings
from app.core.errors import AppError, TestSuiteQualityError
from app.llm.gemini import gemini_response_schema
from app.models.artifact import TestCaseVersion as SuiteVersionRow
from app.models.enums import ArtifactOrigin
from app.schemas.enums import ExecutionStatus, Priority
from app.schemas.testing import QATestCase, TestSuite
from app.testgen.quality import check_quality
from app.testgen.schemas import GeneratedQATestCase, GeneratedTestSuite
from app.testgen.semantics import (
    DOWNGRADE_TO,
    claims_unsubstantiated_urgency,
    downgraded,
)
from app.testgen.service import TestGenerationService
from tests.fakes import FakeProvider
from tests.test_testgen_domains import DOMAINS, fixed_seg, suite_for
from tests.testgen_fixtures import approve_flow, seed_project

#: The five cases the real run reported, with the priorities it gave them.
REPORTED = {
    "QA-HOME-001": "critical",
    "QA-HOME-002": "high",
    "QA-DASH-001": "critical",
    "QA-RESET-001": "high",
    "QA-RESET-002": "high",
}

GOOD_RISK = {
    "impact": "sign-in gates every other screen in the flow",
    "likelihood": "medium",
    "rationale": "the approved flow states that both fields are required",
}


def kinds(problems: Any) -> set[str]:
    return {problem.kind for problem in problems}


def service(provider: FakeProvider, **overrides: object) -> TestGenerationService:
    return TestGenerationService(provider=provider, settings=Settings(_env_file=None, **overrides))


def versions(session: Session, project_id: uuid.UUID) -> list[SuiteVersionRow]:
    return list(
        session.execute(
            sa.select(SuiteVersionRow).where(SuiteVersionRow.project_id == project_id)
        ).scalars()
    )


def seeded(db_session: Session, domain: str = "authentication") -> tuple[Any, Any, Any]:
    project_id, _document_id, segment_ids = seed_project(db_session, name=domain)

    def seg(n: int) -> str:
        return segment_ids[n - 1]

    flow = DOMAINS[domain](seg)
    approve_flow(db_session, project_id, flow, origin=ArtifactOrigin.HUMAN_EDITED)
    return project_id, flow, seg


def as_reported(flow: Any, seg: Any, *, risk: dict[str, str] | None = None) -> dict[str, Any]:
    """The reported suite: five urgent cases, `risk` null on each.

    `null` rather than absent, because absent is no longer reachable - the key
    is required, so a decoder that omits it fails at the provider seam. This is
    the shape a schema-compliant model can still produce, and the one the
    fallback exists for.
    """
    payload = suite_for(flow, seg)
    for (test_id, priority), case in zip(REPORTED.items(), payload["qa"], strict=False):
        case["test_id"] = test_id
        case["priority"] = priority
        case["risk"] = dict(risk) if risk else None
    return payload


# --- 1. the schema: required, and nullable ---------------------------------------


def test_risk_is_required_and_nullable_in_the_generation_schema() -> None:
    """The third option the previous round did not see."""
    schema = GeneratedTestSuite.model_json_schema()["$defs"]["GeneratedQATestCase"]

    assert "risk" in schema["required"], "the key must be emitted"
    assert {"type": "null"} in schema["properties"]["risk"]["anyOf"]


def test_the_requirement_and_the_nullability_both_survive_the_converter() -> None:
    """Asserted on what `gemini_response_schema` actually emits.

    Both halves matter and they are carried by different keywords, so both are
    checked: `required` is what forces the key, `anyOf` is what keeps `null`
    legal for a case that owes no risk.
    """
    emitted = gemini_response_schema(GeneratedTestSuite)

    def find(node: Any, field: str) -> dict[str, Any] | None:
        if isinstance(node, dict):
            if field in (node.get("required") or []):
                return node
            for value in node.values():
                found = find(value, field)
                if found:
                    return found
        elif isinstance(node, list):
            for value in node:
                found = find(value, field)
                if found:
                    return found
        return None

    holder = find(emitted, "risk")
    assert holder is not None, "risk must reach the decoder's required array"
    assert {"type": "null"} in holder["properties"]["risk"]["anyOf"]
    # The earlier fixes are in the same array and must stay there.
    assert {"objective", "assertions", "source_refs"} <= set(holder["required"])


def test_omitting_the_risk_key_is_refused_at_the_provider_boundary() -> None:
    """Which is the whole point: omission is no longer available."""
    payload = {
        "test_id": "QA-HOME-001",
        "title": "signs in with valid credentials",
        "objective": "establishes that a valid sign-in reaches the dashboard",
        "category": "positive",
        "screen_id": "signin",
        "steps": [{"action": "Submit the form"}],
        "expected_result": "The dashboard is shown",
        "assertions": [{"assertion": "The dashboard is shown", "verification_method": "url"}],
        "priority": "critical",
        "source_refs": [{"segment_id": fixed_seg(1), "confidence": "explicit"}],
    }

    with pytest.raises(ValueError) as refused:
        GeneratedQATestCase.model_validate(payload)

    missing = {error["loc"] for error in refused.value.errors() if error["type"] == "missing"}
    assert ("risk",) in missing


def test_the_stored_contract_still_omits_risk_freely() -> None:
    """Historical compatibility: a stored case may lack the key entirely."""
    stored = QATestCase.model_validate(
        {
            "test_id": "QA-1",
            "title": "an older case",
            "category": "positive",
            "screen_id": "signin",
            "steps": [{"action": "do it"}],
            "expected_result": "it happens",
            "priority": "critical",
        }
    )

    assert stored.risk is None
    assert "risk" not in QATestCase.model_json_schema().get("required", [])


# --- 2. null is an answer, and whether it is the right one depends on priority ---


@pytest.mark.parametrize("priority", ["medium", "low"])
def test_null_risk_is_accepted_for_a_modest_case(priority: str) -> None:
    case = GeneratedQATestCase.model_validate(
        {
            "test_id": "QA-1",
            "title": "a modest case",
            "objective": "establishes the stated outcome",
            "category": "positive",
            "screen_id": "signin",
            "steps": [{"action": "do it"}],
            "expected_result": "it happens",
            "assertions": [{"assertion": "it happens", "verification_method": "screen text"}],
            "application_area": "authentication",
            "test_level": "UI",
            "behavior_support": "explicit",
            "priority": priority,
            "risk": None,
            "source_refs": [{"segment_id": fixed_seg(1), "confidence": "explicit"}],
        }
    )
    suite = TestSuite.model_validate({"qa": [case.model_dump(mode="json")], "developer": []})

    assert not claims_unsubstantiated_urgency(case)
    assert check_quality(suite, require_completeness=True) == []


@pytest.mark.parametrize("priority", ["critical", "high"])
def test_null_risk_is_not_accepted_for_an_urgent_case(priority: str) -> None:
    flow = DOMAINS["authentication"](fixed_seg)
    payload = suite_for(flow, fixed_seg)
    payload["qa"][0]["priority"] = priority
    payload["qa"][0]["risk"] = None
    suite = TestSuite.model_validate(payload)

    assert claims_unsubstantiated_urgency(suite.qa[0])
    assert "thin_risk" in kinds(check_quality(suite, require_completeness=True))


def test_a_grounded_risk_passes_and_is_left_alone() -> None:
    flow = DOMAINS["authentication"](fixed_seg)
    payload = suite_for(flow, fixed_seg)
    payload["qa"][0]["priority"] = "critical"
    payload["qa"][0]["risk"] = dict(GOOD_RISK)
    suite = TestSuite.model_validate(payload)

    assert not claims_unsubstantiated_urgency(suite.qa[0])
    assert check_quality(suite, require_completeness=True) == []


# --- 3. the downgrade helper, in isolation ---------------------------------------


def test_the_downgrade_changes_the_priority_and_nothing_else() -> None:
    """Never fabricates, never promotes, never touches anything but priority."""
    flow = DOMAINS["authentication"](fixed_seg)
    payload = suite_for(flow, fixed_seg)
    payload["qa"][0]["priority"] = "critical"
    payload["qa"][0]["risk"] = None
    before = TestSuite.model_validate(payload).qa[0]

    after = downgraded(before)

    assert after.priority is DOWNGRADE_TO is Priority.MEDIUM
    assert after.risk is None, "no risk was invented"
    assert after.model_dump(mode="json", exclude={"priority"}) == before.model_dump(
        mode="json", exclude={"priority"}
    ), "everything else is byte-identical"


def test_the_downgrade_never_raises_a_priority() -> None:
    """`medium` and `low` cases are not touched by the helper's precondition."""
    flow = DOMAINS["authentication"](fixed_seg)
    payload = suite_for(flow, fixed_seg)
    for priority in ("medium", "low"):
        payload["qa"][0]["priority"] = priority
        payload["qa"][0]["risk"] = None
        case = TestSuite.model_validate(payload).qa[0]
        assert not claims_unsubstantiated_urgency(case)


# --- 4. through the service: repair first, fallback only after ------------------


def test_a_repair_that_supplies_a_grounded_assessment_is_accepted(
    db_session: Session,
) -> None:
    """The model asked, and answered: no downgrade, no diagnostic."""
    project_id, flow, seg = seeded(db_session)
    provider = FakeProvider(as_reported(flow, seg), as_reported(flow, seg, risk=GOOD_RISK))

    response = service(provider).generate(db_session, project_id=project_id)

    assert len(provider.calls) == 2, "one repair"
    assert response.status == "succeeded"
    assert [w.kind for w in response.quality_warnings] == [], "nothing was downgraded"
    stored = TestSuite.model_validate(versions(db_session, project_id)[0].artifact)
    for case in stored.qa:
        if case.test_id in REPORTED:
            assert case.priority.value == REPORTED[case.test_id], "priority preserved"
            assert case.risk is not None


def test_a_repair_that_lowers_the_priority_itself_is_accepted(
    db_session: Session,
) -> None:
    """The other honest answer, and the one the prompt asks for first.

    No downgrade diagnostic here either: the model did it, so the service had
    nothing to correct.
    """
    project_id, flow, seg = seeded(db_session)
    lowered = as_reported(flow, seg)
    for case in lowered["qa"]:
        if case["test_id"] in REPORTED:
            case["priority"] = "medium"
    provider = FakeProvider(as_reported(flow, seg), lowered)

    response = service(provider).generate(db_session, project_id=project_id)

    assert response.status == "succeeded"
    assert [w.kind for w in response.quality_warnings] == []
    stored = TestSuite.model_validate(versions(db_session, project_id)[0].artifact)
    for case in stored.qa:
        if case.test_id in REPORTED:
            assert case.priority is Priority.MEDIUM
            assert case.risk is None


def test_repair_exhaustion_downgrades_and_says_so(db_session: Session) -> None:
    """The fallback: the reported failure, now producing a usable suite.

    Five urgent cases with no risk, twice over. The suite is accepted, those
    five are lowered to `medium`, and each one is named in a
    `priority_downgraded` warning - which is the existing diagnostic channel,
    so it reaches both the response and the run record.
    """
    project_id, flow, seg = seeded(db_session)
    provider = FakeProvider(as_reported(flow, seg), as_reported(flow, seg))

    response = service(provider).generate(db_session, project_id=project_id)

    assert len(provider.calls) == 2, "the ceiling is unchanged"
    assert response.status == "succeeded"

    downgrades = [w for w in response.quality_warnings if w.kind == "priority_downgraded"]
    assert {w.test_id for w in downgrades} == set(REPORTED)
    for warning in downgrades:
        assert "priority was lowered to 'medium'" in warning.detail
        assert "Nothing was invented" in warning.detail

    stored = TestSuite.model_validate(versions(db_session, project_id)[0].artifact)
    for case in stored.qa:
        if case.test_id in REPORTED:
            assert case.priority is Priority.MEDIUM
            assert case.risk is None, "no risk was fabricated to justify the old one"


def test_the_downgrade_is_recorded_on_the_run(db_session: Session) -> None:
    """Visible after the fact, not only in the response a caller may discard."""
    from app.models.processing import ProcessingRun

    project_id, flow, seg = seeded(db_session)
    provider = FakeProvider(as_reported(flow, seg), as_reported(flow, seg))

    response = service(provider).generate(db_session, project_id=project_id)

    run = db_session.get(ProcessingRun, response.processing_run_id)
    assert run is not None
    stored = run.input_summary["quality_warnings"]
    downgrades = [w for w in stored if w["kind"] == "priority_downgraded"]
    assert {w["test_id"] for w in downgrades} == set(REPORTED)
    assert all(w["severity"] == "warning" for w in downgrades)


def test_a_case_with_valid_risk_is_not_downgraded(db_session: Session) -> None:
    """The fallback is precondition-driven, not blanket.

    One urgent case keeps a grounded assessment and the other four do not; only
    the four move, and the fifth keeps the priority it earned.
    """
    project_id, flow, seg = seeded(db_session)
    partial = as_reported(flow, seg)
    kept = "QA-HOME-001"
    for case in partial["qa"]:
        if case["test_id"] == kept:
            case["risk"] = dict(GOOD_RISK)
    provider = FakeProvider(partial, partial)

    response = service(provider).generate(db_session, project_id=project_id)

    downgraded_ids = {
        w.test_id for w in response.quality_warnings if w.kind == "priority_downgraded"
    }
    assert kept not in downgraded_ids
    assert downgraded_ids == set(REPORTED) - {kept}

    stored = TestSuite.model_validate(versions(db_session, project_id)[0].artifact)
    by_id = {case.test_id: case for case in stored.qa}
    assert by_id[kept].priority.value == "critical", "it justified its urgency"
    assert by_id[kept].risk is not None


# --- 5. the exception stays narrow -----------------------------------------------


def test_any_other_blocking_kind_still_refuses_the_suite(db_session: Session) -> None:
    """The guard on the exception, and the test that keeps it narrow.

    One `missing_assertions` alongside the risk problems, and the suite is
    refused whole exactly as before - no downgrade, no version. The fallback
    applies to unresolved risk *alone*.
    """
    project_id, flow, seg = seeded(db_session)

    def also_assertionless() -> dict[str, Any]:
        payload = as_reported(flow, seg)
        payload["qa"][0]["assertions"] = []
        return payload

    provider = FakeProvider(also_assertionless(), also_assertionless())
    with pytest.raises(TestSuiteQualityError) as refused:
        service(provider).generate(db_session, project_id=project_id)

    details = str(refused.value.details)
    assert "missing_assertions" in details
    assert versions(db_session, project_id) == [], "nothing persisted"


def test_a_traceability_failure_still_refuses_the_suite(db_session: Session) -> None:
    """A different gate entirely: the fallback must not reach it."""
    project_id, flow, seg = seeded(db_session)

    def foreign() -> dict[str, Any]:
        payload = as_reported(flow, seg)
        payload["qa"][0]["source_refs"] = [
            {"segment_id": "seg_ffffff_0001", "confidence": "explicit"}
        ]
        return payload

    provider = FakeProvider(foreign(), foreign())
    # The validator is the gate under test, so the provider-side enum is off;
    # see `tests/test_testgen_reference_contract.py` for the earlier guard.
    with pytest.raises(AppError) as refused:
        service(provider, testgen_source_ref_enum_max=0).generate(db_session, project_id=project_id)

    assert "unknown_segment" in str(refused.value.details)
    assert versions(db_session, project_id) == []


def test_the_fallback_does_not_fire_on_a_first_pass_success(
    db_session: Session,
) -> None:
    """It is reached only after the repair is spent, so a clean run is untouched."""
    project_id, flow, seg = seeded(db_session)
    provider = FakeProvider(suite_for(flow, seg))

    response = service(provider).generate(db_session, project_id=project_id)

    assert len(provider.calls) == 1
    assert response.quality_warnings == []


# --- 6. every domain, and the earlier fixes ---------------------------------------


@pytest.mark.parametrize("domain", sorted(DOMAINS))
def test_the_fallback_works_independently_of_application_type(
    db_session: Session, domain: str
) -> None:
    """Nothing here is specific to authentication."""
    project_id, flow, seg = seeded(db_session, domain)

    def urgent_without_risk() -> dict[str, Any]:
        payload = suite_for(flow, seg)
        payload["qa"][0]["priority"] = "critical"
        payload["qa"][0]["risk"] = None
        return payload

    provider = FakeProvider(urgent_without_risk(), urgent_without_risk())
    response = service(provider).generate(db_session, project_id=project_id)

    assert response.status == "succeeded", domain
    downgrades = [w for w in response.quality_warnings if w.kind == "priority_downgraded"]
    assert len(downgrades) == 1, domain
    stored = TestSuite.model_validate(versions(db_session, project_id)[0].artifact)
    assert stored.qa[0].priority is Priority.MEDIUM, domain
    assert stored.qa[0].risk is None, domain


@pytest.mark.parametrize("domain", sorted(DOMAINS))
def test_the_earlier_fixes_all_still_hold(db_session: Session, domain: str) -> None:
    """Objectives, assertions, citations, support, grounding, status - per domain."""
    project_id, flow, seg = seeded(db_session, domain)
    provider = FakeProvider(suite_for(flow, seg))

    response = service(provider).generate(db_session, project_id=project_id)

    assert response.traceability.ok is True, domain
    stored = TestSuite.model_validate(versions(db_session, project_id)[0].artifact)
    citable = flow.referenced_segment_ids()
    for case in stored.qa:
        assert case.objective and case.objective != case.title, domain
        assert case.assertions and all(
            assertion.verification_method for assertion in case.assertions
        ), domain
        assert case.source_refs, domain
        assert all(ref.segment_id in citable for ref in case.source_refs), domain
        assert case.behavior_support is not None, domain
        assert case.application_area and case.test_level, domain
        assert case.status is ExecutionStatus.NOT_RUN, domain
    for unit in stored.developer:
        assert unit.grounding.value == "discovery_required", domain


def test_the_stored_artifact_is_still_readable_and_approvable() -> None:
    """Nothing in this round reaches a suite already written."""
    import json
    from pathlib import Path

    fixtures = Path(__file__).resolve().parent / "fixtures" / "phase2_reported_suite"
    stored = TestSuite.model_validate(
        json.loads((fixtures / "suite.json").read_text(encoding="utf-8"))
    )

    assert len(stored.qa) == 15
    assert check_quality(stored) == [], "still approvable"
