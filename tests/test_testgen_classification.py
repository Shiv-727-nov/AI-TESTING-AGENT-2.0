"""The fifth and last field-omission failure, and the invariant that ends them.

A real run against the inventory/catalogue flow was refused with 40 problems:
`missing_behavior_support` on all twenty QA cases and `thin_test_level` on all
twenty. One of each kind per case, and no other kind - reproduced here, and the
signature of a contract problem rather than anything case-specific.

**The same mechanism, for the fifth time.** Both fields carried a default, so
neither entered the JSON schema's `required` array, so a constrained decoder
was free to omit them. The sequence has been `developer`, then `source_refs`,
then `objective` and `assertions`, then `risk`, now these - one field per real
run, because whether an optional field is filled varies by request. The other
stages were all sound: nothing in the service or Phase 2 reads or strips these
fields, and the repair instruction has named all three since the round before
this one.

**`application_area` is fixed here too**, although this run reported only the
other two. It was populated this time; `assertions` had also been populated
once, the run before it was not. It is blocking at the generation gate on
exactly the same terms and was declared optional on exactly the same terms, so
leaving it would have scheduled a sixth run.

**And the pattern is now closed structurally.**
`test_every_field_the_gate_blocks_on_is_required_in_the_schema` derives the
blocking set by removing each field in turn and asking the gate, rather than
listing the fields it knows about. A future field that blocks at generation and
is declared optional fails that test on the day it is added, which is the only
way this stops recurring.

**A consequence worth knowing:** no omission can reach the quality gate any
more. Completeness is settled at the provider boundary, and what the gate still
owns is the *content* of a field that is present - a title copied into
`objective`, an empty assertion list, a null risk on an urgent case, a
precondition with no route to its state. Tests that need a gate-level failure
use one of those.

Offline and deterministic: `FakeProvider` only, no key, no network.
"""

import uuid
from collections import Counter
from typing import Any

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.config import Settings
from app.core.errors import TestSuiteQualityError
from app.llm.gemini import gemini_response_schema
from app.models.artifact import TestCaseVersion as SuiteVersionRow
from app.models.enums import ArtifactOrigin
from app.schemas.enums import BehaviorSupport, ExecutionStatus
from app.schemas.testing import QATestCase, TestSuite
from app.testgen.analysis import behaviour_coverage
from app.testgen.quality import check_quality
from app.testgen.schemas import GeneratedQATestCase, GeneratedTestSuite
from app.testgen.service import TestGenerationService
from tests.fakes import FakeProvider
from tests.test_testgen_domains import DOMAINS, fixed_seg, suite_for
from tests.testgen_fixtures import approve_flow, seed_project


def kinds(problems: Any) -> set[str]:
    return {problem.kind for problem in problems}


def service(provider: FakeProvider) -> TestGenerationService:
    return TestGenerationService(provider=provider, settings=Settings(_env_file=None))


def versions(session: Session, project_id: uuid.UUID) -> list[SuiteVersionRow]:
    return list(
        session.execute(
            sa.select(SuiteVersionRow).where(SuiteVersionRow.project_id == project_id)
        ).scalars()
    )


def seeded(db_session: Session, domain: str = "inventory") -> tuple[Any, Any, Any]:
    project_id, _document_id, segment_ids = seed_project(db_session, name=domain)

    def seg(n: int) -> str:
        return segment_ids[n - 1]

    flow = DOMAINS[domain](seg)
    approve_flow(db_session, project_id, flow, origin=ArtifactOrigin.HUMAN_EDITED)
    return project_id, flow, seg


def complete_case(**overrides: Any) -> dict[str, Any]:
    """One QA case carrying everything the generation gate requires."""
    payload: dict[str, Any] = {
        "test_id": "QA-001",
        "title": "signs in with valid credentials",
        "objective": "establishes that a valid sign-in reaches the inventory",
        "category": "positive",
        "screen_id": "records",
        "steps": [{"action": "Submit the form"}],
        "expected_result": "The records list is shown",
        "assertions": [
            {"assertion": "The records list is shown", "verification_method": "screen text"}
        ],
        "application_area": "record browsing",
        "test_level": "UI",
        "behavior_support": "explicit",
        "priority": "medium",
        "risk": None,
        "source_refs": [{"segment_id": fixed_seg(1), "confidence": "explicit"}],
    }
    payload.update(overrides)
    return payload


def one(**overrides: Any) -> TestSuite:
    """A one-case suite through the *permissive* contract, so it always parses."""
    return TestSuite.model_validate({"qa": [complete_case(**overrides)], "developer": []})


# --- 1. the failure, reproduced ---------------------------------------------------


def test_the_reported_failure_is_reproducible() -> None:
    """One of each kind per case, and no other kind."""
    flow = DOMAINS["inventory"](fixed_seg)
    payload = suite_for(flow, fixed_seg)
    for index, case in enumerate(payload["qa"], start=1):
        case["test_id"] = f"QA-{index:03d}"
        case.pop("behavior_support", None)
        case.pop("test_level", None)

    suite = TestSuite.model_validate(payload)
    found = Counter(problem.kind for problem in check_quality(suite, require_completeness=True))

    assert found["missing_behavior_support"] == len(suite.qa)
    assert found["thin_test_level"] == len(suite.qa)
    assert set(found) == {"missing_behavior_support", "thin_test_level"}


# --- 2. the fix, and the invariant that closes the class -------------------------


@pytest.mark.parametrize("field", ["behavior_support", "test_level", "application_area"])
def test_the_field_is_required_in_the_generation_schema(field: str) -> None:
    required = GeneratedTestSuite.model_json_schema()["$defs"]["GeneratedQATestCase"]["required"]

    assert field in required


@pytest.mark.parametrize("field", ["behavior_support", "test_level", "application_area"])
def test_the_requirement_survives_the_real_converter(field: str) -> None:
    """`gemini_response_schema` strips keywords; `required` has to arrive."""
    emitted = gemini_response_schema(GeneratedTestSuite)

    def find(node: Any, name: str) -> list[str] | None:
        if isinstance(node, dict):
            if name in (node.get("required") or []):
                return list(node["required"])
            for value in node.values():
                found = find(value, name)
                if found:
                    return found
        elif isinstance(node, list):
            for value in node:
                found = find(value, name)
                if found:
                    return found
        return None

    required = find(emitted, field)
    assert required is not None, field
    # Every earlier fix is in the same array and must stay.
    assert {"objective", "assertions", "source_refs", "risk"} <= set(required)


@pytest.mark.parametrize("field", ["behavior_support", "test_level", "application_area"])
def test_omitting_the_field_is_refused_at_the_provider_boundary(field: str) -> None:
    payload = complete_case()
    payload.pop(field)

    with pytest.raises(ValueError) as refused:
        GeneratedQATestCase.model_validate(payload)

    missing = {error["loc"] for error in refused.value.errors() if error["type"] == "missing"}
    assert (field,) in missing


def test_every_field_the_gate_blocks_on_is_required_in_the_schema() -> None:
    """The invariant, derived rather than listed - and the reason this is the last.

    Five real runs have failed on one field at a time because the blocking set
    and the schema's `required` array were maintained separately. This asks the
    gate itself: remove each field a QA case may omit, and if generation then
    *blocks*, the generation schema must require it.

    A future field that blocks at generation while declared optional fails here
    on the day it is added, which is the only thing that stops the sequence.
    """
    generation_required = set(
        GeneratedTestSuite.model_json_schema()["$defs"]["GeneratedQATestCase"]["required"]
    )
    stored_required = set(QATestCase.model_json_schema().get("required", []))
    omissible = [name for name in QATestCase.model_fields if name not in stored_required]
    assert omissible, "the stored contract must still allow omissions"

    blocking_but_optional: list[str] = []
    for field in omissible:
        payload = complete_case()
        if field not in payload:
            continue
        payload.pop(field)
        # The *permissive* contract, so the suite parses and the gate is what
        # answers - which is the question being asked.
        suite = TestSuite.model_validate({"qa": [payload], "developer": []})
        blocks = bool(check_quality(suite, require_completeness=True))
        if blocks and field not in generation_required:
            blocking_but_optional.append(field)

    assert blocking_but_optional == [], (
        f"these fields block generation but a decoder may omit them: {blocking_but_optional}"
    )


def test_the_stored_contract_stays_permissive() -> None:
    """Historical compatibility: a stored case may omit all three."""
    payload = complete_case()
    for field in ("behavior_support", "test_level", "application_area"):
        payload.pop(field)

    stored = QATestCase.model_validate(payload)

    assert stored.behavior_support is None
    assert stored.test_level is None
    assert stored.application_area is None


# --- 3. behaviour support: four classes, and `explicit` must be earned ----------


@pytest.mark.parametrize("state", list(BehaviorSupport))
def test_each_classification_round_trips(state: BehaviorSupport) -> None:
    assert one(behavior_support=state.value).qa[0].behavior_support is state


def test_explicit_is_refused_when_the_evidence_is_only_an_inference() -> None:
    """The check that keeps the classification honest rather than declarative."""
    claiming = one(
        behavior_support="explicit",
        source_refs=[
            {
                "segment_id": fixed_seg(1),
                "confidence": "inferred",
                "inference_reason": "deduced from the surrounding steps",
            }
        ],
    )

    assert "unsupported_behavior_support" in kinds(check_quality(claiming))


def test_derived_is_the_honest_label_for_an_inferred_outcome() -> None:
    derived = one(
        behavior_support="derived",
        source_refs=[
            {
                "segment_id": fixed_seg(1),
                "confidence": "inferred",
                "inference_reason": "deduced from the surrounding steps",
            }
        ],
    )

    assert check_quality(derived, require_completeness=True) == []


def test_explicit_passes_when_a_cited_segment_states_the_outcome() -> None:
    assert check_quality(one(behavior_support="explicit"), require_completeness=True) == []


@pytest.mark.parametrize("state", ["exploratory", "clarification_required"])
def test_an_unknown_outcome_uses_the_unresolved_classes(state: str) -> None:
    """A genuinely unknown outcome is said so, not labelled `derived`.

    And such a case may assert nothing, which is the exemption those two
    classes carry - nothing has to be invented to fill the field.
    """
    unresolved = one(behavior_support=state, assertions=[])

    assert check_quality(unresolved, require_completeness=True) == []


# --- 4. test level: from the case's own scope, never hardcoded -------------------


@pytest.mark.parametrize("level", ["UI", "API", "integration", "system", "performance", "security"])
def test_any_justified_level_is_accepted(level: str) -> None:
    """Nothing pins the field to UI.

    A browser walkthrough is UI and the fixtures say so, but the contract takes
    whatever the case's scope justifies - so a future API-driven flow is not
    forced through a UI label.
    """
    assert check_quality(one(test_level=level), require_completeness=True) == []
    assert one(test_level=level).qa[0].test_level == level


def test_a_blank_level_is_refused() -> None:
    """`NonEmptyStr`, so whitespace is not a way to satisfy the requirement."""
    with pytest.raises(ValueError):
        GeneratedQATestCase.model_validate(complete_case(test_level="   "))


def test_nothing_defaults_the_level_or_the_classification() -> None:
    """No blanket post-processing: what the model sent is what is stored.

    A validator that filled these in would be fabricating the distinction the
    fields exist to record, so the gate reports and stops.
    """
    before = complete_case(test_level="API", behavior_support="derived")
    suite = TestSuite.model_validate({"qa": [dict(before)], "developer": []})

    check_quality(suite, require_completeness=True)

    assert suite.qa[0].test_level == "API"
    assert suite.qa[0].behavior_support is BehaviorSupport.DERIVED
    assert suite.qa[0].model_dump(mode="json")["test_level"] == "API"


# --- 5. through the service: repair, exhaustion, no persistence ------------------


def gate_failing(flow: Any, seg: Any) -> dict[str, Any]:
    """Parseable, and refused by the gate - by value, since omission cannot be.

    The title copied into `objective` is `thin_objective`, which blocks.
    """
    payload = suite_for(flow, seg)
    for case in payload["qa"]:
        case["objective"] = case["title"]
    return payload


def test_a_repair_that_classifies_correctly_is_accepted(db_session: Session) -> None:
    project_id, flow, seg = seeded(db_session)
    provider = FakeProvider(gate_failing(flow, seg), suite_for(flow, seg))

    response = service(provider).generate(db_session, project_id=project_id)

    assert len(provider.calls) == 2, "exactly one repair"
    assert response.status == "succeeded"
    stored = TestSuite.model_validate(versions(db_session, project_id)[0].artifact)
    for case in stored.qa:
        assert case.behavior_support is not None
        assert case.test_level and case.application_area


def test_the_repair_receives_the_per_case_problem(db_session: Session) -> None:
    project_id, flow, seg = seeded(db_session)
    provider = FakeProvider(gate_failing(flow, seg), suite_for(flow, seg))

    service(provider).generate(db_session, project_id=project_id)

    repair = provider.calls[1].prompt
    assert "qa[0].objective" in repair, "the offending path"
    # The standing invariants still name all three fields.
    for field in ("`behavior_support`", "`test_level`", "`application_area`"):
        assert field in repair, field
    assert "SOURCE SEGMENTS" in repair, "and the catalogue"


def test_repair_exhaustion_persists_nothing(db_session: Session) -> None:
    project_id, flow, seg = seeded(db_session)
    provider = FakeProvider(gate_failing(flow, seg), gate_failing(flow, seg))

    with pytest.raises(TestSuiteQualityError) as refused:
        service(provider).generate(db_session, project_id=project_id)

    assert len(provider.calls) == 2, "the ceiling is unchanged"
    assert "thin_objective" in str(refused.value.details)
    assert refused.value.details["affected_test_ids"]
    assert versions(db_session, project_id) == []


# --- 6. every domain, and every earlier protection -------------------------------


@pytest.mark.parametrize("domain", sorted(DOMAINS))
def test_a_clean_suite_still_generates_in_every_domain(db_session: Session, domain: str) -> None:
    """Seven application types, one contract, every earlier fix checked."""
    project_id, flow, seg = seeded(db_session, domain)
    provider = FakeProvider(suite_for(flow, seg))

    response = service(provider).generate(db_session, project_id=project_id)

    assert len(provider.calls) == 1, domain
    assert response.status == "succeeded", domain
    assert response.traceability.ok is True, domain
    assert response.quality_warnings == [], domain

    stored = TestSuite.model_validate(versions(db_session, project_id)[0].artifact)
    citable = flow.referenced_segment_ids()
    for case in stored.qa:
        assert case.behavior_support is not None, domain
        assert case.test_level and case.application_area, domain
        assert case.objective and case.objective != case.title, domain
        assert case.assertions and all(
            assertion.verification_method for assertion in case.assertions
        ), domain
        assert case.source_refs, domain
        assert all(ref.segment_id in citable for ref in case.source_refs), domain
        assert case.status is ExecutionStatus.NOT_RUN, domain
        if case.priority.value in ("critical", "high"):
            assert case.risk is not None, domain
    for unit in stored.developer:
        assert unit.grounding.value == "discovery_required", domain


@pytest.mark.parametrize("domain", ["content_marketing", "learning_portal", "task_board"])
def test_a_structural_only_flow_gains_no_invented_requirement(domain: str) -> None:
    """Requiring a classification must not turn a fact into a constraint."""
    flow = DOMAINS[domain](fixed_seg)
    positive_only = TestSuite.model_validate(suite_for(flow, fixed_seg, probe=False))

    report = behaviour_coverage(positive_only, flow)

    assert report.ok is True, domain
    assert report.unprobed == (), domain
    assert check_quality(positive_only, require_completeness=True) == [], domain


@pytest.mark.parametrize("domain", sorted(DOMAINS))
def test_a_genuine_constraint_is_still_reported(db_session: Session, domain: str) -> None:
    """And the probe requirement is still earned where the flow declares one."""
    flow = DOMAINS[domain](fixed_seg)
    positive_only = TestSuite.model_validate(suite_for(flow, fixed_seg, probe=False))
    report = behaviour_coverage(positive_only, flow)

    declares_constraints = any(b.probeable for b in report.behaviours)
    assert report.ok is not declares_constraints or not report.behaviours, domain


def test_the_precondition_corrections_still_hold() -> None:
    """The previous round's two fixes, re-checked from here."""
    from app.testgen.quality import state_dependency

    # A capitalised product name is not a state.
    assert (
        state_dependency("A Jewellers Block article is published", supplies_a_value=False) is None
    )
    # A real state still is.
    assert state_dependency("An archived record exists", supplies_a_value=False) is not None


def test_the_stored_artifact_is_still_readable_and_approvable() -> None:
    import json
    from pathlib import Path

    fixtures = Path(__file__).resolve().parent / "fixtures" / "phase2_reported_suite"
    stored = TestSuite.model_validate(
        json.loads((fixtures / "suite.json").read_text(encoding="utf-8"))
    )

    assert len(stored.qa) == 15
    assert check_quality(stored) == [], "still approvable"
