"""The quality-gate failure that followed the `source_refs` fix, and its cause.

A Gemini run against the authentication/account-dashboard flow cleared
traceability - every case cited, which the previous fix is what achieved - and
was then refused by the quality gate:

    TestSuiteQualityError: generated test suite is not executable as written
        missing_assertions   15      (all fifteen QA cases)
        thin_objective       15      (all fifteen)
        thin_risk             5      (the five marked critical or high)

**The same mechanism, two fields over.** `objective` is declared
`NonEmptyStr | None = None` and `assertions` carries `default_factory=list`, so
neither reached the provider schema's `required` array and a constrained decoder
omitted both. The run before it, on a different flow, *had* filled `assertions`
- which is exactly what an optional field looks like: filled or not, depending
on the request. The prompt was not the cause and has asked for all three since
v19/v20.

The shape is reproduced here rather than asserted from the report, and it
yields precisely those three kinds in those proportions - see
`test_the_reported_failure_is_reproducible`.

**`risk` is deliberately handled differently**, and that asymmetry is the one
judgement in this fix. It is owed only by a case claiming `critical` or `high`,
and a JSON schema cannot say that here: `gemini_response_schema` emits no
conditional keywords, so the only schema-level choices are "required of every
case" or "optional". Requiring it everywhere would oblige a `low`-priority case
to carry an impact, likelihood and rationale it does not need - inviting the
fabricated justification the rule exists to prevent. So `risk` stays
conditional, enforced by `thin_fields` at generation, with the prompt and now
the repair instruction both naming the honest alternative: lower the priority.

Offline and deterministic: `FakeProvider` only, no key, no network.
"""

import uuid
from collections import Counter
from typing import Any

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.config import Settings
from app.core.errors import AppError, LLMError
from app.llm.gemini import gemini_response_schema
from app.models.artifact import TestCaseVersion as SuiteVersionRow
from app.models.enums import ArtifactOrigin
from app.schemas.testing import CaseAssertion, QATestCase, TestSuite
from app.testgen.quality import check_quality, review_warnings
from app.testgen.schemas import GeneratedQATestCase, GeneratedTestSuite
from app.testgen.semantics import missing_assertions, thin_fields
from app.testgen.service import TestGenerationService
from tests.fakes import FakeProvider
from tests.test_testgen_domains import DOMAINS, fixed_seg, suite_for
from tests.testgen_fixtures import approve_flow, seed_project

GOOD_RISK = {
    "impact": "sign-in gates every other screen in the flow",
    "likelihood": "medium",
    "rationale": "the approved flow states that both fields are required",
}


def kinds(problems: Any) -> set[str]:
    return {problem.kind for problem in problems}


def minimal_case(**overrides: Any) -> dict[str, Any]:
    """The smallest QA case the *stored* contract accepts."""
    payload: dict[str, Any] = {
        "test_id": "QA-001",
        "title": "signs in with valid credentials",
        "category": "positive",
        "screen_id": "signin",
        "steps": [{"action": "Submit the form"}],
        "expected_result": "The dashboard is shown",
        "priority": "medium",
        # Required-and-nullable in the generation contract: the key is always
        # present, and null is the right answer for a `medium` case.
        "risk": None,
        "source_refs": [{"segment_id": fixed_seg(1), "confidence": "explicit"}],
    }
    payload.update(overrides)
    return payload


def complete_case(**overrides: Any) -> dict[str, Any]:
    """Everything the generation gate requires, before any override is applied."""
    payload = minimal_case()
    payload.update(
        {
            "objective": "establishes that a valid sign-in reaches the dashboard",
            "assertions": [
                {
                    "assertion": "The dashboard is shown",
                    "verification_method": "screen text",
                }
            ],
            "application_area": "authentication",
            "test_level": "UI",
            "behavior_support": "explicit",
        }
    )
    payload.update(overrides)
    return payload


# --- 1. the failure, reproduced ---------------------------------------------------


def test_the_reported_failure_is_reproducible() -> None:
    """The three kinds, in their reported proportions, from the omitted fields.

    `thin_risk` lands on exactly the critical/high cases and the other two on
    every case - which is what makes the diagnosis a schema omission rather
    than something case-specific.
    """
    flow = DOMAINS["authentication"](fixed_seg)
    payload = suite_for(flow, fixed_seg)
    for index, case in enumerate(payload["qa"]):
        case.pop("objective", None)
        case.pop("assertions", None)
        case.pop("risk", None)
        if index < 5:
            case["priority"] = "critical" if index < 2 else "high"

    suite = TestSuite.model_validate(payload)
    found = Counter(problem.kind for problem in check_quality(suite, require_completeness=True))

    assert found["missing_assertions"] == len(suite.qa)
    assert found["thin_objective"] == len(suite.qa)
    assert found["thin_risk"] == 5, "only the cases claiming urgency"
    # And it had got past traceability, which is what the previous fix bought.
    assert all(case.source_refs for case in suite.qa)


# --- 2. the fix, at the layer it lives in ----------------------------------------


def test_the_generation_schema_requires_objective_and_assertions() -> None:
    """The `required` array is what reaches a constrained decoder."""
    required = GeneratedTestSuite.model_json_schema()["$defs"]["GeneratedQATestCase"]["required"]

    assert "objective" in required
    assert "assertions" in required
    assert "source_refs" in required, "and the previous fix still holds"


def test_the_requirement_survives_the_real_provider_converter() -> None:
    """Asserted against `gemini_response_schema`, not just the pydantic schema.

    That converter strips keywords deliberately - `minItems` among them - so
    the only way to know `required` arrives is to look at what it emits.
    """
    emitted = gemini_response_schema(GeneratedTestSuite)

    def find_required(node: Any, field: str) -> list[str] | None:
        if isinstance(node, dict):
            if field in (node.get("required") or []):
                return list(node["required"])
            for value in node.values():
                found = find_required(value, field)
                if found:
                    return found
        elif isinstance(node, list):
            for value in node:
                found = find_required(value, field)
                if found:
                    return found
        return None

    required = find_required(emitted, "objective")
    assert required is not None
    assert {"objective", "assertions", "source_refs"} <= set(required)
    # An assertion object must carry its verification method, so a case cannot
    # emit a bare string where a checkable claim belongs.
    assertion_required = find_required(emitted, "verification_method")
    assert assertion_required == ["assertion", "verification_method"]


@pytest.mark.parametrize("field", ["objective", "assertions"])
def test_omitting_the_field_is_refused_at_the_provider_boundary(field: str) -> None:
    """A decoder can no longer leave either out."""
    payload = complete_case()
    payload.pop(field)

    with pytest.raises(ValueError) as refused:
        GeneratedQATestCase.model_validate(payload)

    missing = {error["loc"] for error in refused.value.errors() if error["type"] == "missing"}
    assert (field,) in missing


def test_an_empty_assertion_list_parses_so_the_gate_can_name_the_case() -> None:
    """Deliberate, and the same reasoning as `source_refs`.

    No `min_length`: a minimum would make `"assertions": []` a parse error
    whose message names no case, while letting it parse hands it to
    `missing_assertions`, which reports the path per case and is repairable.
    """
    case = GeneratedQATestCase.model_validate(complete_case(assertions=[]))
    assert case.assertions == []

    suite = TestSuite.model_validate({"qa": [case.model_dump(mode="json")], "developer": []})
    problems = check_quality(suite, require_completeness=True)

    assert [problem.kind for problem in problems] == ["missing_assertions"]
    assert problems[0].path == "qa[0].assertions"


def test_the_stored_contract_stays_permissive_for_both_fields() -> None:
    """Historical compatibility: a stored case may still lack either."""
    stored = QATestCase.model_validate(minimal_case())

    assert stored.objective is None
    assert stored.assertions == []
    assert "objective" not in QATestCase.model_json_schema().get("required", [])


# --- 3. an assertion must be actionable, not a paragraph -------------------------


def test_an_assertion_carries_its_verification_method() -> None:
    """The structure is what separates a checkable claim from readable prose."""
    with pytest.raises(ValueError):
        CaseAssertion.model_validate({"assertion": "it works"})

    checkable = CaseAssertion.model_validate(
        {"assertion": "The dashboard is shown", "verification_method": "screen text"}
    )
    assert checkable.verification_method == "screen text"


def test_a_readable_expected_result_is_not_an_assertion() -> None:
    """The distinction the brief insists on, stated as a test.

    A case may have a perfectly good `expected_result` paragraph and still be
    unverifiable, because nothing says *how* the outcome is checked.
    """
    prose_only = TestSuite.model_validate(
        {
            "qa": [
                complete_case(
                    expected_result=(
                        "The user is signed in and the dashboard displays their "
                        "account details and recent projects."
                    ),
                    assertions=[],
                )
            ],
            "developer": [],
        }
    )

    assert prose_only.qa[0].expected_result
    assert missing_assertions(prose_only.qa[0])
    assert "missing_assertions" in kinds(check_quality(prose_only, require_completeness=True))


# --- 4. objective: present, and not the title again ------------------------------


def test_an_objective_repeating_the_title_is_still_caught() -> None:
    """The part a schema cannot express, so the deterministic check keeps it.

    `required` guarantees the field arrives; it cannot guarantee the field
    says anything, and copying the title is the cheapest way to satisfy a
    presence rule without adding information.
    """
    echoed = TestSuite.model_validate(
        {
            "qa": [complete_case(objective="signs in with valid credentials")],
            "developer": [],
        }
    )

    assert echoed.qa[0].objective == echoed.qa[0].title
    assert "thin_objective" in kinds(check_quality(echoed, require_completeness=True))
    # Case and spacing are not a way around it either.
    spaced = TestSuite.model_validate(
        {
            "qa": [complete_case(objective="  Signs In With Valid Credentials  ")],
            "developer": [],
        }
    )
    assert "thin_objective" in kinds(check_quality(spaced, require_completeness=True))


def test_a_real_objective_passes() -> None:
    clean = TestSuite.model_validate({"qa": [complete_case()], "developer": []})

    assert check_quality(clean, require_completeness=True) == []


# --- 5. exploratory: an unknown outcome needs no invented check ------------------


@pytest.mark.parametrize("marker", ["category", "behavior_support"])
def test_an_exploratory_case_may_assert_nothing(marker: str) -> None:
    """The escape hatch, reachable two ways, so nothing is invented.

    An outcome the evidence cannot establish is an open question. Saying so -
    in `category` or in `behavior_support` - is the honest form, and the
    assertion rule exempts it rather than forcing a check that only looks
    executable.
    """
    overrides: dict[str, Any] = {"assertions": []}
    if marker == "category":
        overrides["category"] = "exploratory"
    else:
        overrides["behavior_support"] = "exploratory"

    exploring = TestSuite.model_validate({"qa": [complete_case(**overrides)], "developer": []})

    assert not missing_assertions(exploring.qa[0])
    assert check_quality(exploring, require_completeness=True) == []


def test_a_clarification_required_case_may_also_assert_nothing() -> None:
    """Section 4's fourth class: a question a human must answer first."""
    unresolved = TestSuite.model_validate(
        {
            "qa": [complete_case(assertions=[], behavior_support="clarification_required")],
            "developer": [],
        }
    )

    assert check_quality(unresolved, require_completeness=True) == []


# --- 6. risk stays conditional -----------------------------------------------------


def test_risk_is_required_but_nullable_in_the_schema() -> None:
    """The third option, which is what this round found.

    Last round left `risk` optional, reasoning that the only alternative was
    requiring it of every case - which would oblige a `low`-priority case to
    carry a rationale it does not need, teaching a model to invent one. That
    reasoning was right about the danger and wrong about the options: a
    **required, nullable** field is the third choice. The key must be emitted,
    so a decoder cannot silently leave it out as it did for five urgent cases;
    `null` stays legal, so a modest case owes nothing.

    Whether `null` was an acceptable answer still depends on the priority the
    case chose, which no schema here can express - so `thin_fields` remains the
    judge of that.
    """
    required = GeneratedTestSuite.model_json_schema()["$defs"]["GeneratedQATestCase"]["required"]

    assert "risk" in required, "the key must be emitted"
    # And null is a legal value for it, which is what keeps medium/low free.
    risk_property = GeneratedTestSuite.model_json_schema()["$defs"]["GeneratedQATestCase"][
        "properties"
    ]["risk"]
    assert {"type": "null"} in risk_property["anyOf"]


@pytest.mark.parametrize("priority", ["critical", "high"])
def test_claimed_urgency_still_needs_grounded_risk(priority: str) -> None:
    unjustified = TestSuite.model_validate(
        {"qa": [complete_case(priority=priority)], "developer": []}
    )
    assert "thin_risk" in kinds(check_quality(unjustified, require_completeness=True))

    justified = TestSuite.model_validate(
        {"qa": [complete_case(priority=priority, risk=GOOD_RISK)], "developer": []}
    )
    assert check_quality(justified, require_completeness=True) == []


@pytest.mark.parametrize("priority", ["medium", "low"])
def test_a_modest_case_owes_no_risk_object(priority: str) -> None:
    """Which is the other half of keeping it conditional."""
    modest = TestSuite.model_validate({"qa": [complete_case(priority=priority)], "developer": []})

    assert "risk" not in {field for field, _ in thin_fields(modest.qa[0])}
    assert check_quality(modest, require_completeness=True) == []


def test_lowering_the_priority_is_an_accepted_way_out() -> None:
    """The alternative the prompt and the repair instruction both now name.

    A case that cannot ground its urgency marks itself `medium`; nothing
    requires it to produce a rationale instead.
    """
    lowered = TestSuite.model_validate({"qa": [complete_case(priority="medium")], "developer": []})

    assert check_quality(lowered, require_completeness=True) == []
    assert lowered.qa[0].risk is None


def test_a_half_filled_risk_object_is_refused() -> None:
    """So the rule cannot be cleared with an impact and no rationale."""
    for missing in ("impact", "likelihood", "rationale"):
        partial = {key: value for key, value in GOOD_RISK.items() if key != missing}
        with pytest.raises(ValueError):
            QATestCase.model_validate(complete_case(priority="high", risk=partial))


# --- 7. the repair instruction now names these fields ----------------------------


def test_the_repair_instruction_names_the_fields_it_asks_for() -> None:
    """The gap alongside the schema one: the invariant list omitted all three.

    The per-case problems were always supplied, so the model knew *which*
    cases were wrong; what the repair never said is that these fields are owed
    by every case - which is what that list is for.
    """
    from app.flow.prompt import FlowPromptContext
    from app.schemas.source import SourceSegment
    from app.testgen.prompt import (
        build_test_suite_prompt,
        build_test_suite_repair_prompt,
    )

    flow = DOMAINS["authentication"](fixed_seg)
    segments = [
        SourceSegment.model_validate(
            {
                "segment_id": fixed_seg(n),
                "text": f"evidence {n}",
                "source_type": "pdf",
                "ordinal": n,
            }
        )
        for n in range(1, 6)
    ]
    first = build_test_suite_prompt(FlowPromptContext(project_name="x"), flow, segments)
    repair = build_test_suite_repair_prompt(
        first, problems=["qa[0].assertions (QA-1): the case asserts nothing"]
    )

    instruction = repair.user[repair.user.index("CORRECT IT") :]
    for expected in (
        "`objective`",
        "`assertion`",
        "`verification_method`",
        "`risk`",
        "mark the case `medium` or `low` instead",
    ):
        assert expected in instruction, expected
    # And the per-case problem is still there, with its path.
    assert "qa[0].assertions" in repair.user


# --- 8. through the service: repair, exhaustion, and no persistence ---------------


def service(provider: FakeProvider) -> TestGenerationService:
    return TestGenerationService(provider=provider, settings=Settings(_env_file=None))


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


def gate_failing(flow: Any, seg: Any) -> dict[str, Any]:
    """Parseable, and refused by the quality gate.

    `objective` and `assertions` can no longer be used for this - both are
    required, so omitting them fails at the seam instead - so this empties the
    assertion list and drops `risk` from a case claiming urgency, which are the
    two findings the gate still owns.
    """
    payload = suite_for(flow, seg)
    for case in payload["qa"]:
        case["assertions"] = []
    payload["qa"][0]["priority"] = "critical"
    payload["qa"][0]["risk"] = None
    return payload


def test_a_repair_that_supplies_the_fields_is_accepted(db_session: Session) -> None:
    """The failed run, replayed with a repair that does its job."""
    project_id, flow, seg = seeded(db_session)
    provider = FakeProvider(gate_failing(flow, seg), suite_for(flow, seg))

    response = service(provider).generate(db_session, project_id=project_id)

    assert len(provider.calls) == 2, "exactly one repair"
    assert response.status == "succeeded"
    stored = TestSuite.model_validate(versions(db_session, project_id)[0].artifact)
    assert all(case.assertions for case in stored.qa)
    assert all(case.objective for case in stored.qa)


def test_the_repair_receives_the_per_case_problems(db_session: Session) -> None:
    """Precise feedback, which is what makes one repair round worth buying."""
    project_id, flow, seg = seeded(db_session)
    provider = FakeProvider(gate_failing(flow, seg), suite_for(flow, seg))

    service(provider).generate(db_session, project_id=project_id)

    repair = provider.calls[1].prompt
    assert "qa[0].assertions" in repair
    assert "qa[0].risk" in repair
    assert "SOURCE SEGMENTS" in repair, "and the catalogue, resent"


def test_repair_exhaustion_persists_nothing(db_session: Session) -> None:
    """Safe failure inside the existing ceiling: no suite, no version."""
    project_id, flow, seg = seeded(db_session)
    provider = FakeProvider(gate_failing(flow, seg), gate_failing(flow, seg))

    with pytest.raises(AppError) as refused:
        service(provider).generate(db_session, project_id=project_id)

    assert len(provider.calls) == 2, "bounded: it did not keep trying"
    details = str(refused.value.details)
    assert "missing_assertions" in details
    assert "thin_risk" in details
    assert versions(db_session, project_id) == []


def test_an_omitted_required_field_fails_at_the_seam_and_persists_nothing(
    db_session: Session,
) -> None:
    """The other failure mode the schema fix introduces, and it is still safe.

    Omitting `objective` is now a parse error rather than a quality finding.
    That is the intended consequence - a decoder constrained to this schema
    cannot do it - and the run still ends with nothing written.
    """
    project_id, flow, seg = seeded(db_session)

    def omitting() -> dict[str, Any]:
        payload = suite_for(flow, seg)
        for case in payload["qa"]:
            case.pop("objective")
        return payload

    provider = FakeProvider(omitting(), omitting())
    with pytest.raises(LLMError):
        service(provider).generate(db_session, project_id=project_id)

    assert versions(db_session, project_id) == []


@pytest.mark.parametrize("domain", sorted(DOMAINS))
def test_a_complete_suite_still_generates_in_every_domain(db_session: Session, domain: str) -> None:
    """No warning became a gate, and no domain regressed.

    One provider call, no repair, a stored version - across all seven
    application types, with the two newly required fields supplied.
    """
    project_id, flow, seg = seeded(db_session, domain)
    provider = FakeProvider(suite_for(flow, seg))

    response = service(provider).generate(db_session, project_id=project_id)

    assert len(provider.calls) == 1, domain
    assert response.status == "succeeded", domain
    assert response.traceability.ok is True, domain
    assert response.quality_warnings == [], domain
    stored = TestSuite.model_validate(versions(db_session, project_id)[0].artifact)
    for case in stored.qa:
        assert case.objective and case.assertions and case.source_refs
        assert case.objective != case.title


# --- 9. nothing else moved --------------------------------------------------------


def test_the_stored_artifact_is_still_readable_and_approvable() -> None:
    """A real suite stored before any of this is untouched by it."""
    import json
    from pathlib import Path

    fixtures = Path(__file__).resolve().parent / "fixtures" / "phase2_reported_suite"
    stored = TestSuite.model_validate(
        json.loads((fixtures / "suite.json").read_text(encoding="utf-8"))
    )

    assert len(stored.qa) == 15
    assert check_quality(stored) == [], "still approvable"
    # It attracts the findings a reviewer should see, and blocks on none.
    assert {"thin_objective", "missing_assertions"} <= kinds(review_warnings(stored))


def test_the_generated_case_is_still_the_stored_model() -> None:
    assert issubclass(GeneratedQATestCase, QATestCase)
    assert issubclass(GeneratedTestSuite, TestSuite)
