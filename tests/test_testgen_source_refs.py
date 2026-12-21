"""The traceability failure of the first real acceptance run, and its cause.

A Gemini run against the authentication/account-dashboard project returned
**fifteen QA cases with no `source_refs` at all**, and the gate refused the
suite:

    code                  traceability_error      claim_count          17
    problem_count         15 x missing_refs       claims_with_refs      2
    allowed_segment_count 20                      cited_segment_count   2
    claim_coverage        0.1176

The asymmetry is the clue. 17 claims is 15 QA cases plus 2 developer cases,
and the two that *did* cite were the developer ones - so this was not a model
that had forgotten citations existed.

**The cause was the schema, not the prompt.** `QATestCase.source_refs` is
declared through `SourceRefs`, which carries `default_factory=list`, so the
field never appeared in the JSON schema's `required` array - and
schema-constrained decoding is free to omit what is not required. The prompt
was not at fault and says so three times: traceability rule 1, the task line,
and the repair instruction ("Every QA and developer case still needs at least
one entry in `source_refs`"), which also resends the whole catalogue. The
instruction was there; the shape the decoder was held to did not ask for the
field. The one repair the run could afford was spent against the same
permissive schema, so the second attempt omitted them again.

This is the second time this exact mechanism has bitten: `GeneratedTestSuite`
exists because a run returned no `developer` key at all, for the same reason,
and its docstring describes the defect precisely. The fix is the one that
module already established - re-declare the field in the generation-only
contract so it enters `required`.

**What is deliberately *not* done**, and the reasoning matters more than the
change:

* **No `min_length=1`.** That was the first attempt and it is the wrong lever:
  it makes `"source_refs": []` a *parse* error, and the provider seam's
  `LLMError` names no case and carries no catalogue. Letting an empty list
  parse keeps the far better diagnostic one step later - `missing_refs` per
  case, with the path - and `TraceabilityError` is repairable, so the repair
  goes out with the exact cases and the full catalogue.
* **No deriving case refs from step or assertion refs.** `QATestStep` and
  `CaseAssertion` carry no `source_refs` at all, so there is nothing in the
  existing contract to derive from; inventing component-level evidence would
  be a schema expansion, not the smallest fix.
* **No change to the validator, the catalogue, the repair ceiling or the
  prompt.** All four were correct.

Offline and deterministic: `FakeProvider` only, no key, no network.
"""

import json
import uuid
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.config import Settings
from app.core.errors import AppError
from app.models.artifact import TestCaseVersion as SuiteVersionRow
from app.models.enums import ArtifactOrigin
from app.schemas.enums import ExecutionStatus
from app.schemas.testing import CaseAssertion, QATestStep, TestSuite
from app.testgen.analysis import behaviour_coverage
from app.testgen.quality import check_quality
from app.testgen.schemas import (
    GeneratedQATestCase,
    GeneratedTestSuite,
    GeneratedUnitTestCase,
)
from app.testgen.service import TestGenerationService
from app.testgen.traceability import Origin, check_traceability
from tests.fakes import FakeProvider
from tests.test_testgen_domains import DOMAINS, explicit, fixed_seg, suite_for
from tests.testgen_fixtures import approve_flow, seed_project

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "phase2_reported_suite"


def kinds(problems: Any) -> set[str]:
    return {problem.kind for problem in problems}


def allowed(seg: Any = fixed_seg) -> set[str]:
    return {seg(n) for n in range(1, 6)}


# --- 1. the defect, at the layer it lived in ------------------------------------


def test_the_generation_schema_requires_source_refs_on_every_case() -> None:
    """The fix, stated where the failure was: the `required` array.

    `required` is what reaches a constrained decoder -
    `app.llm.gemini.gemini_response_schema` keeps it - so this is the property
    that makes omission impossible rather than merely forbidden.
    """
    defs = GeneratedTestSuite.model_json_schema()["$defs"]

    assert "source_refs" in defs["GeneratedQATestCase"]["required"]
    assert "source_refs" in defs["GeneratedUnitTestCase"]["required"]


def test_the_stored_contract_stays_permissive() -> None:
    """The other half: nothing about what is *accepted* changed.

    A human-edited suite may legitimately hold a case the source does not
    state - `check_traceability` exempts a human origin from `missing_refs` for
    exactly that reason - so `QATestCase` keeps its default and every stored
    artifact still reads.
    """
    from app.schemas.testing import QATestCase

    assert "source_refs" not in QATestCase.model_json_schema().get("required", [])
    bare = QATestCase.model_validate(
        {
            "test_id": "QA-1",
            "title": "a reviewer's own case",
            "category": "positive",
            "screen_id": "signin",
            "steps": [{"action": "do it"}],
            "expected_result": "it happens",
            "priority": "medium",
        }
    )
    assert bare.source_refs == []


def test_a_case_omitting_source_refs_is_refused_at_the_provider_boundary() -> None:
    """The exact shape the real run returned, now impossible to parse."""
    payload = {
        "test_id": "QA-001",
        "title": "signs in",
        "objective": "establishes that a valid sign-in reaches the dashboard",
        "assertions": [
            {
                "assertion": "The dashboard is shown",
                "verification_method": "screen text",
            }
        ],
        "category": "positive",
        "screen_id": "signin",
        "steps": [{"action": "Submit the form"}],
        "expected_result": "The dashboard is shown",
        "priority": "medium",
    }

    with pytest.raises(ValueError) as refused:
        GeneratedQATestCase.model_validate(payload)

    missing = {error["loc"] for error in refused.value.errors() if error["type"] == "missing"}
    assert ("source_refs",) in missing


def test_an_empty_list_parses_so_the_gate_can_diagnose_it() -> None:
    """Deliberate, and the reason `min_length` is absent.

    The traceability gate names the case and its path and is repairable; a
    parse error at the seam says only that the output did not validate. The
    better diagnosis is worth more than catching it one step earlier.
    """
    case = GeneratedQATestCase.model_validate(
        {
            "test_id": "QA-001",
            "title": "signs in",
            "category": "positive",
            "screen_id": "signin",
            "steps": [{"action": "Submit the form"}],
            "expected_result": "The dashboard is shown",
            "objective": "establishes that a valid sign-in reaches the dashboard",
            "assertions": [
                {
                    "assertion": "The dashboard is shown",
                    "verification_method": "screen text",
                }
            ],
            "priority": "medium",
            # Required-and-nullable: the key is always present.
            "risk": None,
            "application_area": "authentication",
            "test_level": "UI",
            "behavior_support": "explicit",
            "source_refs": [],
        }
    )
    assert case.source_refs == []

    suite = TestSuite.model_validate(
        {
            "qa": [case.model_dump(mode="json")],
            "developer": [],
        }
    )
    report = check_traceability(suite, allowed(), origin=Origin.AI_GENERATED)

    assert report.ok is False
    assert [problem.kind.value for problem in report.problems] == ["missing_refs"]
    assert report.problems[0].path == "qa[0]"


def test_valid_references_survive_parsing_and_normalisation() -> None:
    """The positive half: what the model sends is what the artifact keeps."""
    case = GeneratedQATestCase.model_validate(
        {
            "test_id": "QA-001",
            "title": "signs in",
            "category": "positive",
            "screen_id": "signin",
            "steps": [{"action": "Submit the form"}],
            "expected_result": "The dashboard is shown",
            "objective": "establishes that a valid sign-in reaches the dashboard",
            "assertions": [
                {
                    "assertion": "The dashboard is shown",
                    "verification_method": "screen text",
                }
            ],
            "priority": "medium",
            # Required-and-nullable: the key is always present.
            "risk": None,
            "application_area": "authentication",
            "test_level": "UI",
            "behavior_support": "explicit",
            "source_refs": [
                {"segment_id": fixed_seg(2), "confidence": "explicit"},
                {
                    "segment_id": fixed_seg(3),
                    "confidence": "inferred",
                    "inference_reason": "the capture shows the redirect",
                },
            ],
        }
    )

    assert [ref.segment_id for ref in case.source_refs] == [fixed_seg(2), fixed_seg(3)]
    assert case.source_refs[0].confidence.value == "explicit"
    assert case.source_refs[1].inference_reason == "the capture shows the redirect"
    # And a round trip through the stored contract keeps both.
    stored = TestSuite.model_validate({"qa": [case.model_dump(mode="json")], "developer": []})
    assert [r.segment_id for r in stored.qa[0].source_refs] == [
        fixed_seg(2),
        fixed_seg(3),
    ]


def test_no_component_carries_its_own_references_to_derive_from() -> None:
    """Why the brief's "derive from steps or assertions" option was not taken.

    Neither a step nor an assertion has a `source_refs` field, so there is
    nothing in the existing contract to derive a case-level set *from*. Adding
    one would be a schema expansion rather than the smallest correction, so it
    is reported instead of built - and this test is what would notice if a
    component ever gained one.
    """
    assert "source_refs" not in QATestStep.model_fields
    assert "source_refs" not in CaseAssertion.model_fields


# --- 2. references must be correct, not merely present --------------------------


@pytest.mark.parametrize("domain", sorted(DOMAINS))
def test_every_generated_case_cites_the_catalogue_and_nothing_else(
    domain: str,
) -> None:
    """Presence *and* resolvability, across all seven applications."""
    flow = DOMAINS[domain](fixed_seg)
    suite = TestSuite.model_validate(suite_for(flow, fixed_seg))

    citable = flow.referenced_segment_ids()
    for case in (*suite.qa, *suite.developer):
        assert case.source_refs, f"{domain}/{case.test_id} cites nothing"
        for ref in case.source_refs:
            assert ref.segment_id in citable, f"{domain}/{case.test_id}"

    assert check_traceability(suite, allowed(), origin=Origin.AI_GENERATED).ok is True


@pytest.mark.parametrize("domain", sorted(DOMAINS))
def test_a_foreign_segment_is_refused_in_every_domain(domain: str) -> None:
    """A resolvable-looking id the catalogue never listed is still refused."""
    flow = DOMAINS[domain](fixed_seg)
    payload = suite_for(flow, fixed_seg)
    payload["qa"][0]["source_refs"] = [{"segment_id": "seg_ffffff_0001", "confidence": "explicit"}]

    report = check_traceability(
        TestSuite.model_validate(payload), allowed(), origin=Origin.AI_GENERATED
    )

    assert report.ok is False, domain
    assert "unknown_segment" in {p.kind.value for p in report.problems}


def test_a_malformed_identifier_is_refused() -> None:
    """Not every rejection is "unknown": a non-canonical id is broken data."""
    flow = DOMAINS["authentication"](fixed_seg)
    payload = suite_for(flow, fixed_seg)
    payload["qa"][0]["source_refs"] = [{"segment_id": "not-a-segment", "confidence": "explicit"}]

    report = check_traceability(
        TestSuite.model_validate(payload), allowed(), origin=Origin.AI_GENERATED
    )

    assert "malformed_segment_id" in {p.kind.value for p in report.problems}


def test_a_probe_must_cite_the_constraint_it_claims_to_test() -> None:
    """Relevance, where it is decidable: citing *something* is not coverage.

    A negative case citing an unrelated segment resolves perfectly and still
    leaves the constraint unprobed, which is the distinction the brief asks
    for - valid references are not automatically relevant ones.
    """
    flow = DOMAINS["authentication"](fixed_seg)
    payload = suite_for(flow, fixed_seg, probe=False)
    before = {
        b.behaviour_id for b in behaviour_coverage(TestSuite.model_validate(payload), flow).unprobed
    }
    assert before, "the fixture must start with something unprobed"
    target = min(before)

    # A real `negative` case, resolvable, citing a segment that belongs to a
    # different part of the flow from the constraint it is supposed to probe.
    payload["qa"].append(
        {
            **payload["qa"][0],
            "test_id": "QA-STRAY-001",
            "category": "negative",
            "source_refs": [explicit(fixed_seg, 3)],
        }
    )
    suite = TestSuite.model_validate(payload)

    assert check_traceability(suite, allowed(), origin=Origin.AI_GENERATED).ok is True
    after = {b.behaviour_id for b in behaviour_coverage(suite, flow).unprobed}
    assert target in after, "a stray citation must not close a constraint"


def test_an_unsupported_expected_outcome_is_still_reported() -> None:
    """A case may not claim the source states an outcome it only inferred."""
    flow = DOMAINS["authentication"](fixed_seg)
    payload = suite_for(flow, fixed_seg)
    payload["qa"][0]["behavior_support"] = "explicit"
    payload["qa"][0]["source_refs"] = [
        {
            "segment_id": fixed_seg(1),
            "confidence": "inferred",
            "inference_reason": "deduced from the surrounding steps",
        }
    ]

    assert "unsupported_behavior_support" in kinds(check_quality(TestSuite.model_validate(payload)))


# --- 3. through the service: repair, and safe failure ---------------------------


def service(provider: FakeProvider, **overrides: object) -> TestGenerationService:
    return TestGenerationService(provider=provider, settings=Settings(_env_file=None, **overrides))


def versions(session: Session, project_id: uuid.UUID) -> list[SuiteVersionRow]:
    return list(
        session.execute(
            sa.select(SuiteVersionRow).where(SuiteVersionRow.project_id == project_id)
        ).scalars()
    )


def seeded_auth(db_session: Session) -> tuple[uuid.UUID, Any, Any]:
    project_id, _document_id, segment_ids = seed_project(db_session, name="auth")

    def seg(n: int) -> str:
        return segment_ids[n - 1]

    flow = DOMAINS["authentication"](seg)
    approve_flow(db_session, project_id, flow, origin=ArtifactOrigin.HUMAN_EDITED)
    return project_id, flow, seg


def stripped(flow: Any, seg: Any) -> dict[str, Any]:
    """The real run's shape: every QA case with an empty `source_refs`."""
    payload = suite_for(flow, seg)
    for case in payload["qa"]:
        case["source_refs"] = []
    return payload


def test_a_repair_that_supplies_the_references_is_accepted(
    db_session: Session,
) -> None:
    """The run that failed, replayed with a repair that does its job."""
    project_id, flow, seg = seeded_auth(db_session)
    provider = FakeProvider(stripped(flow, seg), suite_for(flow, seg))

    response = service(provider).generate(db_session, project_id=project_id)

    assert len(provider.calls) == 2, "exactly one repair"
    assert response.status == "succeeded"
    assert response.traceability.ok is True
    stored = TestSuite.model_validate(versions(db_session, project_id)[0].artifact)
    assert all(case.source_refs for case in stored.qa)


def test_the_repair_prompt_names_the_cases_and_resends_the_catalogue(
    db_session: Session,
) -> None:
    """The feedback the brief asks for, which the existing path already gave.

    This is asserted rather than assumed because it is the reason `min_length`
    was left off: the diagnosis has to survive to the repair call.
    """
    project_id, flow, seg = seeded_auth(db_session)
    provider = FakeProvider(stripped(flow, seg), suite_for(flow, seg))

    service(provider).generate(db_session, project_id=project_id)

    repair = provider.calls[1].prompt
    assert "qa[0]" in repair, "the exact case"
    assert "source_refs" in repair
    assert "SOURCE SEGMENTS" in repair, "and the permitted catalogue, resent"
    assert seg(1) in repair


def test_a_repair_that_still_omits_them_persists_nothing(
    db_session: Session,
) -> None:
    """Safe failure, inside the existing ceiling: no suite, no version."""
    project_id, flow, seg = seeded_auth(db_session)
    provider = FakeProvider(stripped(flow, seg), stripped(flow, seg))

    with pytest.raises(AppError) as refused:
        service(provider).generate(db_session, project_id=project_id)

    assert len(provider.calls) == 2, "bounded: it did not keep trying"
    assert refused.value.details["problem_count"] >= 1
    assert "missing_refs" in str(refused.value.details)
    assert versions(db_session, project_id) == []


def test_a_foreign_citation_is_refused_through_the_service(
    db_session: Session,
) -> None:
    """Never accept an id outside the approved flow's own catalogue."""
    project_id, flow, seg = seeded_auth(db_session)

    def foreign() -> dict[str, Any]:
        payload = suite_for(flow, seg)
        payload["qa"][0]["source_refs"] = [
            {"segment_id": "seg_ffffff_0009", "confidence": "explicit"}
        ]
        return payload

    provider = FakeProvider(foreign(), foreign())
    # `testgen_source_ref_enum_max=0` keeps the POST-GENERATION validator as the
    # gate under test. Since `app.testgen.references`, a small catalogue is also
    # sent to the provider as an `enum`, which refuses a foreign ID one layer
    # earlier - a better guard, and covered by
    # `tests/test_testgen_reference_contract.py`. This test is about the
    # validator, so it pins the configuration in which the validator is what
    # answers.
    with pytest.raises(AppError) as refused:
        service(provider, testgen_source_ref_enum_max=0).generate(db_session, project_id=project_id)

    assert "unknown_segment" in str(refused.value.details)
    assert versions(db_session, project_id) == []


@pytest.mark.parametrize("domain", sorted(DOMAINS))
def test_generation_succeeds_with_references_in_every_domain(
    db_session: Session, domain: str
) -> None:
    """The acceptance shape, per application: one call, cited, pinned."""
    project_id, _document_id, segment_ids = seed_project(db_session, name=domain)

    def seg(n: int) -> str:
        return segment_ids[n - 1]

    flow = DOMAINS[domain](seg)
    approve_flow(db_session, project_id, flow, origin=ArtifactOrigin.HUMAN_EDITED)
    provider = FakeProvider(suite_for(flow, seg))

    response = service(provider).generate(db_session, project_id=project_id)

    assert len(provider.calls) == 1, domain
    assert response.status == "succeeded", domain
    assert response.traceability.ok is True, domain
    assert response.traceability.cited_segment_ids, domain
    stored = TestSuite.model_validate(versions(db_session, project_id)[0].artifact)
    citable = flow.referenced_segment_ids()
    for case in stored.qa:
        assert case.source_refs, f"{domain}/{case.test_id}"
        assert all(ref.segment_id in citable for ref in case.source_refs)


# --- 4. nothing else moved -------------------------------------------------------


def test_the_stored_artifact_still_reads_and_is_still_approvable() -> None:
    """A real suite stored long before this change is untouched by it."""
    stored = TestSuite.model_validate(
        json.loads((FIXTURES / "suite.json").read_text(encoding="utf-8"))
    )

    assert len(stored.qa) == 15
    assert check_quality(stored) == [], "still approvable"
    # It cites, as it always did - the change narrowed generation, not storage.
    assert all(case.source_refs for case in stored.qa)


@pytest.mark.parametrize("domain", sorted(DOMAINS))
def test_the_other_guardrails_are_untouched_in_every_domain(domain: str) -> None:
    """The fields the previous rounds made mandatory still are."""
    flow = DOMAINS[domain](fixed_seg)
    payload = suite_for(flow, fixed_seg)
    suite = TestSuite.model_validate(payload)

    assert check_quality(suite, require_completeness=True) == [], domain
    for case in suite.qa:
        assert case.objective and case.application_area and case.test_level
        assert case.behavior_support is not None
        assert case.assertions
        assert case.status is ExecutionStatus.NOT_RUN
        if case.priority.value in ("critical", "high"):
            assert case.risk is not None
    for unit in suite.developer:
        assert unit.grounding.value == "discovery_required"


@pytest.mark.parametrize("domain", ["content_marketing", "learning_portal", "task_board"])
def test_a_structural_only_flow_gains_no_false_probe_requirement(
    domain: str,
) -> None:
    """Requiring citations must not have turned facts into constraints."""
    flow = DOMAINS[domain](fixed_seg)
    positive_only = TestSuite.model_validate(suite_for(flow, fixed_seg, probe=False))

    report = behaviour_coverage(positive_only, flow)

    assert report.ok is True, domain
    assert report.unprobed == (), domain


def test_the_generated_subclasses_are_still_the_stored_models() -> None:
    """Nothing downstream can tell the difference, which is what keeps it safe."""
    from app.schemas.testing import QATestCase, UnitTestCase

    assert issubclass(GeneratedQATestCase, QATestCase)
    assert issubclass(GeneratedUnitTestCase, UnitTestCase)
    assert issubclass(GeneratedTestSuite, TestSuite)
