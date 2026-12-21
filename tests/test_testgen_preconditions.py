"""Reproducible preconditions: two false positives, and the rule still strict.

A real run was refused with `unreproducible_precondition` on one case, for
depending on a `"Block article"` state. **There is no such state.** The
project's evidence names an insurance product whose title contains a
capitalised "Block" - a jewellers' block policy - and a case about that
product's article matched `block(?:ed)?` in `_STATE_QUALIFIER` on the proper
noun. The gate then asked for a fixture that would establish a state the
application does not have.

That matters more than a wrong message. There was no honest way to satisfy it:
the only "corrections" available were to invent a blocked-article feature, or
to drop a legitimate, evidence-grounded test. A validator that cannot be
satisfied honestly is worse than one that stays quiet, so the fix belongs in
the check.

**Inspecting it turned up a second false positive**, and that one is the
general case. The rule read the preconditions and the data a step types, but
never a step's **action** - so a case whose own ordered steps build the state
it needs ("create a record", "archive that record", "open the archived
record") was rejected too, although a tester following it reaches the state
with no fixture at all.

**Neither fix loosens the rule**, which is what most of this module is about:

* only a *capitalised, uninflected* stem is treated as a name. `blocked`,
  `Blocked` and lowercase `block` all still match, so a state cannot hide
  behind a capital letter.
* a step action is read with `_SETUP_ACTIONS`, the **verb** subset, not the
  full mechanism vocabulary. "Call the admin API with a revoked token"
  exercises the API and establishes nothing, and it is still refused. `archive`
  is deliberately absent from those verbs: "push a commit to an archived
  repository" matched it on the qualifier.

The generation and repair instructions were **not** at fault and are unchanged.
Rule 21 already says to write the mechanism rather than the state, to use only
what the segments support, to claim no fixture or admin screen the source does
not establish, and to mark the case `inferred` where the state is stated but no
route to it is - and the repair instruction carries a correction specific to
this problem kind. Both are asserted below so a later edit cannot quietly drop
them.

Offline and deterministic: `FakeProvider` only, no key, no network.
"""

import uuid
from typing import Any

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.config import Settings
from app.core.errors import TestSuiteQualityError
from app.models.artifact import TestCaseVersion as SuiteVersionRow
from app.models.enums import ArtifactOrigin
from app.schemas.enums import ExecutionStatus
from app.schemas.testing import TestSuite
from app.testgen.analysis import behaviour_coverage
from app.testgen.quality import check_quality, state_dependency
from app.testgen.service import TestGenerationService
from tests.fakes import FakeProvider
from tests.test_testgen_domains import DOMAINS, fixed_seg, suite_for
from tests.testgen_fixtures import approve_flow, seed_project

KIND = "unreproducible_precondition"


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


def suite_with(
    flow: Any,
    seg: Any,
    *,
    preconditions: list[str],
    actions: list[str],
    test_data: str | None = None,
) -> dict[str, Any]:
    """A clean suite whose first case carries the precondition under test."""
    payload = suite_for(flow, seg)
    case = payload["qa"][0]
    case["preconditions"] = preconditions
    case["steps"] = [
        {"action": action, **({"test_data": test_data} if test_data and not index else {})}
        for index, action in enumerate(actions)
    ]
    return payload


def flagged(payload: dict[str, Any]) -> bool:
    suite = TestSuite.model_validate(payload)
    return KIND in {problem.kind for problem in check_quality(suite, require_completeness=True)}


# --- 1. the reported false positive ----------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "A Jewellers Block article is published",
        "The Jewellers Block Insurance article is listed on the Resources page",
        "The Jewellers Block Insurance product page is reachable",
        "The Block Insurance policy is shown under Products for business",
    ],
)
def test_a_capitalised_product_name_is_not_a_state(text: str) -> None:
    """The failure, as the shape that caused it.

    "Block" here is part of a product title the source names. There is no
    blocked-article feature anywhere in that flow, so no fixture could exist
    and none should have been demanded.
    """
    assert state_dependency(text, supplies_a_value=False) is None


@pytest.mark.parametrize(
    "text",
    [
        "A blocked user account exists",
        "A Blocked user account exists",
        "a block account exists",
        "A locked account is required",
        "A Locked account is required",
        "A suspended subscription exists",
        "A banned member tries to post",
        "An archived article exists",
        "The article is unpublished",
        "An expired token is presented",
    ],
)
def test_a_genuine_state_is_still_found(text: str) -> None:
    """The half that must not loosen.

    The exemption is capitalisation **plus** an uninflected stem. `Blocked`
    carries the inflection and `block` carries no capital, so each still
    matches - a state cannot escape by being written with a capital letter.
    """
    assert state_dependency(text, supplies_a_value=False) is not None


def test_the_reported_case_passes_the_whole_gate() -> None:
    """End to end on the gate, not only the predicate."""
    flow = DOMAINS["content_marketing"](fixed_seg)
    payload = suite_with(
        flow,
        fixed_seg,
        preconditions=["A Jewellers Block article is published on the Resources page"],
        actions=["Open the Resources page", "Open that article"],
    )

    assert not flagged(payload)
    assert check_quality(TestSuite.model_validate(payload), require_completeness=True) == []


# --- 2. state established by the case's own steps --------------------------------


def test_a_case_that_builds_its_own_state_is_accepted() -> None:
    """Section 2's first rule: prefer the steps over an unexplained precondition."""
    flow = DOMAINS["inventory"](fixed_seg)
    payload = suite_with(
        flow,
        fixed_seg,
        preconditions=["An archived record is open"],
        actions=[
            "Create a record through the records form",
            "Archive that record",
            "Open the archived record",
        ],
    )

    assert not flagged(payload)


def test_a_step_that_only_uses_a_mechanism_does_not_count() -> None:
    """The tightening that keeps rule 2 honest.

    An action naming the admin API is usually exercising it. Reading the full
    mechanism vocabulary here would have let a revoked-token state pass with no
    route to it, which is what the first draft of this fix did.
    """
    flow = DOMAINS["authentication"](fixed_seg)
    payload = suite_with(
        flow,
        fixed_seg,
        preconditions=["A revoked token is available"],
        actions=["Call the admin API with a revoked token"],
    )

    assert flagged(payload)


def test_a_verb_that_doubles_as_a_state_qualifier_does_not_count() -> None:
    """`archive` is not a setup verb, because `archived` is a state."""
    flow = DOMAINS["task_board"](fixed_seg)
    payload = suite_with(
        flow,
        fixed_seg,
        preconditions=[],
        actions=["Push a commit to an archived repository"],
    )

    assert flagged(payload)


# --- 3. the mechanism stated in the precondition ---------------------------------


@pytest.mark.parametrize(
    "precondition",
    [
        "Seed an archived record through the records fixture",
        "Create the archived record with the admin screen the source describes",
        "Configure the records stub to return an archived record",
        "An archived record is simulated by the test double",
        "`record_factory` produces the archived record",
    ],
)
def test_a_named_mechanism_satisfies_the_rule(precondition: str) -> None:
    """Any honest route counts - the rule asks for one, not for a wording."""
    flow = DOMAINS["inventory"](fixed_seg)
    payload = suite_with(flow, fixed_seg, preconditions=[precondition], actions=["Open the record"])

    assert not flagged(payload)


def test_a_bare_state_is_still_refused() -> None:
    """The defect rule 21 exists for, unchanged.

    No mechanism in the precondition, no setup verb in any step: nothing says
    how a tester reaches the state, so the case is not runnable as written.
    """
    flow = DOMAINS["inventory"](fixed_seg)
    payload = suite_with(
        flow,
        fixed_seg,
        preconditions=["An archived record exists"],
        actions=["Open the archived record"],
    )

    assert flagged(payload)


def test_naming_a_fixture_is_not_the_same_as_proving_one(
    db_session: Session,
) -> None:
    """An honest limit, stated rather than papered over.

    The gate cannot know whether `record_factory` exists - nothing in a suite
    or a flow lists a repository's fixtures - so a named mechanism satisfies
    the *reproducibility* rule and nothing more. What stops an invented fixture
    is rule 21 ("claim no fixture, API or admin screen that the source does not
    support") and the reviewer, not this check. This test records the boundary
    so it is not mistaken for a guarantee.
    """
    flow = DOMAINS["inventory"](fixed_seg)
    payload = suite_with(
        flow,
        fixed_seg,
        preconditions=["`imaginary_factory` produces the archived record"],
        actions=["Open the record"],
    )

    assert not flagged(payload), "the check reports reproducibility, not existence"


# --- 4. an unsupported state has no honest setup ----------------------------------


def test_a_state_the_flow_never_declares_is_not_invented_into_existence() -> None:
    """Section 2's third rule, as the property the fixtures hold.

    The marketing flow declares no article state at all - no draft, no
    archived, no blocked. A suite for it therefore contains no such
    precondition, and `behaviour_coverage` asks for no probe of one: a
    structural-only flow must not acquire invented validations.
    """
    flow = DOMAINS["content_marketing"](fixed_seg)
    blob = flow.model_dump_json().casefold()
    for state in ("blocked", "archived", "unpublished", "draft"):
        assert state not in blob, state

    clean = TestSuite.model_validate(suite_for(flow, fixed_seg, probe=False))
    assert check_quality(clean, require_completeness=True) == []
    report = behaviour_coverage(clean, flow)
    assert report.ok is True
    assert report.unprobed == ()


# --- 5. through the service: repair, and strict rejection -------------------------


def unreproducible(flow: Any, seg: Any) -> dict[str, Any]:
    return suite_with(
        flow,
        seg,
        preconditions=["An archived record exists"],
        actions=["Open the archived record"],
    )


def reproducible(flow: Any, seg: Any) -> dict[str, Any]:
    return suite_with(
        flow,
        seg,
        preconditions=["Seed an archived record through the records fixture"],
        actions=["Open the archived record"],
    )


def test_a_repair_that_names_the_mechanism_is_accepted(db_session: Session) -> None:
    """The bounded repair doing its job, then full quality validation passing."""
    project_id, flow, seg = seeded(db_session)
    provider = FakeProvider(unreproducible(flow, seg), reproducible(flow, seg))

    response = service(provider).generate(db_session, project_id=project_id)

    assert len(provider.calls) == 2, "exactly one repair"
    assert response.status == "succeeded"
    stored = TestSuite.model_validate(versions(db_session, project_id)[0].artifact)
    assert check_quality(stored, require_completeness=True) == []


def test_the_repair_receives_the_case_and_the_deficiency(
    db_session: Session,
) -> None:
    """Precise feedback: the test id, the state, and what is missing."""
    project_id, flow, seg = seeded(db_session)
    provider = FakeProvider(unreproducible(flow, seg), reproducible(flow, seg))

    service(provider).generate(db_session, project_id=project_id)

    repair = provider.calls[1].prompt
    assert "qa[0].preconditions" in repair, "the offending path"
    assert "archived record" in repair, "the unsupported state"
    assert "nothing says how" in repair, "the deficiency"
    assert "does not say how its state is produced" in repair, "the correction"
    assert "SOURCE SEGMENTS" in repair, "and the permitted catalogue"


def test_repair_exhaustion_rejects_strictly_and_persists_nothing(
    db_session: Session,
) -> None:
    """Section 2's fourth rule: preserve the rejection, with diagnostics.

    No fallback applies here - the priority downgrade is scoped to unresolved
    *risk* alone - so an unreproducible precondition that survives the repair
    ends the run, and nothing is written.
    """
    project_id, flow, seg = seeded(db_session)
    provider = FakeProvider(unreproducible(flow, seg), unreproducible(flow, seg))

    with pytest.raises(TestSuiteQualityError) as refused:
        service(provider).generate(db_session, project_id=project_id)

    assert len(provider.calls) == 2, "the ceiling is unchanged"
    details = refused.value.details
    assert KIND in str(details)
    assert details["affected_test_ids"], "it names the case"
    assert versions(db_session, project_id) == [], "nothing persisted"


# --- 6. the instructions that were not at fault ----------------------------------


def test_rule_21_still_asks_for_the_mechanism() -> None:
    """Unchanged by this round, and asserted so it cannot be dropped."""
    from app.testgen.prompt import SYSTEM_PROMPT

    assert "**State must be reproducible.**" in SYSTEM_PROMPT
    assert "**Write the mechanism, not the state.**" in SYSTEM_PROMPT
    assert "fixture, seed, factory, admin step, configuration, stub or simulation" in (
        SYSTEM_PROMPT
    )
    # The honest outs: cite as inferred, and invent nothing.
    assert 'cite the segment with confidence "inferred"' in SYSTEM_PROMPT
    assert "claim no fixture, API or admin screen that the source does not support" in (
        SYSTEM_PROMPT
    )


def test_the_repair_instruction_still_carries_the_correction() -> None:
    from app.flow.prompt import FlowPromptContext
    from app.schemas.source import SourceSegment
    from app.testgen.prompt import (
        build_test_suite_prompt,
        build_test_suite_repair_prompt,
    )

    flow = DOMAINS["inventory"](fixed_seg)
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
    repair = build_test_suite_repair_prompt(first, problems=[f"qa[0].preconditions (QA-1): {KIND}"])

    instruction = repair.user[repair.user.index("CORRECT IT") :]
    assert "does not say how its state is produced" in instruction
    assert "Use only what the SOURCE SEGMENTS support" in instruction
    assert "never invent an endpoint, an admin" in instruction


# --- 7. every domain, and every earlier fix ---------------------------------------


@pytest.mark.parametrize("domain", sorted(DOMAINS))
def test_a_clean_suite_still_generates_in_every_domain(db_session: Session, domain: str) -> None:
    """No application type regressed, and no earlier guardrail moved."""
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
        assert case.objective and case.objective != case.title, domain
        assert case.assertions and all(
            assertion.verification_method for assertion in case.assertions
        ), domain
        assert case.source_refs, domain
        assert all(ref.segment_id in citable for ref in case.source_refs), domain
        assert case.behavior_support is not None, domain
        assert case.application_area and case.test_level, domain
        assert case.status is ExecutionStatus.NOT_RUN, domain
        if case.priority.value in ("critical", "high"):
            assert case.risk is not None, domain
    for unit in stored.developer:
        assert unit.grounding.value == "discovery_required", domain


@pytest.mark.parametrize("domain", sorted(DOMAINS))
def test_a_bare_state_is_refused_in_every_domain(db_session: Session, domain: str) -> None:
    """The rule is application-agnostic in both directions."""
    flow = DOMAINS[domain](fixed_seg)
    payload = suite_with(
        flow,
        fixed_seg,
        preconditions=["An expired subscription exists"],
        actions=["Open the screen"],
    )

    assert flagged(payload), domain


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
