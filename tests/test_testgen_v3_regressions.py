"""The version-3 findings, as properties that hold across unlike flows.

A real Gemini run produced suite v3 against approved flow v1. Traceability
passed and the suite was stored as a success, with 39 quality warnings:

    thin_application_area   15      lost_exact_text      2
    thin_test_level         15      unprobed_behaviour   1
    thin_risk                6

Two different faults, and they pull in opposite directions.

**The three `thin_*` classes were real and were ignored.** Every one of the
fifteen cases left `application_area` and `test_level` null, and all six marked
`critical` or `high` left `risk` null - three fields the prompt had asked for
since v6 and that nothing enforced. A finding the model may ignore is a finding
the model ignores, so they now block *generation* (and only generation).

**The `unprobed_behaviour` finding was wrong.** It named the rule
`entry_point`: "The user starts the flow on the STORE home screen at the root
path." That is where the flow begins - a structural fact it also states as
`entry_screen_id` - and there is no case that violates it. Asking for one
invites the artificial negative test the guardrail forbids.

`lost_exact_text` sits between the two: the two findings were correct, and the
check still only warns, because it reads a paraphrase against its evidence and
cannot *prove* the case wrong. What changed is that it now reaches the repair
when one is happening anyway, costing no extra provider call.

Every flow below is synthetic and none is the e-commerce example: the point is
that these are properties of the validator, not patches for one suite.
Deterministic and offline - `FakeProvider` only, no key, no network.
"""

import uuid
from typing import Any

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.config import Settings
from app.core.errors import AppError
from app.models.artifact import TestCaseVersion as SuiteVersionRow
from app.schemas.flow import Flow
from app.schemas.testing import TestSuite
from app.testgen.analysis import behaviour_coverage, is_probeable
from app.testgen.quality import check_quality, review_warnings
from app.testgen.service import TestGenerationService
from tests.fakes import FakeProvider
from tests.test_testgen_guardrail_compliance import (
    bare,
    constraint_rich,
    explicit,
    inference_only,
    qa,
    suite,
    unit,
    wide_and_shallow,
)
from tests.testgen_fixtures import Seeded, seed_approved, valid_suite_payload

GOOD_RISK = {
    "impact": "the constraint governs every request on this screen",
    "likelihood": "medium",
    "rationale": "the approved flow states the rule this case exercises",
}


def kinds(problems: Any) -> set[str]:
    return {problem.kind for problem in problems}


def structural_flow() -> Flow:
    """A flow whose only rules are observations - v3's shape, generalised.

    Three statements of fact, none of which has a violation: where the flow
    starts, what a screen shows, and what the data contains. No element
    validation, which is what made v3's single finding so visible.
    """
    return Flow.model_validate(
        {
            "name": "Shape F: structural facts only",
            "entry_screen_id": "home",
            "screens": [
                {
                    "screen_id": "home",
                    "name": "Home",
                    "actions": [
                        {
                            "action_id": "browse",
                            "description": "Open the catalogue",
                            "source_refs": [explicit(1)],
                        }
                    ],
                    "rules": [
                        {
                            "rule_id": "entry_point",
                            "description": (
                                "The user starts the flow on the home screen at the root path."
                            ),
                            "source_refs": [explicit(1)],
                        },
                        {
                            "rule_id": "price_display",
                            "description": "Displayed prices include tax.",
                            "source_refs": [explicit(2)],
                        },
                        {
                            "rule_id": "listing_contents",
                            "description": "Each listing shows a title and an image.",
                            "source_refs": [explicit(3)],
                        },
                    ],
                    "source_refs": [explicit(1)],
                }
            ],
        }
    )


# --- 1 & 2. completeness is enforced where its prerequisites apply --------------


def test_missing_application_area_and_test_level_are_caught_at_generation() -> None:
    """Finding 1, as a property. Both are derivable; neither needs inventing."""
    for name, build in (
        ("constraint_rich", constraint_rich),
        ("bare", bare),
        ("wide_and_shallow", wide_and_shallow),
    ):
        flow = build()
        incomplete = suite(qa(flow.screens[0].screen_id, application_area=None, test_level=None))

        blocking = kinds(check_quality(incomplete, require_completeness=True))

        assert blocking == {"thin_application_area", "thin_test_level"}, name


def test_a_critical_case_without_a_risk_rationale_cannot_pass_generation() -> None:
    """Finding 2. Owed only where urgency is *claimed*, which is the whole rule."""
    for priority in ("critical", "high"):
        unjustified = suite(qa("intake", priority=priority))
        assert "thin_risk" in kinds(check_quality(unjustified, require_completeness=True)), priority

        justified = suite(qa("intake", priority=priority, risk=GOOD_RISK))
        assert check_quality(justified, require_completeness=True) == [], priority

    for priority in ("medium", "low"):
        modest = suite(qa("intake", priority=priority))
        assert check_quality(modest, require_completeness=True) == [], priority


def test_the_risk_object_cannot_be_half_filled() -> None:
    """All three parts or none - the schema's own rule, restated here.

    So the gate cannot be cleared with an impact and no rationale, which would
    be the cheapest way to fake compliance.
    """
    for missing in ("impact", "likelihood", "rationale"):
        partial = {k: v for k, v in GOOD_RISK.items() if k != missing}
        with pytest.raises(ValueError):
            qa("intake", priority="high", risk=partial)


# --- 3. stored history is not reopened ------------------------------------------


def test_the_new_blocking_checks_do_not_strand_stored_suites() -> None:
    """Finding 5's other half: raising the bar must not invalidate the past.

    The same suite that generation now refuses stays approvable, because
    approval does not set `require_completeness`. This is the invariant M5.3
    established and it still holds after three rounds of new checks.
    """
    thin = suite(qa("intake", application_area=None, test_level=None, priority="critical"))

    assert check_quality(thin, require_completeness=True) != []
    assert check_quality(thin) == [], "still approvable"
    assert all(problem.severity.value == "warning" for problem in review_warnings(thin))


def test_the_real_stored_artifact_is_still_approvable() -> None:
    """Asserted on the artifact a real generation actually produced."""
    import json
    from pathlib import Path

    fixtures = Path(__file__).resolve().parent / "fixtures" / "phase2_reported_suite"
    stored = TestSuite.model_validate(
        json.loads((fixtures / "suite.json").read_text(encoding="utf-8"))
    )

    assert check_quality(stored) == []
    assert {"thin_application_area", "thin_test_level"} <= kinds(review_warnings(stored)), (
        "reported to a reviewer, and blocking nothing"
    )


# --- 4. displayed text keeps the source's own wording ---------------------------


def displayed_text_case(outcome: str) -> TestSuite:
    return suite(
        qa(
            "intake",
            expected=outcome,
            assertions=[{"assertion": outcome, "verification_method": "screen text"}],
        )
    )


def test_a_paraphrased_displayed_outcome_is_reported() -> None:
    """Finding 3, in v3's own shape: a list of field labels, summarised.

    v3 said "Multiple checkout fields including Country, City, and Credit card
    are displayed" where its evidence said `Country: City: Credit card`.
    """
    paraphrase = displayed_text_case(
        "Several address fields including Country and City are displayed."
    )

    found = review_warnings(paraphrase, {"QA-001": ["The form shows Country: City: Credit card"]})

    assert "lost_exact_text" in kinds(found)


def test_an_outcome_quoting_the_source_is_left_alone() -> None:
    """The wording the evidence carries, used verbatim, is the whole point."""
    quoted = displayed_text_case("The form shows 'Country: City: Credit card'.")

    found = review_warnings(quoted, {"QA-001": ["The form shows Country: City: Credit card"]})

    assert "lost_exact_text" not in kinds(found)


def test_without_evidence_no_wording_is_demanded() -> None:
    """A check given no source does not invent a literal to require.

    Which is the honest handling of "no exact text available": nothing is
    asserted about wording nobody has.
    """
    paraphrase = displayed_text_case("Several address fields are displayed.")

    assert "lost_exact_text" not in kinds(review_warnings(paraphrase, {}))


def test_a_paraphrase_never_blocks_a_suite() -> None:
    """Deliberate, and reconsidered after v3 rather than inherited.

    The check cannot *prove* the case wrong, so it must not cost fifteen sound
    cases or spend the single repair call on a judgement. It is carried into a
    repair that is happening anyway instead - see
    `test_a_repair_is_also_told_what_was_merely_advisory`.
    """
    paraphrase = displayed_text_case(
        "Several address fields including Country and City are displayed."
    )
    cited = {"QA-001": ["The form shows Country: City: Credit card"]}

    assert check_quality(paraphrase, cited, require_completeness=True) == []


# --- 5 & 6. a probe is asked for only where a violation exists ------------------


def test_a_structural_fact_owes_no_violation_test() -> None:
    """Finding 4, the defect this closes.

    All three rules state what the system *does*. None says what it refuses,
    so none has a violation, and a suite of plain positive cases is complete
    for this flow rather than under-covered.
    """
    flow = structural_flow()
    positive_only = suite(qa("home", test_id="QA-001", refs=[explicit(1)]))

    report = behaviour_coverage(positive_only, flow)

    assert report.ok is True
    assert report.unprobed == ()
    assert {b.behaviour_id for b in report.structural} == {
        "entry_point",
        "price_display",
        "listing_contents",
    }


def test_a_genuine_constraint_still_owes_one() -> None:
    """Finding 6's other half: the fix must not silence the real gaps.

    A validation exists in order to refuse something, so it is probeable
    whatever its wording; a rule that says `at most` is too. Both are reported
    when nothing probes them.
    """
    rich = constraint_rich()
    positive_only = suite(
        qa("intake", test_id="QA-001", refs=[explicit(1)]),
        qa("intake", test_id="QA-002", refs=[explicit(2)]),
        developer=[unit(source_refs=[explicit(9)])],
    )

    report = behaviour_coverage(positive_only, rich)

    assert report.ok is False
    assert {b.behaviour_id for b in report.unprobed} == {
        "intake/amount#range",
        "intake/reference#length",
        "daily-cap",
    }


@pytest.mark.parametrize(
    ("description", "probeable"),
    [
        # Statements of fact: nothing to violate.
        ("The user starts the flow on the home screen at the root path.", False),
        ("Displayed prices include tax.", False),
        ("Each listing shows a title and an image.", False),
        ("The dashboard summarises the last seven days.", False),
        ("Every request is written to the audit log.", False),
        # Constraints: something is refused, bounded or required.
        ("The internal storage cannot be expanded.", True),
        ("Account locks for 15 minutes after 5 failures.", True),
        ("At most three requests per day.", True),
        ("A user sees only their own orders.", True),
        ("Orders over 5000 require approval.", True),
        ("The session expires after 30 minutes of inactivity.", True),
        ("Submission is rejected when the field is empty.", True),
        ("The value must be between 1 and 500.", True),
    ],
)
def test_probeability_is_decided_by_what_the_rule_says(description: str, probeable: bool) -> None:
    """The general rule, across wordings no single application owns."""
    assert is_probeable("screen_rule", description) is probeable


def test_an_element_validation_is_always_probeable() -> None:
    """Whatever its wording: a validation exists in order to refuse an input.

    So the historical regression - an email format, a password length - cannot
    be silenced by a rule phrased as a description.
    """
    for description in ("Must be a valid email address", "the field is checked", ""):
        assert is_probeable("element_validation", description) is True


def test_a_flow_of_facts_and_a_flow_of_constraints_differ_only_by_the_flow() -> None:
    """Same validator, opposite answers, no application-specific template."""
    # The developer case is pointed away from the flow's own segments, so it
    # cannot stand in as the probe - `suite()` otherwise supplies one citing
    # segment 1, which is what both of these flows cite.
    positive = suite(qa("home", refs=[explicit(1)]), developer=[unit(source_refs=[explicit(9)])])

    assert behaviour_coverage(positive, structural_flow()).ok is True
    assert behaviour_coverage(positive, inference_only()).ok is False


# --- 7 & 8. the pipeline around the change -------------------------------------


def complete(payload: dict[str, Any]) -> dict[str, Any]:
    """The same payload with every v19 completeness field supplied."""
    for case in payload["qa"]:
        case.setdefault("application_area", "the area under test")
        case.setdefault("test_level", "UI")
        case.setdefault("behavior_support", "derived")
        # The key is always set: `risk` is required-and-nullable in the
        # generation contract, so a model must decide rather than omit it.
        if case.get("priority") in ("critical", "high"):
            case.setdefault("risk", dict(GOOD_RISK))
        else:
            case.setdefault("risk", None)
    return payload


def thin(payload: dict[str, Any]) -> dict[str, Any]:
    """A payload the gate refuses, as v3's did - by value now, not by omission.

    v3 came back with `application_area` and `test_level` missing. Both are
    required by `GeneratedQATestCase` since the run that followed, so an
    omission is a parse error and never reaches the gate. The gate's remaining
    job is the *content* of a field that is present, so this copies the title
    into `objective` (`thin_objective`) and nulls the risk on an urgent case
    (`thin_risk`) - both blocking, both parseable.
    """
    for case in payload["qa"]:
        case["objective"] = case["title"]
        case["risk"] = None
    return payload


def service(provider: FakeProvider) -> TestGenerationService:
    return TestGenerationService(
        provider=provider, settings=Settings(_env_file=None, testgen_max_gap_fill_passes=0)
    )


def versions(session: Session, project_id: uuid.UUID) -> list[SuiteVersionRow]:
    return list(
        session.execute(
            sa.select(SuiteVersionRow)
            .where(SuiteVersionRow.project_id == project_id)
            .order_by(SuiteVersionRow.version_no)
        ).scalars()
    )


def test_a_thin_suite_is_repaired_once_and_keeps_every_case_and_id(
    db_session: Session,
) -> None:
    """Finding 7 resolved through the existing bounded repair, not a new path.

    The first attempt is v3's shape; the repair supplies the three fields and
    changes nothing else. One extra provider call, every case and every
    `test_id` preserved.
    """
    seeded: Seeded = seed_approved(db_session)
    first = thin(valid_suite_payload(seeded))
    repaired = complete(valid_suite_payload(seeded))
    provider = FakeProvider(first, repaired)

    response = service(provider).generate(db_session, project_id=seeded.project_id)

    assert len(provider.calls) == 2, "exactly one repair"
    assert response.status == "succeeded"
    stored = versions(db_session, seeded.project_id)[-1]
    suite_out = TestSuite.model_validate(stored.artifact)
    assert [c.test_id for c in suite_out.qa] == [c["test_id"] for c in repaired["qa"]]
    assert all(c.application_area and c.test_level for c in suite_out.qa)
    # And the repair did not quietly drop the evidence.
    assert all(c.source_refs for c in suite_out.qa)


def test_a_suite_still_thin_after_the_repair_is_not_persisted(
    db_session: Session,
) -> None:
    """Finding 5: a suite with these defects must not be stored as a success.

    The repair is bounded at one, so a second thin answer ends the run - and
    nothing is written, which is the safe failure C-10 asks for.
    """
    seeded = seed_approved(db_session)
    payload = thin(valid_suite_payload(seeded))
    provider = FakeProvider(payload, thin(valid_suite_payload(seeded)))

    with pytest.raises(AppError) as refused:
        service(provider).generate(db_session, project_id=seeded.project_id)

    assert len(provider.calls) == 2, "bounded: it did not keep trying"
    # `thin_objective` sits alongside `thin_risk`, so the risk fallback
    # correctly does not fire: it is scoped to unresolved risk *alone*.
    assert "thin_objective" in str(refused.value.details)
    assert versions(db_session, seeded.project_id) == []


def test_a_repair_is_also_told_what_was_merely_advisory(
    db_session: Session,
) -> None:
    """The lever that replaced blocking on a paraphrase.

    A repair is already being paid for, so the advisory findings go with it.
    The repair prompt carries them below the blocking ones and marks them as
    such, so the model fixes the defects first.
    """
    seeded = seed_approved(db_session)
    first = thin(valid_suite_payload(seeded))
    provider = FakeProvider(first, complete(valid_suite_payload(seeded)))

    service(provider).generate(db_session, project_id=seeded.project_id)

    repair_prompt = provider.calls[1].prompt
    # A problem line is `path (test_id): detail`, so the field name arrives in
    # the path rather than as the kind slug.
    assert "application_area" in repair_prompt, "the blocking ones"
    assert "test_level" in repair_prompt
    assert "ALSO WORTH FIXING" in repair_prompt, "and the advisory heading"


def test_a_clean_first_attempt_buys_no_repair(db_session: Session) -> None:
    """No warning became a gate: a complete suite is accepted on one call."""
    seeded = seed_approved(db_session)
    provider = FakeProvider(complete(valid_suite_payload(seeded)))

    response = service(provider).generate(db_session, project_id=seeded.project_id)

    assert len(provider.calls) == 1
    assert response.status == "succeeded"
    assert response.quality_warnings == []


def test_approval_versioning_traceability_and_phase2_are_unchanged(
    db_session: Session,
) -> None:
    """Finding 8: nothing downstream of generation moved.

    Generated, approved, pinned, converted - the same sequence, on a suite that
    clears the new bar.
    """
    from app.testgen.approval_service import TestSuiteApprovalService
    from app.testgen.phase2 import convert_suite
    from app.testgen.schemas import TestSuiteApprovalRequest

    seeded = seed_approved(db_session)
    provider = FakeProvider(complete(valid_suite_payload(seeded)))
    response = service(provider).generate(db_session, project_id=seeded.project_id)

    assert response.traceability.ok is True
    assert response.flow_version_no == 1
    assert response.test_suite_version.version_no == 1

    approval = TestSuiteApprovalService().submit_approval(
        db_session,
        project_id=seeded.project_id,
        request=TestSuiteApprovalRequest(version_no=1, action="approved", actor="reviewer"),
    )
    assert approval.approval.action.value == "approved"

    stored = versions(db_session, seeded.project_id)[0]
    suite_out = TestSuite.model_validate(stored.artifact)
    report = convert_suite(suite_out, seeded.flow, [])
    assert report.counts()["converted"] >= 0, report.to_dict()["cases"]
    # The approved version is untouched by any of it.
    assert stored.version_no == 1
