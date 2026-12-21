"""Guardrail compliance as general properties, across unlike flow shapes.

These tests exist because the defects that prompted them were found in one
e-commerce suite, and a fix shaped around that suite would be worthless. So
nothing here is about a login form, a checkout or a contact page: five
deliberately unlike synthetic flows are built below - constraint-rich, bare,
inference-only, outcome-less, and wide-and-shallow - and every property is
asserted against the ones it applies to.

**What the real generation got wrong**, which is what these pin generally. A
run against a three-screen flow produced fifteen QA cases that passed every
gate, and:

* not one carried an `assertion`, so fifteen outcomes had nothing checking
  them - and the prompt had *told* the model to "leave the list empty rather
  than inventing a check", which it did. Prompt and gate now agree, and both
  send an unverifiable outcome to `exploratory` instead.
* `application_area` and `test_level` were null on all fifteen.
* `risk` was null on the five that claimed `critical` or `high` priority.
* its one developer case named `PricingEngine.calculateDisplayedPrice`, a
  `jest` framework and an exact return value, against a flow reconstructed
  from a web walkthrough - no source code was ever read.

**The four historical regressions are kept too**, per their own section of the
brief, and three of them already live where they were written:
`tests/test_testgen_behaviour_coverage.py` (citation is not coverage, and the
all-positive suite against email-format, password-length and lockout) and
`tests/test_testgen_prompt.py` (the nineteen categories, and evidence IDs with
confidence reaching the prompt while a withdrawn ID never does). The fourth -
that traceability and behavioural coverage are *separate* assessments - is
asserted here, because it is a property of the pair rather than of either.

Deterministic and offline throughout: `FakeProvider` only, no key, no network.
"""

import uuid
from typing import Any

import pytest
from sqlalchemy.orm import Session

from app.core.errors import AppError
from app.schemas.enums import Priority, QATestCategory
from app.schemas.flow import Flow
from app.schemas.testing import QATestCase, TestSuite, UnitTestCase
from app.testgen.analysis import behaviour_coverage
from app.testgen.quality import Severity, check_quality, review_warnings
from app.testgen.semantics import (
    claims_a_source_path,
    invented_literal_expectations,
    missing_assertions,
    thin_fields,
)
from app.testgen.traceability import check_traceability

# --- five flows that are nothing like each other --------------------------------


def seg(n: int) -> str:
    # The canonical id shape is `seg_<6 hex>_<4 digits>`; a non-hex
    # document part is a `malformed_segment_id`, not a shape choice.
    return f"seg_a1b2c3_{n:04d}"


def explicit(n: int) -> dict[str, Any]:
    return {"segment_id": seg(n), "confidence": "explicit"}


def inferred(n: int, reason: str) -> dict[str, Any]:
    return {"segment_id": seg(n), "confidence": "inferred", "inference_reason": reason}


def constraint_rich() -> Flow:
    """Two validations and two rules: every probing category is earned."""
    return Flow.model_validate(
        {
            "name": "Shape A: constraint-rich",
            "screens": [
                {
                    "screen_id": "intake",
                    "name": "Intake",
                    "elements": [
                        {
                            "element_id": "amount",
                            "label": "Amount",
                            "element_type": "number_input",
                            "validations": [
                                {
                                    "description": "Must be between 1 and 500",
                                    "kind": "range",
                                    "source_refs": [explicit(1)],
                                }
                            ],
                            "source_refs": [explicit(1)],
                        },
                        {
                            "element_id": "reference",
                            "label": "Reference",
                            "element_type": "text_input",
                            "validations": [
                                {
                                    "description": "Exactly 8 characters",
                                    "kind": "length",
                                    "source_refs": [explicit(2)],
                                }
                            ],
                            "source_refs": [explicit(2)],
                        },
                    ],
                    "actions": [
                        {
                            "action_id": "submit",
                            "description": "Submit the intake",
                            "outcome": "The request is queued",
                            "source_refs": [explicit(3)],
                        }
                    ],
                    "rules": [
                        {
                            "rule_id": "daily-cap",
                            "description": "At most three requests per day",
                            "source_refs": [explicit(4)],
                        }
                    ],
                }
            ],
            "rules": [
                {
                    "rule_id": "audit-trail",
                    "description": "Every request is written to the audit log",
                    "source_refs": [explicit(5)],
                }
            ],
        }
    )


def bare() -> Flow:
    """No validations and no rules: there is nothing to probe, and that is fine."""
    return Flow.model_validate(
        {
            "name": "Shape B: bare",
            "screens": [
                {
                    "screen_id": "landing",
                    "name": "Landing",
                    "actions": [
                        {
                            "action_id": "open",
                            "description": "Open the viewer",
                            "source_refs": [explicit(1)],
                        }
                    ],
                    "source_refs": [explicit(1)],
                }
            ],
        }
    )


def inference_only() -> Flow:
    """Every constraint is inferred: the uncertainty is the flow's own."""
    return Flow.model_validate(
        {
            "name": "Shape C: inference-only",
            "screens": [
                {
                    "screen_id": "console",
                    "name": "Console",
                    "elements": [
                        {
                            "element_id": "token",
                            "label": "Token",
                            "element_type": "text_input",
                            "validations": [
                                {
                                    "description": "Rejected when expired",
                                    "source_refs": [inferred(1, "the policy section implies it")],
                                }
                            ],
                            "source_refs": [inferred(1, "named only in passing")],
                        }
                    ],
                    "rules": [
                        {
                            "rule_id": "expiry",
                            "description": "A token lasts one hour",
                            "source_refs": [inferred(2, "deduced from the examples")],
                        }
                    ],
                }
            ],
        }
    )


def outcome_less() -> Flow:
    """Actions whose outcome nothing states: an open question, not a fact."""
    return Flow.model_validate(
        {
            "name": "Shape D: outcome-less",
            "screens": [
                {
                    "screen_id": "panel",
                    "name": "Panel",
                    "actions": [
                        {
                            "action_id": "apply",
                            "description": "Press Apply",
                            "source_refs": [explicit(1)],
                        },
                        {
                            "action_id": "revert",
                            "description": "Press Revert",
                            "source_refs": [explicit(1)],
                        },
                    ],
                    "rules": [
                        {
                            "rule_id": "unknown-effect",
                            "description": "Applying may require confirmation",
                            "source_refs": [explicit(2)],
                        }
                    ],
                    "source_refs": [explicit(1)],
                }
            ],
        }
    )


def wide_and_shallow() -> Flow:
    """Six screens, no elements, no rules: a different shape entirely."""
    return Flow.model_validate(
        {
            "name": "Shape E: wide and shallow",
            "screens": [
                {
                    "screen_id": f"step{index}",
                    "name": f"Step {index}",
                    "source_refs": [explicit(1)],
                }
                for index in range(1, 7)
            ],
            "navigation": [
                {
                    "from_screen_id": f"step{index}",
                    "to_screen_id": f"step{index + 1}",
                    "source_refs": [explicit(1)],
                }
                for index in range(1, 6)
            ],
        }
    )


ALL_SHAPES = {
    "constraint_rich": constraint_rich,
    "bare": bare,
    "inference_only": inference_only,
    "outcome_less": outcome_less,
    "wide_and_shallow": wide_and_shallow,
}


# --- cases, built generically ---------------------------------------------------


def qa(
    screen_id: str,
    *,
    test_id: str = "QA-001",
    category: str = "positive",
    assertions: list[dict[str, str]] | None = None,
    priority: str = "medium",
    risk: dict[str, str] | None = None,
    objective: str | None = "verifies what the flow states for this screen",
    application_area: str | None = "the area under test",
    test_level: str | None = "UI",
    refs: list[dict[str, Any]] | None = None,
    expected: str = "The stated outcome is observed",
    behavior_support: str | None = "derived",
) -> QATestCase:
    payload: dict[str, Any] = {
        "test_id": test_id,
        "title": f"{screen_id} behaves as stated",
        "category": category,
        "screen_id": screen_id,
        "steps": [{"action": "Perform the declared action"}],
        "expected_result": expected,
        "priority": priority,
        "source_refs": refs if refs is not None else [explicit(1)],
    }
    if assertions is None:
        assertions = [{"assertion": expected, "verification_method": "screen text"}]
    payload["assertions"] = assertions
    if behavior_support is not None:
        payload["behavior_support"] = behavior_support
    if objective is not None:
        payload["objective"] = objective
    if application_area is not None:
        payload["application_area"] = application_area
    if test_level is not None:
        payload["test_level"] = test_level
    if risk is not None:
        payload["risk"] = risk
    return QATestCase.model_validate(payload)


def unit(**overrides: Any) -> UnitTestCase:
    payload: dict[str, Any] = {
        "test_id": "UT-001",
        "title": "the rule holds",
        "component": "SomeComponent",
        "function_under_test": "some_function",
        "framework": "pytest",
        "assertions": ["some_function(1) is True"],
        "source_refs": [explicit(1)],
    }
    payload.update(overrides)
    return UnitTestCase.model_validate(payload)


def suite(*qa_cases: QATestCase, developer: list[UnitTestCase] | None = None) -> TestSuite:
    return TestSuite.model_validate(
        {
            "qa": [case.model_dump(mode="json") for case in qa_cases],
            "developer": [case.model_dump(mode="json") for case in (developer or [unit()])],
        }
    )


def kinds(problems: Any) -> set[str]:
    return {problem.kind for problem in problems}


# --- 1. semantic completeness, and where it blocks ------------------------------


def test_a_case_that_asserts_nothing_blocks_new_generation_only() -> None:
    """The one completeness defect that blocks, and the two bars it sits between.

    Generation sets `require_completeness`, because a suite with no verifiable
    outcome must not be *written*, and a `TestSuiteQualityError` there buys one
    bounded repair round. Approval does not set it: raising the bar
    retroactively would make every suite stored before this check existed
    unapprovable, with no model in the loop to fix it - which
    `test_the_older_artifact_still_passes_the_quality_gate` has forbidden since
    M5.3.
    """
    thin = suite(qa("intake", assertions=[]))

    assert kinds(check_quality(thin, require_completeness=True)) == {"missing_assertions"}
    assert check_quality(thin) == [], "approval is not retroactively raised"
    assert "missing_assertions" in kinds(review_warnings(thin))


def test_an_exploratory_case_may_assert_nothing() -> None:
    """The escape hatch that keeps the rule from forcing invention.

    Section 4's exploratory class: an outcome the evidence cannot establish is
    an open question, and the honest form is to say so in `category` rather
    than to write a check that only looks executable.
    """
    exploring = suite(qa("panel", category="exploratory", assertions=[]))

    assert check_quality(exploring, require_completeness=True) == []
    assert not missing_assertions(exploring.qa[0])


def test_a_complete_case_reports_nothing_on_any_flow_shape() -> None:
    """No false positives, and no shape-specific behaviour."""
    for name, build in ALL_SHAPES.items():
        flow = build()
        complete = suite(qa(flow.screens[0].screen_id))

        assert check_quality(complete, require_completeness=True) == [], name
        assert kinds(review_warnings(complete)) == set(), name


def test_thin_metadata_blocks_new_generation_and_warns_elsewhere() -> None:
    """The v18 run settled this: a warning-only field is an ignored field.

    Fifteen generated cases came back with `application_area` and `test_level`
    null on every one, and `risk` null on all six marked critical or high -
    three fields the prompt had asked for since v6. None of them makes a case
    *unrunnable*, which is why they warn for stored history; all three are
    derivable from the case and the approved flow without inventing anything,
    which is why new output must carry them.
    """
    sparse = suite(qa("intake", application_area=None, test_level=None, priority="critical"))

    assert kinds(check_quality(sparse, require_completeness=True)) == {
        "thin_application_area",
        "thin_test_level",
        "thin_risk",
    }
    # Stored history is not reopened: the same suite is still approvable.
    assert check_quality(sparse) == []
    assert kinds(review_warnings(sparse)) == {
        "thin_application_area",
        "thin_test_level",
        "thin_risk",
    }


def test_a_case_may_decline_urgency_rather_than_invent_a_rationale() -> None:
    """The honest way out, and the reason `risk` is conditional.

    `thin_risk` is owed only where the case *claims* critical or high. A case
    that cannot ground the claim lowers its priority instead - which is what
    the prompt now tells the model, so the rule cannot be cleared by writing a
    rationale nobody could support.
    """
    modest = suite(qa("intake", priority="medium"))

    assert check_quality(modest, require_completeness=True) == []


def test_risk_is_owed_only_where_the_case_claims_urgency() -> None:
    """A rule, not a blanket requirement: `medium` owes no rationale."""
    assert {f for f, _ in thin_fields(qa("intake", priority="medium"))} == set()
    assert "risk" in {f for f, _ in thin_fields(qa("intake", priority="high"))}
    assert "risk" not in {
        f
        for f, _ in thin_fields(
            qa(
                "intake",
                priority="high",
                risk={
                    "impact": "the cap governs every request",
                    "likelihood": "medium",
                    "rationale": "the source states the daily cap",
                },
            )
        )
    }


# --- 2. canonical enums and the P0-P3 convention --------------------------------


@pytest.mark.parametrize(
    ("code", "member"),
    [
        ("P0", Priority.CRITICAL),
        ("P1", Priority.HIGH),
        ("P2", Priority.MEDIUM),
        ("P3", Priority.LOW),
    ],
)
def test_the_guardrail_priority_codes_map_onto_the_stored_scale(
    code: str, member: Priority
) -> None:
    """Section 3's P0-P3, accepted as input without a second representation.

    The stored spelling stays `critical`/`high`/`medium`/`low`, because every
    artifact ever written uses it - so downstream consumers are untouched and
    there is no conflicting field to keep in step.
    """
    assert Priority(code) is member
    assert qa("intake", priority=code).priority is member


def test_an_unknown_priority_or_category_is_refused() -> None:
    with pytest.raises(ValueError):
        qa("intake", priority="urgent")
    with pytest.raises(ValueError):
        QATestCase.model_validate(
            {
                "test_id": "QA-1",
                "title": "t",
                "category": "made_up",
                "screen_id": "intake",
                "steps": [{"action": "do it"}],
                "expected_result": "something",
                "priority": "medium",
            }
        )


def test_every_guardrail_category_is_representable() -> None:
    """Nineteen, so no applicable category is unreachable."""
    assert len(list(QATestCategory)) == 19


# --- 3. coverage: earned, never forced ------------------------------------------


def test_probing_coverage_is_required_only_where_constraints_exist() -> None:
    """The general form of the historical all-positive regression.

    A constraint-rich flow owes a probe per declared validation and rule; a
    bare flow owes none and must not be reported as under-covered. Same code,
    opposite answers, decided by the flow rather than by a template.
    """
    rich = constraint_rich()
    all_positive = suite(
        *[qa("intake", test_id=f"QA-{index:03d}", refs=[explicit(index)]) for index in range(1, 6)],
        developer=[unit(source_refs=[explicit(9)])],
    )
    rich_report = behaviour_coverage(all_positive, rich)
    assert rich_report.ok is False
    # `audit-trail` - "Every request is written to the audit log" - is not here
    # and must not be: it states what the system does, not what it refuses, so
    # there is no violation test to write. See
    # `test_a_structural_fact_owes_no_violation_test`.
    assert {b.behaviour_id for b in rich_report.unprobed} == {
        "intake/amount#range",
        "intake/reference#length",
        "daily-cap",
    }
    assert "audit-trail" in {b.behaviour_id for b in rich_report.structural}

    for name in ("bare", "wide_and_shallow"):
        flow = ALL_SHAPES[name]()
        report = behaviour_coverage(suite(qa(flow.screens[0].screen_id)), flow)
        assert report.behaviours == (), name
        assert report.ok is True, name


def test_a_probe_of_the_right_kind_closes_the_finding() -> None:
    """And the finding names which categories would do it."""
    rich = constraint_rich()
    probing = suite(
        qa("intake", test_id="QA-001", category="edge", refs=[explicit(1)]),
        qa("intake", test_id="QA-002", category="validation", refs=[explicit(2)]),
        qa("intake", test_id="QA-003", category="business_rule", refs=[explicit(4)]),
        qa("intake", test_id="QA-004", category="negative", refs=[explicit(5)]),
    )

    report = behaviour_coverage(probing, rich)

    assert report.ok is True, [b.behaviour_id for b in report.unprobed]


def test_traceability_and_behavioural_coverage_are_separate_assessments() -> None:
    """The historical regression, stated as the property it always was.

    A valid citation proves provenance. It does not prove the case exercises
    what it cites - so the two gates must be able to disagree, and here they
    do: every citation resolves, and three of four constraints are untested.
    """
    rich = constraint_rich()
    allowed = {seg(n) for n in range(1, 10)}
    positive_only = suite(
        qa("intake", test_id="QA-001", refs=[explicit(1)]),
        qa("intake", test_id="QA-002", refs=[explicit(2)]),
        developer=[unit(source_refs=[explicit(4)])],
    )

    traceability = check_traceability(positive_only, allowed)
    coverage = behaviour_coverage(positive_only, rich)

    assert traceability.ok is True, "every citation resolves"
    assert coverage.ok is False, "and the constraints are still unprobed"
    assert "intake/amount#range" in {b.behaviour_id for b in coverage.unprobed}


def test_an_invalid_citation_is_caught_whatever_the_coverage_says() -> None:
    """The converse: coverage satisfied, provenance broken."""
    rich = constraint_rich()
    # Every constraint probed, so coverage is satisfied - and one extra case
    # cites a segment the project does not own, so provenance is not. The two
    # conditions are set independently, which is the point being made.
    probing = suite(
        qa("intake", test_id="QA-001", category="edge", refs=[explicit(1)]),
        qa("intake", test_id="QA-002", category="validation", refs=[explicit(2)]),
        qa("intake", test_id="QA-003", category="business_rule", refs=[explicit(4)]),
        qa("intake", test_id="QA-004", category="negative", refs=[explicit(5)]),
        qa(
            "intake",
            test_id="QA-005",
            refs=[{"segment_id": "seg_f0f0f0_0001", "confidence": "explicit"}],
        ),
    )

    report = check_traceability(probing, {seg(n) for n in range(1, 10)})

    assert report.ok is False
    assert "unknown_segment" in {problem.kind.value for problem in report.problems}
    # And the coverage question is answered independently of that failure.
    assert behaviour_coverage(probing, rich).ok is True


# --- 4. developer cases: grounded, or honest about not being ---------------------


def test_an_asserted_value_absent_from_the_evidence_is_reported() -> None:
    """Section 4's "exact return values that have not been inspected"."""
    case = unit(assertions=["assert price_label(360) == '$360 *includes tax'"])

    assert invented_literal_expectations(case, ["The listing shows 360 rupees without tax."]) == [
        "$360 *includes tax"
    ]


def test_an_asserted_value_the_evidence_states_is_left_alone() -> None:
    """The distinction that makes the check worth having.

    A validator legitimately returns a message the source quotes, so asserting
    it is grounded. Whether a literal appears in the case's own evidence is
    what separates the two - not whether a literal is asserted at all.
    """
    case = unit(assertions=["assert price_label(360) == '$360 *includes tax'"])

    assert (
        invented_literal_expectations(case, ["Headings: Samsung galaxy s6, $360 *includes tax."])
        == []
    )


def test_without_evidence_the_check_reports_nothing() -> None:
    """Given no source it does not guess, like every evidence-aware check here."""
    case = unit(assertions=["assert f() == 'anything at all'"])

    assert invented_literal_expectations(case, []) == []


def test_a_claimed_source_path_is_reported() -> None:
    """`file_path_hint` is optional, and nothing ingested is code."""
    assert claims_a_source_path(unit(file_path_hint="src/pricing/engine.py"))
    assert not claims_a_source_path(unit())

    reported = review_warnings(suite(qa("intake"), developer=[unit(file_path_hint="src/x.py")]))
    assert "ungrounded_source_path" in kinds(reported)


# --- 5. the pipeline around it is untouched --------------------------------------


def test_generation_persists_nothing_when_a_suite_cannot_be_completed(
    db_session: Session,
) -> None:
    """C-10 across the new gate: a suite that asserts nothing is not stored.

    Two attempts, both without assertions, so the bounded repair is spent and
    the run fails - and no `TestCaseVersion` exists afterwards.
    """
    from tests.fakes import FakeProvider
    from tests.testgen_fixtures import seed_approved, valid_suite_payload

    seeded = seed_approved(db_session)
    payload = valid_suite_payload(seeded)
    for case in payload["qa"]:
        case["assertions"] = []

    from app.config import Settings
    from app.testgen.service import TestGenerationService

    service = TestGenerationService(
        provider=FakeProvider(payload, payload), settings=Settings(_env_file=None)
    )
    with pytest.raises(AppError) as refused:
        service.generate(db_session, project_id=seeded.project_id)

    assert "missing_assertions" in str(refused.value.details)
    assert versions_for(db_session, seeded.project_id) == 0


def test_a_repair_that_supplies_the_assertions_is_accepted(
    db_session: Session,
) -> None:
    """Section 7: the defect is repaired and the rest of the suite survives."""
    from tests.fakes import FakeProvider
    from tests.testgen_fixtures import seed_approved, valid_suite_payload

    seeded = seed_approved(db_session)
    broken = valid_suite_payload(seeded)
    for case in broken["qa"]:
        case["assertions"] = []
    repaired = valid_suite_payload(seeded)

    from app.config import Settings
    from app.testgen.service import TestGenerationService

    service = TestGenerationService(
        provider=FakeProvider(broken, repaired),
        # The bounded coverage pass is now affordable after a repair - it is
        # planned work the audit asks for, not a retry, so the generation pair
        # no longer prices it out (see `RunBudget.admit_plan`). Turned off
        # here because this test is about the repair, and a third scripted
        # response would be answering a question it is not asking.
        settings=Settings(_env_file=None, testgen_max_gap_fill_passes=0),
    )
    response = service.generate(db_session, project_id=seeded.project_id)

    assert response.status == "succeeded"
    assert response.test_suite_version.version_no == 1
    # The repaired suite kept every case and every id the first attempt had.
    stored = response.test_suite_version
    assert stored.qa_count == len(repaired["qa"])
    assert versions_for(db_session, seeded.project_id) == 1


def versions_for(session: Session, project_id: uuid.UUID) -> int:
    import sqlalchemy as sa

    from app.models.artifact import TestCaseVersion

    return int(
        session.execute(
            sa.select(sa.func.count())
            .select_from(TestCaseVersion)
            .where(TestCaseVersion.project_id == project_id)
        ).scalar_one()
    )


def test_every_new_case_is_unrun_whatever_the_shape() -> None:
    """C-08, across the shapes: nothing claims an execution that never happened."""
    from app.schemas.enums import ExecutionStatus

    for name, build in ALL_SHAPES.items():
        case = qa(build().screens[0].screen_id)
        assert case.status is ExecutionStatus.NOT_RUN, name
        assert case.actual_result is None, name
        assert case.failure_classification is None, name


def test_a_claimed_pass_is_still_rejected() -> None:
    """And the honesty gate is not weakened by anything added here."""
    claiming = suite(
        QATestCase.model_validate(
            {
                **qa("intake").model_dump(mode="json"),
                "status": "PASSED",
            }
        )
    )

    assert "unfounded_execution_status" in kinds(check_quality(claiming, require_completeness=True))


def test_the_new_findings_carry_the_severities_they_claim() -> None:
    """A warning never blocks, and the blocking one always does."""
    sparse = suite(qa("intake", application_area=None, test_level=None, assertions=[]))

    blocking = check_quality(sparse, require_completeness=True)
    assert {p.kind for p in blocking} == {
        "missing_assertions",
        "thin_application_area",
        "thin_test_level",
    }
    assert all(p.severity is Severity.ERROR for p in blocking)
    assert all(p.severity is Severity.WARNING for p in review_warnings(sparse))
