"""The three structured canonical fields, end to end (M5.3).

`steps[].target`, `assertions[]` and `status` were the audit's demonstrated
losses: a case could not say what a step acted on, could not state a checkable
claim separately from its prose, and could not say that nobody had run it. This
module is what keeps them honest once added.

The shapes are the ones the task made authoritative - `target` a **string**,
an assertion an object of `assertion` and `verification_method`, `status`
starting at `NOT_RUN` - and the properties worth pinning are the ones that make
them useful rather than decorative:

* **a target is resolved, never trusted.** A case cannot make a control
  locatable by describing it, so Phase 2 looks the target up in the evidence
  and reports a logical one as a locator still to be discovered. That is the
  difference between preserving a testing objective and inventing a selector.
* **an assertion is a claim, not a guarantee.** It goes through the same
  profile-and-evidence gates as the prose outcome, so a runner that cannot
  perform the named verification says so instead of substituting one it can.
* **status is not readiness.** Conversion, runner compatibility, export
  eligibility and execution are four questions; a case that is execution-ready
  and exported has still been run by nobody, and says `NOT_RUN`.
* **nothing in an older artifact changes meaning.** The fields are optional,
  their defaults are what an unrun, unstructured case truthfully is, and
  conversion of an older case is byte-identical to what it was.

No provider, no browser, no network beyond the test database.
"""

import json
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy.orm import Session

from app.models.artifact import TestCaseVersion as SuiteVersionRow
from app.schemas.enums import ExecutionStatus
from app.schemas.flow import Flow
from app.schemas.source import SourceSegment
from app.schemas.testing import CaseAssertion, QATestCase, QATestStep, TestSuite
from app.testgen.phase2 import (
    ExportTier,
    ProblemKind,
    Readiness,
    convert_suite,
)
from app.testgen.quality import check_quality, review_warnings
from tests.fakes import FakeProvider
from tests.test_testgen_phase2 import REF, flow_with, segment, suite_with, walkthrough_segments
from tests.testgen_fixtures import Seeded, seed_approved, valid_suite_payload

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "phase2_reported_suite"


@pytest.fixture
def seeded(db_session: Session) -> Seeded:
    return seed_approved(db_session)


def generation_service(provider: FakeProvider) -> Any:
    from app.config import Settings
    from app.testgen.service import TestGenerationService

    return TestGenerationService(
        provider=provider, settings=Settings(_env_file=None, testgen_max_gap_fill_passes=0)
    )


def qa_case(**overrides: Any) -> dict[str, Any]:
    """A QA case on the walkthrough fixture's screen, with no new fields set."""
    base: dict[str, Any] = {
        "test_id": "QA-001",
        "title": "signs in",
        "category": "positive",
        "screen_id": "home",
        "steps": [{"action": "Enter the email", "test_data": "user@example.test"}],
        "expected_result": "The user is redirected to /dashboard.html",
        # Complete on the axes the semantic gate checks, so a test here reports
        # only the defect it is about. `test_assertions_default_to_empty_...`
        # builds its own minimal case, because that one IS about the defaults.
        "assertions": [
            {
                "assertion": "The user is redirected to /dashboard.html",
                "verification_method": "url",
            }
        ],
        "behavior_support": "derived",
        "objective": "verifies the behaviour the approved flow states for this screen",
        "application_area": "authentication",
        "test_level": "UI",
        "priority": "high",
        "risk": {
            "impact": "sign-in gates every other screen",
            "likelihood": "medium",
            "rationale": "the walkthrough records the redirect",
        },
        "source_refs": [{"segment_id": REF, "confidence": "explicit"}],
    }
    base.update(overrides)
    return base


def convert(*cases: dict[str, Any], segments: Any = None) -> Any:
    return convert_suite(
        suite_with(*cases),
        flow_with("home", screen_refs=[REF]),
        segments if segments is not None else walkthrough_segments(),
    )


# --- 1. target: a string, resolved against the evidence -----------------------


def test_a_target_is_a_string_and_only_a_string() -> None:
    """The authoritative shape. An object is refused at parse."""
    field = QATestStep.model_fields["target"]
    assert field.default is None and not field.is_required()

    step = QATestStep.model_validate({"action": "Click Save", "target": "Save"})
    assert isinstance(step.target, str)
    assert step.target == "Save"

    with pytest.raises(ValueError, match="target"):
        QATestStep.model_validate(
            {"action": "Click Save", "target": {"role": "button", "name": "Save"}}
        )
    # Blank is not a target: null says "this step acts on nothing in particular".
    with pytest.raises(ValueError):
        QATestStep.model_validate({"action": "Click Save", "target": "   "})
    assert QATestStep.model_validate({"action": "Scroll down"}).target is None


def test_a_declared_target_the_evidence_knows_becomes_the_locator() -> None:
    """The point of the field: the step says what it acts on, and is believed
    only as far as the evidence confirms it."""
    report = convert(
        qa_case(
            steps=[
                {
                    "action": "Type the address",  # prose names no control
                    "target": "Email",  # the capture recorded this one
                    "test_data": "user@example.test",
                }
            ]
        )
    )

    assert report.counts()["converted"] == 1, report.to_dict()["cases"]
    fill = report.cases[0].steps[1]
    assert fill.selector == 'role=textbox[name="Email"]'
    assert fill.source_refs, "and it cites the evidence that confirmed it"


def test_a_declared_target_wins_over_a_coincidence_in_the_prose() -> None:
    """Two controls, one named in the prose and one declared: the declaration
    is the case's own statement of intent, so it decides."""
    report = convert(
        qa_case(
            steps=[
                {
                    "action": "Click the Log in button after the Email field",
                    "target": "Log in",
                }
            ]
        )
    )

    assert report.cases[0].steps[1].selector == 'role=button[name="Log in"]'


def test_a_logical_target_is_preserved_and_reported_not_invented() -> None:
    """The case the field exists for.

    The scenario establishes a control - "the Name field in the order dialog" -
    that the evidence cannot locate. The canonical case keeps the description,
    the conversion refuses to guess a locator, and the diagnostic names what a
    human has to discover. Nothing in the artifact pretends the target is
    validated.
    """
    report = convert(
        qa_case(
            steps=[
                {
                    "action": "Enter the customer name",
                    "target": "the Name field in the order dialog",
                    "test_data": "Ada",
                }
            ]
        )
    )

    assert report.artifact(ExportTier.WITH_EXPLORATORY) == []
    outcome = report.outcomes[0]
    assert outcome.readiness is Readiness.NEEDS_INFORMATION
    problem = next(p for p in outcome.problems if p.kind is ProblemKind.MISSING_LOCATOR)
    assert "the Name field in the order dialog" in problem.detail
    assert "still needing a locator" in problem.detail
    # The canonical case is handed back whole, target included.
    assert outcome.canonical["steps"][0]["action"] == "Enter the customer name"


def test_a_selector_shaped_target_is_reported_rather_than_trusted() -> None:
    """A target names a control; a selector in that field is a fabrication risk.

    A warning, not an error: a specification that states a selector outright
    has given one, and a validator cannot tell that from an invented one.
    """
    suite = suite_with(qa_case(steps=[{"action": "Click Save", "target": "input[name='email']"}]))

    assert check_quality(suite) == [], "never blocking"
    warning = next(p for p in review_warnings(suite) if p.kind == "selector_shaped_target")
    assert warning.path == "qa[0].steps[0].target"
    assert "names what the step acts on" in warning.detail


@pytest.mark.parametrize(
    "target",
    ["Save", "Credit card:", "Total:", "Сохранить", "Next →"],
)
def test_an_ordinary_control_name_is_not_mistaken_for_a_selector(target: str) -> None:
    """Including in other scripts: the check is about shape, not vocabulary."""
    suite = suite_with(qa_case(steps=[{"action": "Click it", "target": target}]))

    assert [p.kind for p in review_warnings(suite)] == []


# --- 2. assertions: claims with a verification method -------------------------


def test_an_assertion_needs_both_of_its_fields() -> None:
    """The authoritative shape, and nothing partial."""
    assertion = CaseAssertion.model_validate(
        {"assertion": "The page shows 'Welcome'", "verification_method": "ui_text"}
    )
    assert assertion.assertion and assertion.verification_method

    for partial in (
        {"assertion": "The page shows 'Welcome'"},
        {"verification_method": "ui_text"},
        {"assertion": "", "verification_method": "ui_text"},
    ):
        with pytest.raises(ValueError):
            CaseAssertion.model_validate(partial)


def test_assertions_default_to_empty_rather_than_to_something_invented() -> None:
    """An outcome nothing can verify declares no assertion. That is the answer.

    Built from the minimum rather than from `qa_case`, which now carries an
    assertion: this is about the *schema's* default, which must stay empty so
    that nothing is invented at parse time. Generation holds its output to a
    higher bar - `check_quality(..., require_completeness=True)` - and that is a
    different question from what the contract supplies.
    """
    case = QATestCase.model_validate(
        {
            "test_id": "QA-001",
            "title": "signs in",
            "category": "positive",
            "screen_id": "home",
            "steps": [{"action": "Enter the email", "test_data": "user@example.test"}],
            "expected_result": "The user is redirected to /dashboard.html",
            "priority": "high",
        }
    )

    assert case.assertions == []


def test_two_claims_in_one_outcome_become_two_runner_assertions() -> None:
    """What prose could only imply, and the reason the field is a list.

    A single `expected_result` sentence is read once; two assertions are two
    claims, and both are checked.
    """
    report = convert(
        qa_case(
            expected_result="The user is signed in.",
            assertions=[
                {
                    "assertion": "The page shows 'Welcome back'",
                    "verification_method": "ui_text",
                },
                {
                    "assertion": "The user is redirected to /dashboard.html",
                    "verification_method": "url",
                },
            ],
        )
    )

    emitted = [expectation.to_dict() for expectation in report.cases[0].expected]
    assert emitted == [
        {"type": "text_contains", "value": "Welcome back"},
        {"type": "url_contains", "value": "/dashboard.html"},
    ]
    assert report.outcomes[0].readiness is Readiness.EXECUTION_READY


def test_an_assertion_this_runner_cannot_perform_is_reported_not_substituted() -> None:
    """The capability boundary, now stated canonically.

    A database check is a legitimate verification and this runner has none, so
    the canonical assertion is preserved, the gap is reported with the method
    the case named, and no weaker browser assertion is put in its place.
    """
    report = convert(
        qa_case(
            expected_result="The order is stored.",
            assertions=[
                {
                    "assertion": "The orders table has one new row",
                    "verification_method": "database",
                }
            ],
        )
    )

    outcome = report.outcomes[0]
    assert outcome.case is not None and outcome.case.expected == ()
    assert outcome.readiness is Readiness.EXPLORATORY, "runnable, verifies nothing"
    problem = next(p for p in outcome.problems if p.kind is ProblemKind.UNSUPPORTED_CAPABILITY)
    assert "database" in problem.detail
    assert "preserved" in problem.detail
    assert problem.blocks_execution is False


def test_a_claim_stated_twice_is_one_assertion_to_the_runner() -> None:
    """Belt and braces: the assertion and the prose outcome may agree."""
    report = convert(
        qa_case(
            expected_result="The user is redirected to /dashboard.html",
            assertions=[
                {
                    "assertion": "The user is redirected to /dashboard.html",
                    "verification_method": "url",
                }
            ],
        )
    )

    assert [e.to_dict() for e in report.cases[0].expected] == [
        {"type": "url_contains", "value": "/dashboard.html"}
    ]


def test_an_assertion_is_held_to_the_same_evidence_rules_as_the_prose() -> None:
    """No shortcut: a structured claim about text still has to quote it.

    An assertion that paraphrases rather than quotes is not more checkable for
    being in a list, so it is reported exactly as the prose form would be.
    """
    report = convert(
        qa_case(
            expected_result="A message is shown.",
            assertions=[
                {
                    "assertion": "The page shows a friendly welcome message",
                    "verification_method": "ui_text",
                }
            ],
        )
    )

    outcome = report.outcomes[0]
    assert outcome.case is not None and outcome.case.expected == ()
    assert outcome.readiness is Readiness.EXPLORATORY


# --- 3. status: not readiness, and not a result -------------------------------


def test_a_new_case_starts_not_run() -> None:
    assert QATestCase.model_validate(qa_case()).status is ExecutionStatus.NOT_RUN


def test_every_supported_status_round_trips() -> None:
    """The vocabulary, spelled as the canonical schema spells it."""
    assert {status.value for status in ExecutionStatus} == {
        "NOT_RUN",
        "PASSED",
        "FAILED",
        "BLOCKED",
        "INCONCLUSIVE",
        "AUTOMATION_ERROR",
        "ENVIRONMENT_ERROR",
    }
    for status in ExecutionStatus:
        case = QATestCase.model_validate(qa_case(status=status.value))
        assert case.status is status
        assert case.model_dump(mode="json")["status"] == status.value


@pytest.mark.parametrize("status", [s for s in ExecutionStatus if s is not ExecutionStatus.NOT_RUN])
def test_a_stored_case_may_not_claim_a_result(status: ExecutionStatus) -> None:
    """Nothing here runs a test, so nothing here may report one.

    Blocking, unlike the advisory checks: this is not a judgement about
    quality, it is a case asserting a fact that cannot have been observed.
    """
    suite = suite_with(qa_case(status=status.value))

    problem = next(p for p in check_quality(suite) if p.kind == "unfounded_execution_status")
    assert problem.path == "qa[0].status"
    assert status.value in problem.detail


def test_readiness_and_status_are_different_questions() -> None:
    """The distinction, asserted where it could actually be confused.

    A case that converts, is classified execution-ready and is exported by
    default has still been run by nobody.
    """
    report = convert(qa_case())
    outcome = report.outcomes[0]

    assert outcome.readiness is Readiness.EXECUTION_READY
    assert outcome.export_tier is ExportTier.EXECUTION_READY
    assert outcome.canonical["status"] == "NOT_RUN"
    # And no conversion vocabulary overlaps the execution one.
    assert {r.value for r in Readiness}.isdisjoint({s.value for s in ExecutionStatus})
    assert "status" not in json.dumps(report.artifact())


def test_conversion_never_writes_a_status() -> None:
    """Conversion is a read: it cannot know what running would do."""
    suite = suite_with(qa_case())
    before = suite.model_dump(mode="json")

    convert_suite(suite, flow_with("home", screen_refs=[REF]), walkthrough_segments())

    assert suite.model_dump(mode="json") == before


# --- 4. older artifacts, unchanged --------------------------------------------


def test_an_older_approved_artifact_reads_back_with_honest_defaults() -> None:
    """The historical suite has none of the three fields, and gains no claims.

    `target` is null and `assertions` empty because nothing was stored, not
    because the case had none; `status` is NOT_RUN because nobody ran it. None
    of those is a statement about information the artifact never carried.
    """
    stored = json.loads((FIXTURES / "suite.json").read_text(encoding="utf-8"))
    assert "assertions" not in stored["qa"][0], "the fixture predates the field"

    suite = TestSuite.model_validate(stored)

    for case in suite.qa:
        assert case.assertions == []
        assert case.status is ExecutionStatus.NOT_RUN
        assert all(step.target is None for step in case.steps)
        assert case.source_refs, "traceability is untouched"
        assert case.screen_id, "and so is the screen reference"


def test_converting_an_older_artifact_is_unchanged() -> None:
    """The regression that matters most: the reported suite still converts the
    same way, field-for-field, now that the new fields exist."""
    suite = TestSuite.model_validate(
        json.loads((FIXTURES / "suite.json").read_text(encoding="utf-8"))
    )
    flow = Flow.model_validate(json.loads((FIXTURES / "flow.json").read_text(encoding="utf-8")))
    segments = [
        SourceSegment.model_validate(row)
        for row in json.loads((FIXTURES / "segments.json").read_text(encoding="utf-8"))
    ]

    report = convert_suite(suite, flow, segments)

    assert report.counts() == {"converted": 3, "partial": 9, "unconvertible": 3}
    assert report.readiness_counts() == {
        "execution_ready": 3,
        "exploratory": 7,
        "needs_information": 3,
        "manual_only": 2,
    }
    assert len(report.artifact()) == 3
    assert len(report.artifact(ExportTier.WITH_EXPLORATORY)) == 10


def test_the_older_artifact_still_passes_the_quality_gate() -> None:
    """A new blocking check must not make a stored suite unapprovable."""
    suite = TestSuite.model_validate(
        json.loads((FIXTURES / "suite.json").read_text(encoding="utf-8"))
    )

    assert check_quality(suite) == []


# --- 5. the structured fields survive generation and storage ------------------


def structured_suite(seeded: Seeded) -> dict[str, Any]:
    """The fixture suite with one case carrying a target and an assertion."""
    payload = valid_suite_payload(seeded)
    payload["qa"][0]["steps"] = [
        {"action": "Enter the email", "target": "Email", "test_data": "user@example.com"},
        {"action": "Submit", "target": "Sign in"},
    ]
    payload["qa"][0]["assertions"] = [
        {
            "assertion": "The page shows 'Enter a valid email'",
            "verification_method": "ui_text",
        }
    ]
    return payload


def test_the_structured_fields_survive_generation_and_persistence(
    db_session: Session, seeded: Seeded
) -> None:
    """End to end through the real service: generated, validated, stored, read."""
    provider = FakeProvider(structured_suite(seeded))

    response = generation_service(provider).generate(db_session, project_id=seeded.project_id)

    stored = db_session.get(SuiteVersionRow, response.test_suite_version.id)
    assert stored is not None
    suite = TestSuite.model_validate(stored.artifact)
    case = suite.qa[0]
    assert [step.target for step in case.steps] == ["Email", "Sign in"]
    assert case.assertions[0].verification_method == "ui_text"
    assert case.status is ExecutionStatus.NOT_RUN
    assert case.source_refs, "traceability survives the new fields"


def test_a_generated_suite_claiming_a_result_is_refused(
    db_session: Session, seeded: Seeded
) -> None:
    """The blocking check, exercised where it actually guards something."""
    from app.core.errors import TestSuiteQualityError

    payload = valid_suite_payload(seeded)
    payload["qa"][0]["status"] = "PASSED"
    # A quality failure is repairable (one more call since M5.3), so a model
    # that repeats the claim is scripted twice and the run ends refused.
    provider = FakeProvider(payload, payload)

    with pytest.raises(TestSuiteQualityError) as exc:
        generation_service(provider).generate(db_session, project_id=seeded.project_id)

    kinds = exc.value.to_dict()["details"]["problem_kinds"]
    assert kinds == {"unfounded_execution_status": 1}
    assert provider.call_count == 2, "the correction was asked for once"


def test_the_prompt_asks_for_the_three_fields_on_evidence_terms() -> None:
    """The generator is told what they are for, and what not to put in them."""
    from app.testgen.prompt import PROMPT_VERSION, SYSTEM_PROMPT

    assert PROMPT_VERSION >= 13, "rule 28 arrived with version 13"
    rule = SYSTEM_PROMPT.split("28. **Three structured fields", 1)[1]
    assert "Never a CSS selector" in rule
    assert "`verification_method`" in rule
    # v17 reversed where an unverifiable outcome goes, and kept the reason it
    # was ever phrased that way: never invent a check. What changed is that an
    # empty list is no longer the answer - `exploratory` is - because
    # `check_quality(..., require_completeness=True)` now rejects a case that
    # asserts nothing, and a prompt telling the model to produce what the gate
    # refuses would buy a repair round every run.
    assert "Every case needs at least one" in rule
    assert "Never invent a check to fill it" in rule
    assert "`exploratory`" in rule
    assert "NOT_RUN" in rule


def test_a_target_naming_a_control_from_the_flow_is_resolvable() -> None:
    """The approved flow is a legitimate source of target names.

    A prose project has no capture, so its only control names are the flow
    elements a reviewer signed off - and a target naming one of those resolves,
    which is what makes the field useful outside a walkthrough.
    """
    flow = Flow.model_validate(
        {
            "schema_version": 1,
            "name": "Demo",
            "source_refs": [{"segment_id": REF, "confidence": "explicit"}],
            "screens": [
                {
                    "screen_id": "home",
                    "name": "Home",
                    "source_refs": [{"segment_id": REF, "confidence": "explicit"}],
                    "elements": [
                        {
                            "element_id": "notes",
                            "label": "Delivery notes",
                            "element_type": "text_input",
                            "source_refs": [{"segment_id": REF, "confidence": "explicit"}],
                        }
                    ],
                }
            ],
        }
    )
    report = convert_suite(
        suite_with(
            qa_case(
                steps=[
                    {
                        "action": "Type the instructions",
                        "target": "Delivery notes",
                        "test_data": "Leave at door",
                    }
                ]
            )
        ),
        flow,
        [segment(REF, "The screen at http://site.test/ takes delivery notes.")],
    )

    assert report.cases[0].steps[1].selector == 'role=textbox[name="Delivery notes"]'
