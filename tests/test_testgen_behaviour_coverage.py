"""Does the suite test the constraints, or only confirm them? (section 6)

The defect these tests were written against, measured before it was fixed: a
suite of ten QA cases, **every one `positive`**, generated against a flow
declaring an email-format validation, a password-length validation and a
lockout rule, passed every gate - size, traceability, screen coverage,
quality - with `status: succeeded`, `traceability.ok: True` and
`quality_warnings: []`. Nothing in the pipeline could say that the three
constraints the flow declares had no case trying to break them.

`coverage_report` could not say it either, and that is the subtlety worth
recording. It establishes coverage **by citation**, so a happy-path case citing
the segment a validation cites marks that validation covered. Citation proves a
case was written *about* a thing; it cannot prove the case *probes* it.
`app.testgen.analysis.behaviour_coverage` asks the narrower question, and
`app.testgen.quality.behaviour_coverage_warnings` turns it into a finding.

**These are warnings, deliberately.** Whether a missing probe is worth writing
is a coverage judgement, and section 6 is explicit that a finding a human must
weigh is a valid outcome. So the tests below pin both halves: the finding is
raised, *and* the suite is still generated, persisted and left reviewable. A
gate that rejected here would throw away a paid call over something it cannot
prove is wrong.

No provider is called: `FakeProvider` only, no key, no network.
"""

import uuid
from typing import Any

from sqlalchemy.orm import Session

from app.models.processing import ProcessingRun
from app.schemas.enums import QATestCategory
from app.schemas.flow import Flow
from app.schemas.testing import TestSuite
from app.testgen.analysis import PROBING_CATEGORIES, behaviour_coverage
from app.testgen.quality import Severity, behaviour_coverage_warnings
from tests.testgen_fixtures import (
    FIXTURE_SCREEN_IDS,
    Seeded,
    approved_flow_data,
    developer_cases,
    explicit,
    generate_suite,
    seed_approved,
    valid_suite_payload,
)

# --- fixtures of this module's own ------------------------------------------------


def fixture_flow() -> Flow:
    """The seeded flow as a `Flow`: two validations and one screen rule."""
    return Flow.model_validate(approved_flow_data(lambda n: f"seg_abc123_{n:04d}"))


def qa_case(
    screen_id: str,
    index: int,
    *,
    category: str = "positive",
    segment: str,
    test_type: list[str] | None = None,
) -> dict[str, Any]:
    case: dict[str, Any] = {
        "test_id": f"QA-{screen_id[:4].upper()}-{index:03d}",
        "title": f"{screen_id} case {index}",
        "category": category,
        "screen_id": screen_id,
        "steps": [{"action": "Enter email", "test_data": "user@example.com"}],
        "expected_result": f"The {screen_id} outcome {index} is shown",
        "assertions": [
            {"assertion": "the stated outcome holds", "verification_method": "screen text"}
        ],
        "behavior_support": "derived",
        "objective": "verifies the behaviour the approved flow states for this screen",
        "application_area": "some area",
        "test_level": "UI",
        "priority": "medium",
        # Required-and-nullable in the generation contract: the key is always
        # present, and null is correct for a case that owes no risk.
        "risk": None,
        "source_refs": [explicit(segment)],
    }
    if test_type is not None:
        case["test_type"] = test_type
    return case


def all_positive_payload(s: Seeded) -> dict[str, Any]:
    """Ten happy paths and two unit tests that probe nothing the flow declares.

    The developer cases are re-pointed at segment 5, which no validation and no
    rule cites, so this payload probes *none* of the three constraints. The
    fixture's own developer cases deliberately do probe two of them - see
    `test_a_unit_test_probing_a_validation_closes_the_finding`.
    """
    qa = [
        qa_case(screen_id, i + 1, segment=s.seg((i % 5) + 1))
        for screen_id in FIXTURE_SCREEN_IDS
        for i in range(5)
    ]
    developer = developer_cases(s, count=2)
    for case in developer:
        case["source_refs"] = [explicit(s.seg(5))]
    return {"qa": qa, "developer": developer}


# --- the analysis ----------------------------------------------------------------


def test_an_all_positive_suite_probes_none_of_the_declared_constraints() -> None:
    """The measured defect, as a property of the artifact pair."""
    flow = fixture_flow()
    suite = TestSuite.model_validate(all_positive_payload(_FakeSeeded()))

    report = behaviour_coverage(suite, flow)

    assert report.ok is False
    assert len(report.behaviours) == 3, "two element validations and one rule"
    assert {b.behaviour_id for b in report.unprobed} == {
        "login/email#format",
        "login/password#length",
        "lockout",
    }


def test_the_fixture_suite_probes_every_constraint() -> None:
    """No false positives on a suite that does the work.

    `valid_suite_payload` carries validation, negative, edge and business_rule
    cases, so a check that flagged it would be noise rather than signal.
    """
    report = behaviour_coverage(
        TestSuite.model_validate(valid_suite_payload(_FakeSeeded())), fixture_flow()
    )

    assert report.ok is True
    assert report.unprobed == ()


def test_a_flow_declaring_no_constraints_yields_no_findings() -> None:
    """Nothing is forced on a flow that gives no basis for it.

    The guardrail is explicit that categories must not be mechanically forced
    into every application, so a flow with no validations and no rules is not a
    gap - there is nothing to probe, and `ok` says so.
    """
    data = approved_flow_data(lambda n: f"seg_abc123_{n:04d}")
    for screen in data["screens"]:
        screen["rules"] = []
        for element in screen["elements"]:
            element["validations"] = []
    data["rules"] = []
    bare = Flow.model_validate(data)

    report = behaviour_coverage(TestSuite.model_validate(all_positive_payload(_FakeSeeded())), bare)

    assert report.behaviours == ()
    assert report.ok is True
    assert (
        behaviour_coverage_warnings(
            TestSuite.model_validate(all_positive_payload(_FakeSeeded())), bare
        )
        == []
    )


def test_a_unit_test_probing_a_validation_closes_the_finding() -> None:
    """A developer case counts, because that is where rule 6 sends a validator.

    The fixture's first two developer cases assert `validateEmail('x') is
    False` and `is_long_enough('1234567') is False`, citing the segments the two
    element validations cite. Those are the probes; requiring a QA case as well
    would report a gap a unit test has closed.
    """
    s = _FakeSeeded()
    payload = all_positive_payload(s)
    payload["developer"] = developer_cases(s, count=2)  # back to their own citations

    report = behaviour_coverage(TestSuite.model_validate(payload), fixture_flow())

    probed = {b.behaviour_id: b.probed_by for b in report.behaviours}
    assert probed["login/email#format"] == ("UT-001",)
    assert probed["login/password#length"] == ("UT-002",)
    # The lockout rule cites segment 4, which neither unit test cites.
    assert probed["lockout"] == ()


def test_a_probing_case_citing_the_wrong_segment_does_not_count() -> None:
    """Grounded in citation, not in the category label alone.

    A case may be marked `negative` and be about something else entirely. The
    traceability contract is what ties a case to the constraint it tests, so
    the category alone cannot close a finding.
    """
    s = _FakeSeeded()
    payload = all_positive_payload(s)
    # A real negative case, but about segment 5 - not the lockout rule's segment.
    payload["qa"].append(qa_case("login", 9, category="negative", segment=s.seg(5)))

    report = behaviour_coverage(TestSuite.model_validate(payload), fixture_flow())

    assert "lockout" in {b.behaviour_id for b in report.unprobed}


def test_a_secondary_test_type_counts_as_a_probe() -> None:
    """Section 9 lets a case carry several categories; all of them count.

    `test_type` must include the primary `category` - the schema enforces that
    - so the case below is `functional` first and `business_rule` as well. The
    primary category alone would not close the finding, which is the point.
    """
    s = _FakeSeeded()
    payload = all_positive_payload(s)
    payload["qa"].append(
        qa_case(
            "login",
            9,
            category="functional",
            segment=s.seg(4),
            test_type=["functional", "business_rule"],
        )
    )

    report = behaviour_coverage(TestSuite.model_validate(payload), fixture_flow())

    assert "lockout" not in {b.behaviour_id for b in report.unprobed}


def test_positive_and_functional_are_not_probing_categories() -> None:
    """The distinction the whole check rests on, stated once."""
    assert QATestCategory.POSITIVE not in PROBING_CATEGORIES
    assert QATestCategory.FUNCTIONAL not in PROBING_CATEGORIES
    for category in (
        QATestCategory.NEGATIVE,
        QATestCategory.VALIDATION,
        QATestCategory.EDGE,
        QATestCategory.BUSINESS_RULE,
    ):
        assert category in PROBING_CATEGORIES


def test_a_behaviour_citing_nothing_falls_back_to_its_screen() -> None:
    """A finding no case could satisfy would be noise, not a signal.

    A flow may state a validation without evidence. Matching by citation is then
    impossible, so a probing case on that screen counts instead - and the
    finding says as much when there is none.
    """
    data = approved_flow_data(lambda n: f"seg_abc123_{n:04d}")
    data["screens"][0]["elements"][0]["validations"][0]["source_refs"] = []
    flow = Flow.model_validate(data)
    s = _FakeSeeded()

    without = behaviour_coverage(TestSuite.model_validate(all_positive_payload(s)), flow)
    assert "login/email#format" in {b.behaviour_id for b in without.unprobed}
    finding = next(
        w
        for w in behaviour_coverage_warnings(
            TestSuite.model_validate(all_positive_payload(s)), flow
        )
        if w.test_id == "login/email#format"
    )
    assert "cites no segment" in finding.detail

    payload = all_positive_payload(s)
    payload["qa"].append(qa_case("login", 9, category="validation", segment=s.seg(5)))
    with_probe = behaviour_coverage(TestSuite.model_validate(payload), flow)
    assert "login/email#format" not in {b.behaviour_id for b in with_probe.unprobed}


# --- the findings ----------------------------------------------------------------


def test_every_finding_is_a_warning_and_names_what_would_close_it() -> None:
    """Actionable for a reviewer or a repair round, and never blocking."""
    problems = behaviour_coverage_warnings(
        TestSuite.model_validate(all_positive_payload(_FakeSeeded())), fixture_flow()
    )

    assert len(problems) == 3
    for problem in problems:
        assert problem.severity is Severity.WARNING
        assert problem.kind == "unprobed_behaviour"
        assert problem.path.startswith("flow.")
        assert problem.detail
    lockout = next(p for p in problems if p.test_id == "lockout")
    assert "business_rule" in lockout.detail, "says which categories would close it"
    assert "Account locks for 15 minutes after 5 failures" in lockout.detail


# --- through the real service ----------------------------------------------------


def test_generation_reports_the_unprobed_constraints(db_session: Session) -> None:
    """End to end: the finding the pipeline previously could not make."""
    seeded = seed_approved(db_session)

    response = generate_suite(db_session, seeded, all_positive_payload(seeded))

    kinds = [warning.kind for warning in response.quality_warnings]
    assert kinds == ["unprobed_behaviour"] * 3
    assert {w.test_id for w in response.quality_warnings} == {
        "login/email#format",
        "login/password#length",
        "lockout",
    }


def test_the_finding_does_not_block_the_suite(db_session: Session) -> None:
    """A warning is not a gate: the suite is still generated and persisted.

    This is the half that keeps the severity honest. The run succeeds, the
    version is written and the cases are all there, so a reviewer decides what
    the missing probes are worth - which is what section 6 asks for and what
    C-10 does *not* ask to be rejected, the suite being neither invalid nor
    partial.
    """
    seeded = seed_approved(db_session)

    response = generate_suite(db_session, seeded, all_positive_payload(seeded))

    assert response.status == "succeeded"
    assert response.traceability.ok is True
    assert response.test_suite_version.version_no == 1
    assert response.test_suite_version.qa_count == 10
    assert response.test_suite_version.developer_count == 2
    # And still pinned to the approved flow it was generated against.
    assert response.flow_version_no == 1


def test_a_suite_that_probes_everything_warns_about_nothing(
    db_session: Session,
) -> None:
    """No regression for the suite the rest of the suite generates."""
    seeded = seed_approved(db_session)

    response = generate_suite(db_session, seeded, valid_suite_payload(seeded))

    assert [w.kind for w in response.quality_warnings] == []


def test_the_findings_are_stored_with_the_run(db_session: Session) -> None:
    """A reviewer opening a stored suite sees what the gate could not prove."""
    seeded = seed_approved(db_session)

    response = generate_suite(db_session, seeded, all_positive_payload(seeded))

    run = db_session.get(ProcessingRun, response.processing_run_id)
    assert run is not None
    stored = run.input_summary["quality_warnings"]
    assert [w["kind"] for w in stored] == ["unprobed_behaviour"] * 3
    assert all(w["severity"] == "warning" for w in stored)


# --- a seeded-like stand-in for the pure tests -----------------------------------


class _FakeSeeded:
    """Just the `seg` of `Seeded`, so the pure tests need no database."""

    def seg(self, ordinal: int) -> str:
        return f"seg_abc123_{ordinal:04d}"

    @property
    def project_id(self) -> uuid.UUID:  # pragma: no cover - never read here
        raise AssertionError("the pure tests do not touch a project")
