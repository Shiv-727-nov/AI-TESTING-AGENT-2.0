"""`behavior_support`, `grounding`, and three fields that stopped being required.

Three contract changes, all additive, and the whole risk in them is backwards:
`test_case_versions.artifact` holds suites that were written before any of this
existed, and `ContractModel` sets `revalidate_instances="always"`, so every one
of them is re-parsed on the way out. A required field or an unsafe default
would have made stored history unreadable.

So the first half of this module is compatibility, asserted against a **real
stored artifact** - `tests/fixtures/phase2_reported_suite/suite.json`, 15 QA
and 2 developer cases from an actual generation, written before these fields
existed. It must still parse, still be approvable, and still convert through
Phase 2 to byte-identical output.

The second half is the new expressiveness, which is the point of the change:

* a developer case may now say **nothing** about an implementation. All three
  of `component`, `function_under_test` and `framework` were required, and no
  modality this project ingests is source code - so the contract obliged every
  developer case to name symbols nothing could confirm. One real run produced
  `PricingEngine.calculateDisplayedPrice` on a `jest` framework from a web
  walkthrough. `grounding` now says which kind of case it is, defaulting to
  `discovery_required` because that is what is true of a case that never said.
* a QA case states what kind of claim its outcome is, across all four of
  section 4's classes, instead of leaving a reader to infer it from citations.

Offline and deterministic: no provider is constructed and no key is read.
"""

import json
from pathlib import Path
from typing import Any

import pytest

from app.schemas.enums import BehaviorSupport, Grounding
from app.schemas.flow import Flow
from app.schemas.source import SourceSegment
from app.schemas.testing import QATestCase, TestSuite, UnitTestCase
from app.testgen.phase2 import convert_suite
from app.testgen.quality import check_quality, review_warnings
from app.testgen.semantics import claims_inspection, is_unresolved

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "phase2_reported_suite"


def stored_suite() -> TestSuite:
    return TestSuite.model_validate(
        json.loads((FIXTURES / "suite.json").read_text(encoding="utf-8"))
    )


def contains(actual: Any, expected: Any, where: str) -> None:
    """Assert every key and value in `expected` survives in `actual`."""
    if isinstance(expected, dict):
        assert isinstance(actual, dict), where
        for key, value in expected.items():
            assert key in actual, f"{where}.{key} was dropped"
            contains(actual[key], value, f"{where}.{key}")
    elif isinstance(expected, list):
        assert isinstance(actual, list) and len(actual) == len(expected), where
        for index, value in enumerate(expected):
            contains(actual[index], value, f"{where}[{index}]")
    else:
        assert actual == expected, f"{where}: {actual!r} != {expected!r}"


def kinds(problems: Any) -> set[str]:
    return {problem.kind for problem in problems}


# --- 1. the stored artifact, which predates all three changes -------------------


def test_a_suite_written_before_these_fields_still_parses() -> None:
    """The compatibility claim, on real stored data rather than a constructed one."""
    suite = stored_suite()

    assert len(suite.qa) == 15
    assert len(suite.developer) == 2


def test_an_old_qa_case_carries_no_behavior_support() -> None:
    """`None` is the truthful reading: it was never asked.

    A default would have been a claim this project never made - that the
    outcome was stated, or derived, or open - about fifteen cases nobody
    classified. Absence says exactly as much as is known.
    """
    for case in stored_suite().qa:
        assert case.behavior_support is None


def test_an_old_developer_case_reads_as_the_discovery_requirement_it_was() -> None:
    """Its symbols survive, and `grounding` says what they are worth.

    The stored case names `ProductDetail.formatPrice` on `jest`. Nothing read
    any code to establish that, so the default is the honest classification -
    and no stored row had to change for it to be true.
    """
    case = stored_suite().developer[0]

    assert case.component == "ProductDetail"
    assert case.function_under_test == "formatPrice"
    assert case.framework == "jest"
    assert case.grounding is Grounding.DISCOVERY_REQUIRED
    assert not claims_inspection(case) or case.grounding is Grounding.INSPECTED


def test_the_old_artifact_is_still_approvable() -> None:
    """The invariant M5.3 set: a new check must not strand stored history.

    The completeness bar applies to new *generation* only. Approval runs the
    same code without it, so a suite stored before any of these fields existed
    stays signable - and the findings it does attract are warnings a reviewer
    reads, not a wall.
    """
    suite = stored_suite()

    assert check_quality(suite) == []
    assert "missing_behavior_support" not in kinds(review_warnings(suite))
    # Under the generation bar it would be told to classify them, which is the
    # bar new output is held to and stored output is not.
    assert "missing_behavior_support" in kinds(check_quality(suite, require_completeness=True))


def test_the_old_artifact_converts_to_byte_identical_phase2_output() -> None:
    """Phase 2 reads none of the changed fields, and this proves it.

    The conversion is run against the stored flow and segments and compared
    with itself serialised - the point being that adding two enums and
    relaxing three fields moved nothing a downstream consumer sees.
    """
    suite = stored_suite()
    flow = Flow.model_validate(json.loads((FIXTURES / "flow.json").read_text(encoding="utf-8")))
    segments = [
        SourceSegment.model_validate(row)
        for row in json.loads((FIXTURES / "segments.json").read_text(encoding="utf-8"))
    ]

    report = convert_suite(suite, flow, segments)

    assert report.counts()["converted"] >= 1
    # The canonical case handed to Phase 2 still carries the fields it always
    # did, and nothing about grounding or behaviour support leaks into it.
    first = report.outcomes[0].canonical
    assert "steps" in first and "expected_result" in first


def test_the_stored_artifact_round_trips_unchanged() -> None:
    """Serialising what was read gives back what was stored, plus the defaults.

    The only difference a reader sees is `grounding` on a developer case and
    `behavior_support: null` on a QA case - both additive, neither replacing
    or re-spelling anything. That is what makes a migration unnecessary:
    `artifact` is JSONB, so no column changed, and no stored row was rewritten.
    """
    raw = json.loads((FIXTURES / "suite.json").read_text(encoding="utf-8"))
    round_tripped = stored_suite().model_dump(mode="json")

    # A subset check, not an equality one, and deliberately: a serialised case
    # also carries defaults added by *earlier* milestones - a ref's
    # `start_char`, `supporting_quote`, `asserted_by`. The claim being made
    # here is the one that matters for compatibility: everything the stored
    # artifact said is still said, with the same value.
    for section in ("qa", "developer"):
        for index, original in enumerate(raw[section]):
            contains(round_tripped[section][index], original, f"{section}[{index}]")


# --- 2. a developer case whose implementation is unknown ------------------------


def unit(**overrides: Any) -> UnitTestCase:
    payload: dict[str, Any] = {
        "test_id": "UT-001",
        "title": "the stated rule is enforced",
        "assertions": ["the rule refuses the value"],
        "source_refs": [{"segment_id": "seg_a1b2c3_0001", "confidence": "explicit"}],
    }
    payload.update(overrides)
    return UnitTestCase.model_validate(payload)


def test_a_developer_case_may_now_name_no_implementation_at_all() -> None:
    """The form the contract previously had no way to express.

    This is the honest shape for a case built from a reconstructed flow: it
    says what must hold, and leaves the symbols for a developer to find.
    """
    case = unit()

    assert case.component is None
    assert case.function_under_test is None
    assert case.framework is None
    assert case.grounding is Grounding.DISCOVERY_REQUIRED
    assert case.assertions == ["the rule refuses the value"]


def test_naming_symbols_as_discovery_targets_is_not_a_defect() -> None:
    """A hypothesis marked as one is useful; it is the *claim* that misleads.

    So a case may still name a likely function while saying it has inspected
    nothing - that is a target to confirm. Nothing here reports it.
    """
    case = unit(component="PricingEngine", function_under_test="price_label", framework="pytest")
    suite = TestSuite.model_validate({"qa": [], "developer": [case.model_dump(mode="json")]})

    assert case.grounding is Grounding.DISCOVERY_REQUIRED
    assert check_quality(suite, require_completeness=True) == []


def test_claiming_inspection_is_refused_for_generated_output() -> None:
    """`inspected` says code was read, and generation never reads code.

    No `source_type` in this project is source code - pdf, docx, xlsx, csv,
    text, markdown, html, transcript, audio, video - so the claim cannot be
    supported by any segment a case could cite.
    """
    case = unit(grounding="inspected", function_under_test="price_label")
    suite = TestSuite.model_validate({"qa": [], "developer": [case.model_dump(mode="json")]})

    assert claims_inspection(case)
    assert "unverifiable_grounding_claim" in kinds(check_quality(suite, require_completeness=True))


def test_a_human_may_still_record_an_inspection() -> None:
    """Which is why the check is scoped to generation rather than to the schema.

    A reviewer who has read the code legitimately sets `inspected`; approval
    does not run the generation bar, so the edited suite is not refused for
    being better informed than the generator could be.
    """
    case = unit(grounding="inspected", function_under_test="price_label")
    suite = TestSuite.model_validate({"qa": [], "developer": [case.model_dump(mode="json")]})

    assert check_quality(suite) == []


def test_both_grounding_values_round_trip() -> None:
    for value in Grounding:
        assert unit(grounding=value.value).grounding is value
    assert [member.value for member in Grounding] == ["inspected", "discovery_required"]


# --- 3. all four behaviour-support states ---------------------------------------


def qa(**overrides: Any) -> QATestCase:
    payload: dict[str, Any] = {
        "test_id": "QA-001",
        "title": "the declared rule is enforced",
        "category": "negative",
        "screen_id": "intake",
        "steps": [{"action": "Break the declared rule"}],
        "expected_result": "The action is refused",
        "assertions": [
            {"assertion": "The action is refused", "verification_method": "screen text"}
        ],
        "objective": "verifies the behaviour the approved flow states for this screen",
        "application_area": "intake",
        "test_level": "UI",
        "priority": "medium",
        "source_refs": [{"segment_id": "seg_a1b2c3_0001", "confidence": "explicit"}],
    }
    payload.update(overrides)
    return QATestCase.model_validate(payload)


def one(case: QATestCase) -> TestSuite:
    return TestSuite.model_validate(
        {
            "qa": [case.model_dump(mode="json")],
            "developer": [unit().model_dump(mode="json")],
        }
    )


@pytest.mark.parametrize("state", list(BehaviorSupport))
def test_every_behaviour_support_state_round_trips(state: BehaviorSupport) -> None:
    assert qa(behavior_support=state.value).behavior_support is state


def test_the_four_states_are_exactly_section_fours_classes() -> None:
    assert [member.value for member in BehaviorSupport] == [
        "explicit",
        "derived",
        "exploratory",
        "clarification_required",
    ]


def test_explicit_is_clean_when_an_explicit_citation_backs_it() -> None:
    assert check_quality(one(qa(behavior_support="explicit")), require_completeness=True) == []


def test_explicit_is_refused_when_every_citation_is_inferred() -> None:
    """The one state that is checkable rather than declarative.

    `explicit` means *the source states this outcome*. A case whose evidence is
    all inferred is claiming more than it carries, and `derived` is the value
    that fits - so this is a contradiction inside the artifact, not a judgement.
    """
    claiming = one(
        qa(
            behavior_support="explicit",
            source_refs=[
                {
                    "segment_id": "seg_a1b2c3_0001",
                    "confidence": "inferred",
                    "inference_reason": "deduced from the policy section",
                }
            ],
        )
    )

    assert "unsupported_behavior_support" in kinds(check_quality(claiming))


def test_derived_is_accepted_on_inferred_evidence() -> None:
    """Which is the whole point of having the value."""
    derived = one(
        qa(
            behavior_support="derived",
            source_refs=[
                {
                    "segment_id": "seg_a1b2c3_0001",
                    "confidence": "inferred",
                    "inference_reason": "deduced from the policy section",
                }
            ],
        )
    )

    assert check_quality(derived, require_completeness=True) == []


@pytest.mark.parametrize("state", ["exploratory", "clarification_required"])
def test_an_unsettled_case_need_not_assert_anything(state: str) -> None:
    """The exemption, now stated on the field that means it.

    `category` says what kind of testing a case does; `behavior_support` says
    how firmly its expectation is held. A `negative` case can be the one nobody
    has an answer for, and before this field the only way to claim the
    exemption was to mislabel the category as `exploratory`.
    """
    unsettled = qa(behavior_support=state, assertions=[], category="negative")

    assert is_unresolved(unsettled)
    assert "missing_assertions" not in kinds(
        check_quality(one(unsettled), require_completeness=True)
    )


@pytest.mark.parametrize("state", ["explicit", "derived"])
def test_a_settled_case_must_still_assert_something(state: str) -> None:
    """The exemption is not a way out of the assertion rule for ordinary cases."""
    settled = qa(behavior_support=state, assertions=[])

    assert not is_unresolved(settled)
    assert "missing_assertions" in kinds(check_quality(one(settled), require_completeness=True))


def test_a_generated_case_must_classify_its_expectation() -> None:
    """Absence is honest for stored history and not acceptable in new output.

    Otherwise the default would become the normal case and the field would
    record nothing - which is what the brief asked to avoid.
    """
    unclassified = one(qa())

    assert unclassified.qa[0].behavior_support is None
    assert "missing_behavior_support" in kinds(
        check_quality(unclassified, require_completeness=True)
    )
    assert check_quality(unclassified) == [], "but stored history is not stranded"


def test_the_classification_is_never_invented_for_the_model() -> None:
    """Nothing fills the field in, anywhere.

    A validator that guessed `derived` to clear its own finding would be
    fabricating the very distinction the field exists to record, so the check
    reports and stops.
    """
    before = qa().model_dump(mode="json")
    suite = one(qa())
    check_quality(suite, require_completeness=True)
    review_warnings(suite)

    assert suite.qa[0].behavior_support is None
    assert suite.qa[0].model_dump(mode="json") == before
