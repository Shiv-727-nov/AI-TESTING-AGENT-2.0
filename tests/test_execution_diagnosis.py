"""Six causes, told apart - and the one that is not claimed.

`app.execution.diagnosis` exists because "no element matches
`role=button[name="PricePrice filter"]`" was the entire report for nine
different problems in the Airbnb run `2193343b-225e-4c23-9840-1bea9044afee`.
The fix is different for each of them: a malformed name needs the capture
re-recorded, a control thirty-eight interactions deep needs the case to perform
the steps that reveal it, and an element missing from the accessibility tree
needs somebody to look at the screenshot.

The cases below are built from **synthetic accessibility evidence**: segment
metadata in the shape `app.ingestion.walkthrough` writes, and runner payloads
in the shape `app.execution.contract` reads. No browser, no database, no
network - the whole point of the module being pure.

The last section is the one to read first: `ACCESSIBLE_NAME_MISMATCH` is *not*
inferred from a result that says nothing about it, and
`test_an_absent_element_is_not_reported_as_a_name_mismatch` is what keeps it
that way.
"""

from __future__ import annotations

from typing import Any

import pytest

from app.execution.contract import CaseResult
from app.execution.diagnosis import (
    ControlEvidence,
    FailureCause,
    diagnose,
    malformed_name,
    observed_controls,
    parse_role_name,
)
from app.execution.mapping import map_result
from app.schemas.enums import ExecutionStatus, FailureClassification

# --- helpers ------------------------------------------------------------------


def _segment(segment_id: str, **metadata: Any) -> Any:
    """A `SourceSegment`-shaped object with only what the index reads."""

    class Segment:
        pass

    segment = Segment()
    segment.segment_id = segment_id
    segment.metadata = metadata
    return segment


def _result(
    *,
    steps: list[dict[str, Any]],
    kind: str = "automation_error",
    code: str = "locator_not_found",
) -> CaseResult:
    failed = next(step for step in steps if step.get("status") != "passed")
    return CaseResult.read(
        {
            "test_id": "QA-001",
            "status": "failed",
            "steps": steps,
            "error": failed.get("error"),
            "failure": {
                "kind": kind,
                "code": code,
                "step": failed["step"],
                "selector": failed.get("selector"),
            },
            "runner_contract_version": 2,
        }
    )


def _locator_miss(selector: str) -> CaseResult:
    return _result(
        steps=[
            {"step": "1", "action": "goto", "status": "passed"},
            {
                "step": "2",
                "action": "click",
                "status": "failed",
                "kind": "automation_error",
                "code": "locator_not_found",
                "selector": selector,
                "error": f"no element matches '{selector}' on this page",
            },
        ]
    )


GOTO_THEN_CLICK = {
    "id": "QA-001",
    "url": "https://example.test/",
    "steps": [{"action": "goto", "value": "https://example.test/"}],
    "expected": [{"type": "text_contains", "value": "Done"}],
}


# --- 1. a name no browser can compute -----------------------------------------


@pytest.mark.parametrize(
    ("name", "fragment"),
    [
        ("HomesHomes", "'Homes' is immediately repeated"),
        ("PricePrice filter", "'Price' is immediately repeated"),
        ("Type of placeType of place filter", "'Type of place' is immediately repeated"),
        ("GuestsAdd guests", "'Guests' and 'Add guests' run together"),
        ("WhenAdd dates", "'When' and 'Add dates' run together"),
    ],
)
def test_the_names_from_the_failed_run_are_recognised_as_malformed(
    name: str, fragment: str
) -> None:
    """Each of these was carried faithfully from a capture and matched nothing."""
    assert fragment in malformed_name(name)


@pytest.mark.parametrize(
    "name",
    [
        "Homes",
        "Price filter",
        "Guests Add guests",
        "Log in or sign up",
        "Languages & currency",
        "Add to wishlist: Cottage in Yelagiri",
        "Phone number or email",
        "",
    ],
)
def test_a_name_a_browser_does_compute_is_not_called_malformed(name: str) -> None:
    """The names the fixed recorder produces, none of which may be flagged."""
    assert malformed_name(name) == ""


#: Names a page may legitimately hold that the two signatures must stay silent
#: about. Grouped by *why* each would be a false positive, because the point is
#: the defect class and not these particular strings.
LEGITIMATE_NAMES = [
    # A repeated word, which is the thing the prefix rule must never
    # de-duplicate. Every one of these survives because the repeat has a
    # separator, which is exactly what the defect lacks.
    "Bora Bora",
    "New York, New York",
    "Walla Walla",
    "Baden-Baden",
    "Pago Pago",
    "Sing Sing",
    "Save Save",
    "Hotels in Baden-Baden",
    # A word that is its own first half doubled. Lowercase and space-free, so
    # `_repeat_is_label_shaped` declines them; a control label is neither.
    "cancan",
    "murmur",
    "tartar",
    "bonbon",
    "pawpaw",
    # Camel-cased product names, which match `_RUN_TOGETHER` on their own and
    # are the largest false-positive class there is. `YouTube` is not
    # hypothetical: the capture investigated beside this one is YouTube Music.
    "YouTube",
    "eBay",
    "iPhone",
    "iPad",
    "macOS",
    "eBook",
    "FedEx",
    "PayPal",
    "YouTube Music",
    "Open in YouTube Music",
    "Play on YouTube",
    # A camel-cased name standing at the end of a longer one, which the "the
    # name continues past the joined token" half of `_spans_words` covers.
    "MasterCard",
    "LinkedIn",
    "Sign in with LinkedIn",
]


@pytest.mark.parametrize("name", LEGITIMATE_NAMES)
def test_a_name_a_page_may_really_hold_is_not_called_malformed(name: str) -> None:
    """The repeated-word and camel-case classes, not just four known strings.

    A hit here is reported to a reviewer as "the capture has to be
    re-recorded", so a false positive sends someone to re-record a capture
    that is correct. Both signatures are therefore qualified, and this is the
    boundary: a repeat with a separator, a lowercase doubled syllable, and a
    camel-cased word are all names a browser can compute.
    """
    assert malformed_name(name) == "", (
        f"{name!r} is a name a page may legitimately hold, and reporting it as "
        f"malformed tells someone to re-record a capture that is fine"
    )


def test_two_single_word_labels_run_together_are_not_claimed() -> None:
    """The deliberate gap, pinned so it is a decision and not an oversight.

    `SaveCancel` really might be two buttons misread into one - but it is
    indistinguishable by shape from a product called `SaveCancel`, so nothing
    is claimed. Such a case falls through to `ELEMENT_ABSENT`, which states
    what is known: the selector matched nothing.
    """
    assert malformed_name("SaveCancel") == ""

    diagnosis = diagnose(
        _locator_miss('role=button[name="SaveCancel"]'), dispatched=GOTO_THEN_CLICK
    )

    assert diagnosis is not None
    assert diagnosis.cause is FailureCause.ELEMENT_ABSENT


def test_the_run_together_signature_needs_a_phrase_on_one_side() -> None:
    """What separates the defect from a brand: a block child is a label.

    `Guests` above `Add guests` concatenates into a name whose right side is a
    phrase. `YouTube Music` has its space outside the joined word, so the
    boundary itself joins two parts of one word.
    """
    assert "run together" in malformed_name("GuestsAdd guests")
    assert "run together" in malformed_name("EnglishUnited States")
    # `You` is three characters, so the joined token is not two labels.
    assert malformed_name("YouTube Music") == ""
    # And a camel-cased token with nothing after it is a name, whatever its
    # parts measure.
    assert malformed_name("MasterCard") == ""


def test_a_recorded_cross_screen_fact_outranks_a_name_signature() -> None:
    """Evidence beats shape - but only the half of it that is a fact.

    A camel-cased name the capture observed *on another screen* is a name the
    page really has, so the diagnosis is where the case looked, not how the
    name is spelled. The signature is still reported in the evidence, so the
    override is visible rather than silent.
    """
    observed = {
        ("button", "PlayPause toggle"): ControlEvidence(
            screen_keys=frozenset({"watch"}), segment_ids=("seg_0007",)
        )
    }

    diagnosis = diagnose(
        _locator_miss('role=button[name="PlayPause toggle"]'),
        dispatched=GOTO_THEN_CLICK,
        canonical={"screen_id": "home"},
        observed=observed,
    )

    assert diagnosis is not None
    assert diagnosis.cause is FailureCause.WRONG_SCREEN
    assert "only on screen(s) watch" in diagnosis.detail
    assert any("name_signature_not_applied" in item for item in diagnosis.evidence)


def test_a_reveal_position_does_not_outrank_a_name_signature() -> None:
    """The other half, which must *not* override - and why.

    A misread name is observed at some position on the screen it was misread
    from, so `first_position > 0` is true of the defect as often as of a real
    late-revealed control. Letting it win would have reclassified all four
    Airbnb malformed names as `WRONG_SCREEN` and sent nobody to the recorder.
    """
    observed = {
        ("button", "PricePrice filter"): ControlEvidence(
            screen_keys=frozenset({"home"}), segment_ids=("seg_0028",), first_position=4
        )
    }

    diagnosis = diagnose(
        _locator_miss('role=button[name="PricePrice filter"]'),
        dispatched=GOTO_THEN_CLICK,
        canonical={"screen_id": "home"},
        observed=observed,
    )

    assert diagnosis is not None
    assert diagnosis.cause is FailureCause.MALFORMED_LOCATOR


def test_a_malformed_name_is_reported_rather_than_rewritten() -> None:
    """The detail says what to fix; it never offers a corrected selector.

    Rewriting it would be a guess: `PricePrice filter` and `Price filter` are
    not distinguishable from a name a page really has.
    """
    diagnosis = diagnose(
        _locator_miss('role=button[name="PricePrice filter"]'),
        dispatched=GOTO_THEN_CLICK,
    )

    assert diagnosis is not None
    assert diagnosis.cause is FailureCause.MALFORMED_LOCATOR
    assert "the capture has to be re-recorded" in diagnosis.detail
    assert 'role=button[name="Price filter"]' not in diagnosis.detail


def test_a_css_selector_carries_no_name_and_is_not_diagnosed_by_one() -> None:
    assert parse_role_name("#submit") is None
    assert parse_role_name('role=button[name="Save"]') == ("button", "Save")
    assert parse_role_name('role=button[name="He said \\"hi\\""]') == (
        "button",
        'He said "hi"',
    )


# --- 2. a control the case asked for in a state it does not reach --------------


def test_a_control_observed_only_on_another_screen_is_a_wrong_screen() -> None:
    observed = observed_controls(
        [
            _segment(
                "seg_0000",
                observation_kind="screen",
                screen_key="checkout",
                controls=[{"role": "button", "name": "Place order"}],
            )
        ]
    )

    diagnosis = diagnose(
        _locator_miss('role=button[name="Place order"]'),
        dispatched=GOTO_THEN_CLICK,
        canonical={"screen_id": "home"},
        observed=observed,
    )

    assert diagnosis is not None
    assert diagnosis.cause is FailureCause.WRONG_SCREEN
    assert "only on screen(s) checkout" in diagnosis.detail
    assert "segment=seg_0000" in diagnosis.evidence


def test_a_control_revealed_by_earlier_interactions_is_a_wrong_screen() -> None:
    """The QA-008 shape: the menu has to be opened before the button exists."""
    observed = observed_controls(
        [
            _segment(
                "seg_0000",
                observation_kind="screen",
                screen_key="homes",
                controls=[{"role": "button", "name": "Main navigation menu"}],
            ),
            _segment(
                "seg_0001",
                observation_kind="action",
                screen_key="homes",
                target_role="button",
                target_name="Main navigation menu",
            ),
            _segment(
                "seg_0002",
                observation_kind="action",
                screen_key="homes",
                target_role="button",
                target_name="Languages & currency",
            ),
        ]
    )

    assert observed[("button", "Main navigation menu")].first_position == 0
    assert observed[("button", "Languages & currency")].first_position == 1

    diagnosis = diagnose(
        _locator_miss('role=button[name="Languages & currency"]'),
        dispatched=GOTO_THEN_CLICK,
        canonical={"screen_id": "homes"},
        observed=observed,
    )

    assert diagnosis is not None
    assert diagnosis.cause is FailureCause.WRONG_SCREEN
    assert "after 1 interaction(s)" in diagnosis.detail
    assert "segment=seg_0002" in diagnosis.evidence


def test_a_control_present_when_the_screen_loaded_is_not_a_wrong_screen() -> None:
    """Position zero is the state a plain navigation reaches, so nothing is claimed."""
    observed = observed_controls(
        [
            _segment(
                "seg_0000",
                observation_kind="screen",
                screen_key="home",
                controls=[{"role": "button", "name": "Log in or sign up"}],
            )
        ]
    )

    diagnosis = diagnose(
        _locator_miss('role=button[name="Log in or sign up"]'),
        dispatched=GOTO_THEN_CLICK,
        canonical={"screen_id": "home"},
        observed=observed,
    )

    assert diagnosis is not None
    assert diagnosis.cause is FailureCause.ELEMENT_ABSENT


# --- 3. absent from the tree, which is not absent from the page ----------------


def test_an_unmatched_locator_says_accessibility_tree_rather_than_page() -> None:
    """The distinction a screenshot of the failed run makes visible.

    Every one of the nine cases photographed a page with an open promotional
    modal. A control that is rendered and visible is still unmatched while the
    rest of the document is `aria-hidden`, and a report that said "the element
    is not on the page" would have sent a reviewer to look for a product bug.
    """
    diagnosis = diagnose(
        _locator_miss('role=button[name="Log in or sign up"]'),
        dispatched=GOTO_THEN_CLICK,
    )

    assert diagnosis is not None
    assert diagnosis.cause is FailureCause.ELEMENT_ABSENT
    assert "accessibility tree" in diagnosis.detail
    assert "not the same as the element being absent from the page" in diagnosis.detail


def test_an_absent_element_is_not_reported_as_a_name_mismatch() -> None:
    """The cause this module refuses to claim, and says why.

    Telling "there is no such element" from "there is one, named differently"
    needs the count of elements with that role alone. The runner reports the
    count that matched the whole selector, which is zero for both.
    """
    diagnosis = diagnose(
        _locator_miss('role=button[name="Submit order"]'), dispatched=GOTO_THEN_CLICK
    )

    assert diagnosis is not None
    assert diagnosis.cause is not FailureCause.ACCESSIBLE_NAME_MISMATCH
    assert "the runner contract does not report" in diagnosis.detail


def test_a_selector_matching_several_elements_is_a_name_mismatch() -> None:
    """The one shape the contract *does* settle: the name identifies no one control."""
    result = _result(
        steps=[
            {"step": "1", "action": "goto", "status": "passed"},
            {
                "step": "2",
                "action": "click",
                "status": "failed",
                "kind": "automation_error",
                "code": "locator_ambiguous",
                "selector": 'role=button[name="Next"]',
                "error": "3 elements match",
            },
        ],
        code="locator_ambiguous",
    )

    diagnosis = diagnose(result, dispatched=GOTO_THEN_CLICK)

    assert diagnosis is not None
    assert diagnosis.cause is FailureCause.ACCESSIBLE_NAME_MISMATCH


# --- 4. navigation ------------------------------------------------------------


def test_a_failed_navigation_step_is_a_navigation_failure() -> None:
    result = _result(
        steps=[
            {
                "step": "1",
                "action": "goto",
                "status": "failed",
                "kind": "environment_error",
                "code": "navigation_failed",
                "error": "net::ERR_NAME_NOT_RESOLVED",
            }
        ],
        kind="environment_error",
        code="navigation_failed",
    )

    diagnosis = diagnose(result, dispatched=GOTO_THEN_CLICK)

    assert diagnosis is not None
    assert diagnosis.cause is FailureCause.NAVIGATION_FAILED
    assert "https://example.test/" in diagnosis.detail


def test_a_url_expectation_that_did_not_hold_is_a_navigation_failure() -> None:
    """QA-004's shape: the tab was clicked and the application did not move."""
    dispatched = {
        **GOTO_THEN_CLICK,
        "expected": [{"type": "url_contains", "value": "/homes"}],
    }
    result = _result(
        steps=[
            {"step": "1", "action": "goto", "status": "passed"},
            {"step": "2", "action": "click", "status": "passed"},
            {
                "step": "Expected 1",
                "action": "assert",
                "status": "failed",
                "kind": "assertion_failed",
                "code": "assertion_failed",
                "error": "the URL does not contain '/homes'",
            },
        ],
        kind="assertion_failed",
        code="assertion_failed",
    )

    diagnosis = diagnose(result, dispatched=dispatched)

    assert diagnosis is not None
    assert diagnosis.cause is FailureCause.NAVIGATION_FAILED


# --- 5. an assertion, and whether it judged the case's objective ---------------


def _assertion_failure(
    step: str, action: str, error: str, *, selector: str | None = None
) -> CaseResult:
    return _result(
        steps=[
            {"step": "1", "action": "goto", "status": "passed"},
            {
                "step": step,
                "action": action,
                "status": "failed",
                "kind": "assertion_failed",
                "code": "assertion_failed",
                "error": error,
                **({"selector": selector} if selector else {}),
            },
        ],
        kind="assertion_failed",
        code="assertion_failed",
    )


#: The shape an inspection takes when the action and the expected result name
#: the one control: the step checks it, and the claim says the same thing.
CLEARANCE = 'role=link[name="Clearance"]'
INSPECTION = {
    "id": "QA-007",
    "url": "https://example.test/",
    "steps": [
        {"action": "goto", "value": "https://example.test/"},
        {"action": "assert", "selector": CLEARANCE},
    ],
    "expected": [{"type": "element_visible", "value": "Clearance", "selector": CLEARANCE}],
}


def test_the_case_s_own_expected_result_failing_is_a_product_defect() -> None:
    """The one shape that is a defect report, and it stays one."""
    result = _assertion_failure("Expected 1", "assert", "the text 'Done' is not on the page")

    verdict = map_result(result, dispatched=GOTO_THEN_CLICK)

    assert verdict.status is ExecutionStatus.FAILED
    assert verdict.classification is FailureClassification.PRODUCT_DEFECT
    assert verdict.diagnosis is not None
    assert verdict.diagnosis.cause is FailureCause.ASSERTION_FAILED
    assert verdict.diagnosis.objective_unverified is False


def test_a_mid_case_inspection_failing_is_not_reported_as_a_product_defect() -> None:
    """QA-002's shape, and the reason this module exists.

    The failing check came from a *step* - "Locate the 'Check out homes in
    Yelagiri' section" - and the case's own expected result, "7 of 9 items
    showing", was never evaluated. Calling that a product defect reports a
    judgement nobody made.
    """
    result = _assertion_failure(
        "2", "assert", "the text 'Check out homes in Yelagiri' is not on the page"
    )

    verdict = map_result(result, dispatched=GOTO_THEN_CLICK)

    assert verdict.status is ExecutionStatus.FAILED
    assert verdict.classification is FailureClassification.INCONCLUSIVE
    assert verdict.diagnosis is not None
    assert verdict.diagnosis.objective_unverified is True
    assert "never evaluated" in verdict.diagnosis.detail
    assert "expected result was never evaluated" in verdict.qualification


def test_a_case_whose_whole_verification_is_one_step_is_unaffected() -> None:
    """A case carrying no `expected` verifies in that step, so it is its verdict.

    `app.execution.mapping._verified` counts such a step as a verified
    assertion; downgrading its failure would make the two disagree about the
    same case.
    """
    dispatched = {**GOTO_THEN_CLICK, "expected": []}
    result = _assertion_failure("2", "assert", "the text 'Welcome' is not on the page")

    verdict = map_result(result, dispatched=dispatched)

    assert verdict.status is ExecutionStatus.FAILED
    assert verdict.classification is FailureClassification.PRODUCT_DEFECT
    assert verdict.diagnosis is not None
    assert verdict.diagnosis.objective_unverified is False


def test_a_step_that_is_the_expected_result_judges_the_objective() -> None:
    """The step and the claim are one check, so failing it is the verdict.

    `tests/execution_local_fixtures.py` QA-007 against the real fixture page:
    the hidden "Clearance" link resolves, `is_visible()` is false, and the
    case's expected result - `element_visible` on that same selector - is what
    just failed. Calling it "a check on the way" reported no judgement at all
    about a defect the run had in fact found.
    """
    result = _assertion_failure(
        "2", "assert", f"the element {CLEARANCE!r} is not visible", selector=CLEARANCE
    )

    verdict = map_result(result, dispatched=INSPECTION)

    assert verdict.status is ExecutionStatus.FAILED
    assert verdict.classification is FailureClassification.PRODUCT_DEFECT
    assert verdict.diagnosis is not None
    assert verdict.diagnosis.objective_unverified is False
    assert "expected result was evaluated" in verdict.diagnosis.detail


@pytest.mark.parametrize(
    ("selector", "expected", "why"),
    [
        (
            'role=link[name="Cart"]',
            [{"type": "element_visible", "value": "Clearance", "selector": CLEARANCE}],
            "a different control, so the claim is still unevaluated",
        ),
        (
            CLEARANCE,
            [{"type": "text_contains", "value": "Clearance", "selector": CLEARANCE}],
            "a text claim, which a bare visibility check does not decide",
        ),
        (
            CLEARANCE,
            [
                {"type": "element_visible", "value": "Clearance", "selector": CLEARANCE},
                {"type": "url_contains", "value": "clearance"},
            ],
            "one of two claims, so the other never ran",
        ),
        (
            None,
            [{"type": "element_visible", "value": "Clearance", "selector": CLEARANCE}],
            "a step with no selector names nothing to match against",
        ),
    ],
)
def test_a_step_that_checks_something_else_leaves_the_objective_unverified(
    selector: str | None, expected: list[dict[str, Any]], why: str
) -> None:
    """The rule is narrow: same selector, same property, or it does not apply."""
    dispatched = {**INSPECTION, "expected": expected}
    result = _assertion_failure("2", "assert", "the check did not hold", selector=selector)

    verdict = map_result(result, dispatched=dispatched)

    assert verdict.status is ExecutionStatus.FAILED
    assert verdict.classification is FailureClassification.INCONCLUSIVE, why
    assert verdict.diagnosis is not None
    assert verdict.diagnosis.objective_unverified is True, why


# --- 6. the verdict is unchanged, and a caller with no context still works -----


def test_a_passing_case_is_not_diagnosed() -> None:
    result = CaseResult.read(
        {
            "test_id": "QA-001",
            "status": "passed",
            "steps": [{"step": "Expected 1", "action": "assert", "status": "passed"}],
            "runner_contract_version": 2,
        }
    )

    assert diagnose(result) is None
    assert map_result(result).diagnosis is None


def test_a_caller_with_no_context_gets_a_cause_rather_than_a_worse_verdict() -> None:
    """Every argument is optional; fewer of them means fewer causes, not wrong ones."""
    result = _locator_miss('role=button[name="Languages & currency"]')

    without = map_result(result)
    assert without.status is ExecutionStatus.AUTOMATION_ERROR
    assert without.classification is FailureClassification.LOCATOR_ISSUE
    assert without.diagnosis is not None
    assert without.diagnosis.cause is FailureCause.ELEMENT_ABSENT


def test_the_diagnosis_travels_in_the_verdict_payload() -> None:
    verdict = map_result(_locator_miss('role=tab[name="HomesHomes"]'), dispatched=GOTO_THEN_CLICK)

    payload = verdict.to_dict()

    assert payload["status"] == ExecutionStatus.AUTOMATION_ERROR.value
    assert payload["failure_classification"] == FailureClassification.LOCATOR_ISSUE.value
    assert payload["diagnosis"]["cause"] == FailureCause.MALFORMED_LOCATOR.value
    assert payload["diagnosis"]["objective_unverified"] is True
    assert 'selector=role=tab[name="HomesHomes"]' in payload["diagnosis"]["evidence"]


def test_a_source_with_no_capture_metadata_contributes_no_evidence() -> None:
    """A specification or a transcript has no controls, and claims none."""
    assert observed_controls([_segment("seg_0000", page=1)]) == {}
    assert observed_controls([]) == {}


def test_control_evidence_defaults_name_nothing() -> None:
    evidence = ControlEvidence()

    assert evidence.screen_keys == frozenset()
    assert evidence.first_position == 0
