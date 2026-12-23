"""Reading an expected result the generator declared, without inventing one.

A canonical assertion has always carried `verification_method` — `URL`,
`UI text`, `element state` — and until now nothing read it. The conversion
inferred the kind of claim from the sentence alone, and the declared field
appeared only inside an error message saying the claim could not be expressed.

That cost whole suites. "The URL reflects the Shorts path /shorts/eGs6beEw1BE"
*declares* `URL` and *contains* a path, and the prose reader rejected it
because the sentence says "reflects" rather than "navigates to". In the stored
YouTube suite, 78 of 81 assertions were reported inexpressible while the suite
itself said which assertion to use.

**The declaration widens what is read; it never widens what is claimed.** The
value still has to come from the recording. These tests pin both halves,
because only the second one keeps the result honest:

* a declared method makes a sentence readable that the regexes miss;
* a sentence naming nothing the capture recorded still produces no assertion,
  however plainly it declares a method.

Pure: no browser, no database, no provider.
"""

from __future__ import annotations

from typing import Any

import pytest

from app.schemas.enums import SourceType
from app.schemas.flow import Flow
from app.schemas.source import SourceSegment
from app.schemas.testing import TestSuite
from app.testgen.phase2 import convert_suite
from app.testgen.phase2.intent import VerificationMethod, read_outcome, read_verification_method

SEGMENT_ID = "seg_rec001_0000"


def _ref(segment_id: str = SEGMENT_ID) -> dict[str, Any]:
    return {"segment_id": segment_id, "confidence": "explicit"}


@pytest.fixture
def recording() -> list[SourceSegment]:
    """One recorded screen: a URL, a control and a link, as a capture writes them."""
    return [
        SourceSegment(
            segment_id=SEGMENT_ID,
            text='Screen "Account" at /account. Buttons: Save changes. Links: Billing.',
            source_type=SourceType.HTML,
            ordinal=0,
            metadata={
                "input_format": "walkthrough",
                "capture_version": 1,
                "observation_index": 0,
                "observation_kind": "screen",
                "screen_key": "account",
                "url": "https://app.example.test/account",
                "control_count": 1,
                "controls": [{"role": "button", "name": "Save changes"}],
                "links": [{"role": "link", "name": "Billing"}],
            },
        )
    ]


@pytest.fixture
def flow() -> Flow:
    return Flow.model_validate(
        {
            "name": "Account",
            "description": "Account screens",
            "entry_screen_id": "account",
            "screens": [
                {
                    "screen_id": "account",
                    "name": "Account",
                    "description": "The account screen",
                    "elements": [],
                    "source_refs": [_ref()],
                }
            ],
            "source_refs": [_ref()],
        }
    )


def _case(assertion: str, method: str, *, expected: str | None = None) -> dict[str, Any]:
    return {
        "test_id": "QA-001",
        "title": "A case",
        "category": "positive",
        "screen_id": "account",
        "steps": [{"action": "Navigate to https://app.example.test/account"}],
        "expected_result": expected or assertion,
        "assertions": [{"assertion": assertion, "verification_method": method}],
        "objective": "verifies the behaviour the approved flow states for this screen",
        "application_area": "account",
        "test_level": "UI",
        "behavior_support": "derived",
        "priority": "high",
        "source_refs": [_ref()],
    }


def _convert(recording: list[SourceSegment], flow: Flow, case: dict[str, Any]) -> Any:
    suite = TestSuite.model_validate({"qa": [case], "developer": []})
    return convert_suite(suite, flow, recording).outcomes[0]


# --- reading the declaration -----------------------------------------------------------


@pytest.mark.parametrize(
    ("declared", "expected"),
    [
        ("URL", VerificationMethod.LOCATION),
        ("url", VerificationMethod.LOCATION),
        ("UI text", VerificationMethod.TEXT),
        ("element state", VerificationMethod.ELEMENT_STATE),
        ("Page Title", VerificationMethod.TITLE),
        ("manual", VerificationMethod.MANUAL),
        ("something nobody writes", VerificationMethod.UNSPECIFIED),
        (None, VerificationMethod.UNSPECIFIED),
    ],
)
def test_the_declared_method_is_read(declared: str | None, expected: VerificationMethod) -> None:
    assert read_verification_method(declared) is expected


def test_a_declaration_widens_what_the_sentence_is_read_as() -> None:
    """The exact sentence that cost 78 assertions in one suite."""
    sentence = "The URL reflects the Shorts path /shorts/eGs6beEw1BE."
    assert read_outcome(sentence).about_location is False
    assert read_outcome(sentence, declared="URL").about_location is True


def test_omitting_the_declaration_reads_exactly_as_before() -> None:
    """Every caller that passes nothing keeps the behaviour it had."""
    sentence = "The application navigates to the billing screen."
    plain = read_outcome(sentence)
    assert plain.about_location is True
    assert plain.declared is VerificationMethod.UNSPECIFIED


# --- the claims that result ---------------------------------------------------------------


def test_a_declared_url_check_becomes_a_url_assertion(
    recording: list[SourceSegment], flow: Flow
) -> None:
    """And the value it asserts is one the recorded address actually contains.

    Which *form* it takes is the evidence layer's call — an observed screen key
    wins over a path lifted from the sentence, because the key was matched
    against the URL recorded for it. What this pins is the property that makes
    the assertion worth emitting at all: it can be satisfied by the address the
    capture saw.
    """
    outcome = _convert(recording, flow, _case("The URL reflects the path /account.", "URL"))
    assert outcome.case is not None
    url_checks = [e for e in outcome.case.expected if e.type == "url_contains"]
    assert url_checks, [(e.type, e.value) for e in outcome.case.expected]
    for check in url_checks:
        assert check.value in "https://app.example.test/account", check.value
        assert check.modality.value == "browser_observed"


def test_a_url_assertion_does_not_keep_the_sentences_full_stop(
    recording: list[SourceSegment], flow: Flow
) -> None:
    """`url_contains "/account."` can never hold. A test that cannot pass is worse
    than one that was never emitted, because it reports the application as broken.
    """
    outcome = _convert(recording, flow, _case("The URL reflects the path /account.", "URL"))
    assert outcome.case is not None
    for expectation in outcome.case.expected:
        assert not expectation.value.endswith("."), expectation


def test_a_declared_state_check_names_the_recorded_control(
    recording: list[SourceSegment], flow: Flow
) -> None:
    """No quotation marks in the sentence; the literal comes from the recording."""
    outcome = _convert(
        recording, flow, _case("The Save changes button is visible.", "element state")
    )
    assert outcome.case is not None
    expectation = outcome.case.expected[0]
    assert expectation.type == "element_visible"
    assert expectation.value == "Save changes"
    assert expectation.selector == 'role=button[name="Save changes"]'
    assert expectation.modality.value == "browser_observed"


def test_the_literal_is_the_recordings_spelling_not_the_sentences(
    recording: list[SourceSegment], flow: Flow
) -> None:
    """A claim about rendered text must quote what the browser rendered."""
    outcome = _convert(recording, flow, _case("the save CHANGES button is shown", "element state"))
    assert outcome.case is not None
    assert outcome.case.expected[0].value == "Save changes"


# --- and what is still refused --------------------------------------------------------------


def test_a_sentence_naming_nothing_recorded_produces_no_assertion(
    recording: list[SourceSegment], flow: Flow
) -> None:
    """The rule the whole package rests on: never invent.

    "Promotions" is not a control this capture saw. Declaring `element state`
    says which *kind* of check was meant; it is not evidence that the element
    exists, and an assertion built on it would pass or fail against a page
    nobody observed.
    """
    outcome = _convert(recording, flow, _case("The Promotions banner is visible.", "element state"))
    assert not (outcome.case and outcome.case.expected)
    assert any(
        problem.kind.value in {"unsupported_capability", "unmappable_expected_result"}
        for problem in outcome.problems
    )


def test_a_two_letter_coincidence_does_not_ground_a_claim(
    recording: list[SourceSegment], flow: Flow
) -> None:
    """Matching is on whole words and at three characters or more.

    Without that, a control named "On" grounds a claim in any sentence
    containing the word, and the assertion checks something nobody meant.
    """
    recording[0].metadata["controls"].append({"role": "button", "name": "On"})
    outcome = _convert(
        recording, flow, _case("The banner is shown on the account screen.", "element state")
    )
    emitted = [e.value for e in outcome.case.expected] if outcome.case else []
    assert "On" not in emitted


def test_a_manual_check_is_honoured_rather_than_automated(
    recording: list[SourceSegment], flow: Flow
) -> None:
    """A case that says a person looks at it is a legitimate test, not a gap.

    Deriving an automated assertion would report a check nobody asked for as
    performed; reporting a capability gap would blame the runner for declining
    to automate what was never meant to be.
    """
    outcome = _convert(recording, flow, _case("The layout looks correct on a phone.", "manual"))
    assert not (outcome.case and outcome.case.expected)
    assert not any(
        problem.kind.value == "unsupported_capability" for problem in outcome.problems
    ), [p.kind.value for p in outcome.problems]
