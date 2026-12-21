"""An outcome's words have to come from the evidence (M5.2 / rule 27).

The gap this module exists for. Two cases of a fifteen-case suite stated an
outcome that turns on text the application shows - "Price text explicitly
mentions it includes tax", "Description states that internal storage cannot be
expanded" - while the segment each case *cites* said `includes tax` and
`internal storage cannot be expanded` in so many words. The text was available,
the cases paraphrased it, and nothing downstream could recover it: a converter
that supplied the wording itself would be inventing an assertion, so the only
honest outcome was a case that verifies nothing.

Seven more cases claimed a destination or an element state without naming the
screen the flow lists or the element it labels, which is the same defect in two
other forms.

The stage that owns all three is generation, and the fix has two halves:

* **prompt rule 27** says where an outcome's words come from - quote the text a
  cited segment carries, name a destination as the flow spells it, and claim
  only what an element's state shows.
* **`app.testgen.quality.lost_exact_text`** detects the first of those from the
  artifact plus the segments a case cites, so the rule is checked rather than
  merely stated. It is a *warning*, under the module's existing severity
  policy: the check reads a paraphrase against its evidence and cannot prove
  the case was wrong, and a finding like that must neither reject a suite nor
  spend the one repair call a run can afford.

The checks here are written against the general condition - a textual claim
whose words are demonstrably in the cited evidence - and the fixture cases
appear only as regression evidence. No provider, no network, no browser.
"""

import json
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy.orm import Session

from app.models import ProcessingRun
from app.models.artifact import TestCaseVersion as SuiteVersionRow
from app.schemas.testing import TestSuite
from app.testgen.approval_service import TestSuiteApprovalService
from app.testgen.prompt import PROMPT_VERSION, SYSTEM_PROMPT
from app.testgen.quality import (
    Severity,
    check_quality,
    lost_exact_text,
    review_warnings,
)
from tests.fakes import FakeProvider
from tests.testgen_fixtures import Seeded, seed_approved, valid_suite_payload

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "phase2_reported_suite"


def _load(name: str) -> Any:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def reported_suite() -> TestSuite:
    return TestSuite.model_validate(_load("suite.json"))


@pytest.fixture(scope="module")
def cited_text(reported_suite: TestSuite) -> dict[str, list[str]]:
    """Each case's `test_id` -> the text of the segments it cites."""
    segments = {row["segment_id"]: row["text"] for row in _load("segments.json")}
    return {
        case.test_id: [
            segments[ref.segment_id] for ref in case.source_refs if ref.segment_id in segments
        ]
        for case in reported_suite.qa
    }


@pytest.fixture
def seeded(db_session: Session) -> Seeded:
    """A project whose flow is approved: generation's happy-path starting point."""
    return seed_approved(db_session)


def approval_request(**fields: Any) -> Any:
    """An approval request, built inside a function on purpose.

    `TestSuiteApprovalRequest` is an alias of `ApprovalRequest`, and a
    module-level name beginning with "Test" makes pytest try to collect the
    model as a test class.
    """
    from app.testgen.schemas import TestSuiteApprovalRequest

    return TestSuiteApprovalRequest(**fields)


def generation_service(provider: FakeProvider) -> Any:
    """The real generation service with a scripted provider and no budget games."""
    from app.config import Settings
    from app.testgen.service import TestGenerationService

    return TestGenerationService(
        provider=provider, settings=Settings(_env_file=None, testgen_max_gap_fill_passes=0)
    )


def case_with(expected_result: str, **overrides: Any) -> Any:
    """One canonical QA case, built for whatever a test needs to say."""
    from app.schemas.testing import QATestCase

    payload: dict[str, Any] = {
        "test_id": "QA-001",
        "title": "checks an outcome",
        "category": "positive",
        "screen_id": "home",
        "steps": [{"action": "Click the Continue button"}],
        "expected_result": expected_result,
        "assertions": [
            {"assertion": "the stated outcome holds", "verification_method": "screen text"}
        ],
        "behavior_support": "derived",
        "objective": "verifies the behaviour the approved flow states for this screen",
        "application_area": "some area",
        "test_level": "UI",
        "priority": "high",
        "risk": {
            "impact": "the flow depends on it",
            "likelihood": "medium",
            "rationale": "the source states the behaviour",
        },
        "source_refs": [{"segment_id": "seg_a1b2c3_0000", "confidence": "explicit"}],
    }
    payload.update(overrides)
    return QATestCase.model_validate(payload)


# --- 1. the general condition ---------------------------------------------------
#
# Fires when, and only when, the words the outcome turns on are in the evidence
# the case itself cites. That is the line between an avoidable omission at
# generation and a limit of the source, and only the first is worth reporting.


@pytest.mark.parametrize(
    ("outcome", "evidence", "expected_phrase"),
    [
        (
            "The description states that internal storage cannot be expanded.",
            (
                "Product description The phone packs 32GB of internal storage "
                "cannot be expanded. Add to cart"
            ),
            "internal storage cannot be expanded",
        ),
        (
            "The price text mentions that it includes tax.",
            "Headings: Samsung galaxy s6, $360 *includes tax. Links: Cart",
            "includes tax",
        ),
        (
            "An error message about the expired voucher is shown.",
            ("Visible text: Checkout. This voucher has expired and cannot be applied. Continue"),
            "voucher has expired",
        ),
        (
            "The banner says the account is suspended.",
            "Banner: Your account is suspended. Contact support.",
            "account is suspended",
        ),
        (
            # The run the two share verbatim stops where they diverge, which is
            # the honest answer: "delivery slot is" is in both, "unavailable"
            # sits on the other side of it in each.
            "A notice about the unavailable delivery slot is displayed.",
            "Notice: the delivery slot is unavailable. Pick another slot.",
            "delivery slot is",
        ),
    ],
)
def test_a_textual_outcome_whose_words_are_in_the_evidence_is_reported(
    outcome: str, evidence: str, expected_phrase: str
) -> None:
    """The omission is named, and the phrase handed back is the source's own."""
    found = lost_exact_text(case_with(outcome), [evidence])

    assert found is not None, outcome
    reported_outcome, phrase = found
    assert reported_outcome == outcome
    assert phrase in evidence, "the candidate is lifted verbatim, never composed"
    assert expected_phrase in phrase, phrase


@pytest.mark.parametrize(
    ("outcome", "evidence"),
    [
        # The words are not there: the source never wrote the message down, so
        # the case is as good as it can be and there is nothing to report.
        (
            "An error message about the expired voucher is shown.",
            "Visible text: Checkout. Place order. Continue shopping.",
        ),
        # Already quoted: the case carries the text, which is all rule 27 asks.
        (
            "The page shows 'This voucher has expired'.",
            "Visible text: This voucher has expired and cannot be applied.",
        ),
        # A destination claim. Grounding it is rule 27's second clause and not
        # decidable here; quoting page text would be irrelevant to it.
        (
            "The user is redirected to /orders.",
            "Visible text: Orders. Your orders are listed here.",
        ),
        # An element-state claim, likewise.
        (
            "The Save button is visible.",
            "Buttons: Save, Cancel. Visible text: Save Cancel",
        ),
        # A single shared word is a coincidence, not a paraphrase.
        (
            "The total is recalculated.",
            "Visible text: Total. Products. Place Order.",
        ),
    ],
)
def test_nothing_is_reported_when_the_evidence_does_not_carry_the_words(
    outcome: str, evidence: str
) -> None:
    assert lost_exact_text(case_with(outcome), [evidence]) is None


def test_a_case_with_no_cited_text_is_left_alone() -> None:
    """A check that needs the source and is given none does not guess."""
    assert lost_exact_text(case_with("The description states the warranty."), []) is None


def test_the_check_is_english_shaped_like_the_rest_of_the_gate() -> None:
    """A limitation, pinned rather than hidden.

    `LANGUAGE_RULES` lets a source be in any language and asks the generator to
    keep the source's own vocabulary, so a non-English outcome is realistic.
    This check opens on an English pattern, exactly as the rest of
    `app.testgen.quality` does, so a German claim about German screen text goes
    unreported - a missed finding, never a false one. Widening it needs a
    multilingual claim vocabulary, which is a larger change than this gap
    justifies; it is listed as an open limitation instead.
    """
    evidence = "Sichtbarer Text: Hinweis zur Lieferadresse fehlt."

    assert (
        lost_exact_text(
            case_with("Die Seite zeigt einen Hinweis zur fehlenden Lieferadresse."),
            [evidence],
        )
        is None
    )
    # The same claim phrased in English, on the same evidence, is reported - so
    # what is missing is the vocabulary, not the mechanism.
    assert (
        lost_exact_text(
            case_with("The page shows a notice that the Lieferadresse fehlt."),
            [evidence],
        )
        is not None
    )


def test_a_repeated_word_is_not_two_words_in_common() -> None:
    """One coincidence seen twice is still one coincidence.

    The threshold counts *distinct* words of the outcome, so evidence that
    merely repeats a noun the outcome also uses is not treated as the text the
    case was paraphrasing.
    """
    assert (
        lost_exact_text(
            case_with("The orders page shows a message."),
            ["Orders. Your orders. More orders."],
        )
        is None
    )


def test_the_check_reads_only_the_segments_the_case_cites() -> None:
    """Another case's evidence is not this case's evidence.

    `cited_text` is per case for exactly this reason: text on a screen the case
    never cites is not text it could have quoted.
    """
    outcome = "The description states that internal storage cannot be expanded."

    assert lost_exact_text(case_with(outcome), []) is None
    assert lost_exact_text(case_with(outcome), ["internal storage cannot be expanded"]) is not None


def test_the_finding_is_a_warning_and_never_blocks_a_suite(
    reported_suite: TestSuite, cited_text: dict[str, list[str]]
) -> None:
    """A heuristic must not reject a suite or buy a provider call.

    The module's severity split is the policy: an error is a contradiction
    provable from the artifact, a warning is a signal a human should weigh.
    This check compares a paraphrase with its evidence and cannot prove the
    author was wrong, so it warns - and the blocking verdict is identical
    whether the evidence is supplied or not.
    """
    assert check_quality(reported_suite) == []
    assert check_quality(reported_suite, cited_text) == []

    warnings = review_warnings(reported_suite, cited_text)
    assert warnings, "the finding is still produced"
    assert {problem.severity for problem in warnings} == {Severity.WARNING}


# --- 2. the reported suite, as regression evidence -----------------------------


def test_the_reported_suite_loses_exactly_the_two_cases_it_lost(
    reported_suite: TestSuite, cited_text: dict[str, list[str]]
) -> None:
    """The two cases whose text was in their own cited segment, and no others.

    Precision is the property under test. Thirteen of the fifteen are silent -
    seven of them have outcomes nobody could verify from this source, and
    reporting those would be noise that teaches a reader to ignore the check.
    """
    found = {
        problem.test_id: problem
        for problem in review_warnings(reported_suite, cited_text)
        if problem.kind == "lost_exact_text"
    }

    assert sorted(found) == ["QA-PROD-002", "QA-PROD-004"]
    assert "includes tax" in found["QA-PROD-002"].detail
    assert "internal storage cannot be expanded" in found["QA-PROD-004"].detail
    for problem in found.values():
        assert problem.path.endswith("expected_result")
        assert "rule 27" in problem.detail


def test_the_candidate_phrase_comes_from_the_cited_segment(
    reported_suite: TestSuite, cited_text: dict[str, list[str]]
) -> None:
    """Nothing is composed: a reader can find the phrase in the source."""
    for problem in review_warnings(reported_suite, cited_text):
        if problem.kind != "lost_exact_text":
            continue
        phrase = problem.detail.split("cites says ", 1)[1].rsplit(". Quote", 1)[0]
        literal = phrase.strip("'\"")
        assert any(literal in text for text in cited_text[problem.test_id]), literal


def test_the_check_is_deterministic(
    reported_suite: TestSuite, cited_text: dict[str, list[str]]
) -> None:
    first = [p.to_dict() for p in review_warnings(reported_suite, cited_text)]
    second = [p.to_dict() for p in review_warnings(reported_suite, cited_text)]

    assert first == second


def test_older_callers_still_work_unchanged(reported_suite: TestSuite) -> None:
    """Backwards compatibility, which is also the compatibility story.

    `check_quality(suite)` and `review_warnings(suite)` keep their one-argument
    form, and approval calls them that way - so a suite approved before this
    check existed stays approvable, and no stored artifact changes meaning.
    """
    assert check_quality(reported_suite) == [], "still approvable"
    # It does attract *warnings* now, and that is the compatibility story
    # working rather than breaking: this stored suite carries no assertions, so
    # a reviewer is told so. Nothing blocks, so nothing it could do before has
    # stopped being possible.
    kinds = {problem.kind for problem in review_warnings(reported_suite)}
    assert "missing_assertions" in kinds
    assert all(
        problem.severity is not Severity.ERROR for problem in review_warnings(reported_suite)
    )


# --- 3. the prompt rule that prevents the omission -----------------------------


def test_rule_27_states_all_three_groundings() -> None:
    """The prompt is the half of the fix the validator cannot be.

    Only the textual clause is decidable from the artifact; a destination or an
    element-state paraphrase cannot be told from a grounded one without
    deciding what the application calls things. So the rule carries all three
    and the gate carries one, which is the division of labour this file and
    `app.testgen.quality` keep.
    """
    assert PROMPT_VERSION >= 12, "rule 27 arrived with version 12"
    assert "27." in SYSTEM_PROMPT

    rule = SYSTEM_PROMPT.split("27.", 1)[1]
    # Text: quote what the evidence carries, and never dress up a paraphrase.
    assert "quote it" in rule.lower()
    assert "paraphrase" in rule.lower()
    assert "invented" in rule.lower()
    # Destination: the flow's own spelling, or a recorded URL.
    assert "APPROVED FLOW lists it" in rule
    assert "URL a segment records" in rule
    # Element state: visibility is not proof of behaviour.
    assert "name the element as the flow labels it" in rule
    assert "not proof" in rule
    # And a route out for an outcome the evidence cannot establish.
    assert "`inferred`" in rule


def test_the_prompt_still_fits_its_size_budget() -> None:
    """Rule 27 cost 963 characters; the guard moved with it, as v9's did.

    v16 moved it again, 17,800 -> 18,900, for rule 11's category vocabulary and
    its applicability test. `test_the_prompt_did_not_grow_substantially` in
    `tests/test_testgen_both_kinds.py` carries the full reckoning; this guard
    tracks the same number so neither can drift alone.
    """
    assert len(SYSTEM_PROMPT) < 20_200


# --- 4. the warning reaches production ----------------------------------------
#
# A check nobody sees is a check nobody acts on. The generation stage is the one
# that holds both halves of this finding - `_ApprovedScope.segments` is the
# approved flow's own cited catalogue, and the suite cites segment IDs out of it
# - so that is where the evidence goes in, and the finding comes back out in the
# response and on the run record. Approval sees no segments and is unchanged.


def paraphrasing_suite(seeded: Seeded) -> dict[str, Any]:
    """A valid suite, with one case paraphrasing text its own evidence states.

    Segment 2 of the fixture says `A malformed email shows the message 'Enter a
    valid email'`. The case cites it and then describes that message instead of
    quoting it - which is the omission, in the smallest form that still passes
    every blocking gate.
    """
    payload = valid_suite_payload(seeded)
    payload["qa"][0]["expected_result"] = "The screen shows a message about the malformed email."
    payload["qa"][0]["source_refs"] = [{"segment_id": seeded.seg(2), "confidence": "explicit"}]
    return payload


def test_the_generation_response_carries_the_warning(db_session: Session, seeded: Seeded) -> None:
    """The production surface: an established response field, not a new shape."""
    provider = FakeProvider(paraphrasing_suite(seeded))

    response = generation_service(provider).generate(db_session, project_id=seeded.project_id)

    assert response.status.value == "succeeded", "a warning does not end the run"
    kinds = {warning.kind for warning in response.quality_warnings}
    assert "lost_exact_text" in kinds, response.quality_warnings
    warning = next(w for w in response.quality_warnings if w.kind == "lost_exact_text")
    assert warning.test_id == "QA-LOGI-001"
    assert warning.path.endswith("expected_result")
    assert "Enter a valid email" in warning.detail or "malformed email" in warning.detail


def test_the_warning_is_persisted_on_the_run_that_produced_it(
    db_session: Session, seeded: Seeded
) -> None:
    """A reviewer opening a stored suite can still see what the gate could not
    prove - without a migration: `input_summary` is the run's own JSONB."""
    provider = FakeProvider(paraphrasing_suite(seeded))

    response = generation_service(provider).generate(db_session, project_id=seeded.project_id)

    run = db_session.get(ProcessingRun, response.processing_run_id)
    assert run is not None
    stored = run.input_summary["quality_warnings"]
    assert [entry["kind"] for entry in stored] == ["lost_exact_text"]
    assert stored[0]["test_id"] == "QA-LOGI-001"
    assert stored[0]["severity"] == "warning"


def test_a_suite_with_nothing_to_warn_about_reports_nothing(
    db_session: Session, seeded: Seeded
) -> None:
    """No noise: the unmodified fixture suite warns about nothing at all."""
    provider = FakeProvider(valid_suite_payload(seeded))

    response = generation_service(provider).generate(db_session, project_id=seeded.project_id)

    assert response.quality_warnings == []
    run = db_session.get(ProcessingRun, response.processing_run_id)
    assert run.input_summary["quality_warnings"] == []


def test_the_warning_never_blocks_the_run_or_the_suite(db_session: Session, seeded: Seeded) -> None:
    """The severity split, asserted behaviourally rather than by source text.

    The suite is persisted, the version is created and the run succeeds - which
    is the property the source-level guard in
    `tests/test_testgen_quality_generalization.py` used to prove before
    generation legitimately began reading warnings.
    """
    provider = FakeProvider(paraphrasing_suite(seeded))

    response = generation_service(provider).generate(db_session, project_id=seeded.project_id)

    assert response.quality_warnings, "the finding was made"
    assert response.test_suite_version.version_no == 1, "and the suite was kept"
    stored = db_session.get(SuiteVersionRow, response.test_suite_version.id)
    assert stored is not None
    assert TestSuite.model_validate(stored.artifact).qa, "the artifact is intact"


def test_approval_is_unchanged_by_the_evidence_aware_check(
    db_session: Session, seeded: Seeded
) -> None:
    """The compatibility guarantee, exercised end to end.

    Approval has no segments to judge against, so it neither gains the finding
    nor rejects a suite that carries one. A suite approved before this check
    existed stays approvable, which is the whole reason the evidence argument
    is optional.
    """
    provider = FakeProvider(paraphrasing_suite(seeded))
    generated = generation_service(provider).generate(db_session, project_id=seeded.project_id)

    approved = TestSuiteApprovalService().submit_approval(
        db_session,
        project_id=seeded.project_id,
        request=approval_request(
            version_no=generated.test_suite_version.version_no,
            action="approved",
            actor="reviewer@example.test",
        ),
    )

    assert approved.approval.action.value == "approved"


# --- 5. the check reads any script ---------------------------------------------
#
# `LANGUAGE_RULES` lets a source be in any language and asks the generator to
# keep the source's own vocabulary, so a check that only worked in English
# would pass a non-English suite by failing to read it. The verbatim path needs
# no vocabulary at all: the same words in the same order in both places, folded
# through NFKC and casefold.


@pytest.mark.parametrize(
    ("language", "outcome", "evidence", "expected_phrase"),
    [
        (
            "german",
            "Die Seite zeigt den Hinweis zur fehlenden Lieferadresse.",
            "Sichtbarer Text: Hinweis zur fehlenden Lieferadresse angeben.",
            "Hinweis zur fehlenden Lieferadresse",
        ),
        (
            "greek",
            "\u0397 \u03c3\u03b5\u03bb\u03af\u03b4\u03b1 \u03b5\u03bc\u03c6\u03b1\u03bd\u03af\u03b6\u03b5\u03b9 \u03bf \u03ba\u03c9\u03b4\u03b9\u03ba\u03cc\u03c2 \u03b5\u03af\u03bd\u03b1\u03b9 \u03bb\u03ac\u03b8\u03bf\u03c2.",
            "\u039f\u03c1\u03b1\u03c4\u03cc \u03ba\u03b5\u03af\u03bc\u03b5\u03bd\u03bf: \u03bf \u03ba\u03c9\u03b4\u03b9\u03ba\u03cc\u03c2 \u03b5\u03af\u03bd\u03b1\u03b9 \u03bb\u03ac\u03b8\u03bf\u03c2.",
            # The longest run the two share, which is the more useful quote.
            "\u03bf \u03ba\u03c9\u03b4\u03b9\u03ba\u03cc\u03c2 \u03b5\u03af\u03bd\u03b1\u03b9 \u03bb\u03ac\u03b8\u03bf\u03c2",
        ),
        (
            "japanese",
            "\u30da\u30fc\u30b8\u306b\u306f \u5728\u5eab \u304c \u3042\u308a\u307e\u305b\u3093 \u3068 \u8868\u793a \u3055\u308c\u308b",
            "\u8868\u793a\u30c6\u30ad\u30b9\u30c8: \u5728\u5eab \u304c \u3042\u308a\u307e\u305b\u3093 \u3002 \u623b\u308b",
            "\u5728\u5eab \u304c \u3042\u308a\u307e\u305b\u3093",
        ),
        (
            "hindi",
            "\u092a\u0947\u091c \u092a\u0930 \u0938\u094d\u091f\u0949\u0915 \u0909\u092a\u0932\u092c\u094d\u0927 \u0928\u0939\u0940\u0902 \u0926\u093f\u0916\u0924\u093e \u0939\u0948",
            "\u0926\u093f\u0916\u093e\u0908 \u0917\u092f\u093e \u092a\u093e\u0920: \u0938\u094d\u091f\u0949\u0915 \u0909\u092a\u0932\u092c\u094d\u0927 \u0928\u0939\u0940\u0902 \u0964",
            "\u0938\u094d\u091f\u0949\u0915 \u0909\u092a\u0932\u092c\u094d\u0927 \u0928\u0939\u0940\u0902",
        ),
    ],
)
def test_a_verbatim_run_is_found_in_any_script(
    language: str, outcome: str, evidence: str, expected_phrase: str
) -> None:
    """No vocabulary, no translation, no provider: just the same words in order."""
    found = lost_exact_text(case_with(outcome), [evidence])

    assert found is not None, language
    assert found[1] == expected_phrase, found[1]
    assert found[1] in evidence, "the original evidence string, preserved"


def test_the_comparison_is_unicode_normalised_and_case_folded() -> None:
    """NFKC and casefold, which `lower` would not give.

    `STRASSE` and `strasse` are the same word under `casefold`, and a
    full-width digit is the same digit under NFKC - so a case that paraphrases
    its evidence is caught however either side happens to be encoded.
    """
    folded = lost_exact_text(
        case_with("The page shows the STRASSE field hint."),
        ["Hinweis: strasse field hint fehlt."],
    )
    assert folded is not None
    assert folded[1] == "strasse field hint"

    # NFKC: full-width characters compare equal to their ASCII forms.
    normalised = lost_exact_text(
        case_with("The summary shows Ｔｏｔａｌ １２０ ｄｕｅ."),
        ["Visible text: Total 120 due."],
    )
    assert normalised is not None
    assert normalised[1] == "Total 120 due"


@pytest.mark.parametrize(
    ("description", "outcome", "evidence"),
    [
        (
            "a data change that happens to share words",
            "The total price is recalculated after removing an item.",
            "Total price. Remove item. Place order.",
        ),
        (
            "a destination",
            "The user is redirected to /orders.",
            "Visible text: Orders. Your orders are listed here.",
        ),
        (
            "an element state",
            "The Save button is visible.",
            "Buttons: Save, Cancel. Visible text: Save Cancel",
        ),
        (
            "grammar only",
            "The record is in the system.",
            "The record is in the list of orders.",
        ),
    ],
)
def test_coincidental_overlap_is_not_a_paraphrase(
    description: str, outcome: str, evidence: str
) -> None:
    """The false positives the two thresholds exist to exclude.

    Three shared words are not enough on their own - the last case shares "the
    record is in the" and says nothing about page text - which is why the
    language-neutral path wants them consecutive *and* carrying meaning, and
    the loose path wants the outcome to have declared itself first.
    """
    assert lost_exact_text(case_with(outcome), [evidence]) is None, description
