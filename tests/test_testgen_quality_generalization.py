"""The quality gate as a *general* contract, not a ShopSphere repair (M6).

`tests/test_testgen_quality.py` proves the gate catches the defects one real
ShopSphere run produced. That is a regression suite, and on its own it leaves
the important question unasked: do the rules hold on an application this
repository has never seen?

This module asks it. Every suite below comes from a domain the project has no
connection to — SaaS subscription billing, a hospital records system, retail
banking, CI/CD, warehouse logistics, an insurance claims desk — and is built
from raw dicts rather than the ShopSphere fixtures, so nothing here can pass
by accident of shared vocabulary.

What it pins:

*The rules are composed, not enumerated.* The state-dependency check used to
carry a list of twelve named business scenarios. A "suspended subscription" or
an "archived repository" is the same defect as a "locked account", and the
tests below prove it is now caught as one. Adding coverage is adding a word to
a vocabulary, which is what makes the next unfamiliar domain cheap.

*No rule reads a test ID or a ShopSphere name.* Asserted directly: renaming
every identifier in a suite must not move a single verdict.

*Equivalent content gets an equivalent verdict whatever produced it.* A
requirement that arrived as a PDF, a Hinglish voice note, a Tamil transcript
or a Playwright walkthrough converges on one `TestSuite`, and the gate sees
only that.

*Conservatism is a feature.* A validator that rejects correct work is worse
than one that misses a defect, because the first teaches people to bypass it.
Half of what follows is false-positive defence: legitimate null `test_data`,
negative-input cases, outcome words in `expected_result`, and prose in a
script the rules cannot read.

Pure: no database, no provider, no HTTP, no LLM.
"""

from typing import Any

import pytest

from app.schemas.testing import TestSuite
from app.testgen.quality import (
    QualityProblem,
    Severity,
    check_quality,
    review_warnings,
    state_dependency,
)

SEG = "seg_9a4e21_0001"
SEG_B = "seg_9a4e21_0002"


# --- builders, deliberately domain-free ------------------------------------------


def ref(segment_id: str = SEG) -> dict[str, Any]:
    return {"segment_id": segment_id, "confidence": "explicit", "inference_reason": None}


def qa(
    test_id: str,
    title: str,
    *,
    steps: list[dict[str, Any]],
    expected: str = "The confirmation banner shows the reference number ABC-1.",
    screen: str = "some-screen",
    preconditions: list[str] | None = None,
    category: str = "positive",
) -> dict[str, Any]:
    return {
        "test_id": test_id,
        "title": title,
        "category": category,
        "screen_id": screen,
        "preconditions": preconditions or [],
        "steps": steps,
        "expected_result": expected,
        # Carried by default so a case built here is *otherwise* clean: these
        # tests assert which kinds fire for one specific defect, so every other
        # gate - the semantic-completeness one included - must be satisfied.
        "assertions": [{"assertion": expected, "verification_method": "screen text"}],
        "behavior_support": "derived",
        "objective": "verifies the behaviour the approved flow states for this screen",
        "application_area": "some area",
        "test_level": "UI",
        "priority": "medium",
        "source_refs": [ref()],
    }


def unit(
    test_id: str,
    title: str,
    *,
    assertions: list[str],
    setup: list[str] | None = None,
    mocks: list[str] | None = None,
    component: str = "SomeService",
    function: str = "doWork",
) -> dict[str, Any]:
    return {
        "test_id": test_id,
        "title": title,
        "component": component,
        "function_under_test": function,
        "framework": "pytest",
        "file_path_hint": None,
        "setup": setup or [],
        "assertions": assertions,
        "mocks_needed": mocks or [],
        "screen_id": None,
        "source_refs": [ref()],
    }


def step(action: str, test_data: str | None = None) -> dict[str, Any]:
    return {"action": action, "test_data": test_data}


def problems_for(
    qa_cases: list[dict[str, Any]] | None = None,
    developer: list[dict[str, Any]] | None = None,
) -> list[QualityProblem]:
    suite = TestSuite.model_validate({"qa": qa_cases or [], "developer": developer or []})
    return check_quality(suite)


def kinds_for(**kwargs: Any) -> list[str]:
    return [problem.kind for problem in problems_for(**kwargs)]


# --- 1. the state rule generalizes to domains this repo has never seen -----------

#: Each entry is (label, requirement phrasing) from an unrelated application.
#: None of these nouns or states appeared in the enumerated list the rule
#: replaced, and none of them is a commerce term.
UNFAMILIAR_STATE_DEPENDENCIES = [
    ("saas billing", "Open the account page for a suspended subscription"),
    ("version control", "Push a commit to an archived repository"),
    ("identity", "Call the admin API with a revoked token"),
    ("banking", "Request a transfer from a frozen account"),
    ("insurance", "Reopen a cancelled policy"),
    ("logistics", "Scan a parcel on an undeliverable shipment"),
    ("ci", "Re-run a failed pipeline"),
    ("content", "Open the editor for an unpublished document"),
    ("support", "Add a reply to a closed ticket"),
    ("licensing", "Activate a feature with an expired licence"),
    ("storage", "Download a quarantined file"),
    ("telecom", "Place a call from a throttled device"),
    ("records", "Amend a record on a deleted profile"),
    ("marketplace ops", "Approve a payout for a blacklisted vendor"),
]


@pytest.mark.parametrize(("label", "action"), UNFAMILIAR_STATE_DEPENDENCIES)
def test_an_unfamiliar_domain_state_still_needs_a_reproducible_route(
    label: str, action: str
) -> None:
    """The point of composing the rule instead of listing scenarios.

    Not one of these states was in the twelve-entry list the check used to
    carry, and no code was added for any of them: a state qualifier landing on
    a stateful entity is the defect, whatever the industry.
    """
    assert state_dependency(action, supplies_a_value=False) is not None, label

    assert kinds_for(qa_cases=[qa("T-1", "Some case", steps=[step(action)])]) == [
        "unreproducible_precondition"
    ], label


@pytest.mark.parametrize(("label", "action"), UNFAMILIAR_STATE_DEPENDENCIES)
def test_naming_the_fixture_satisfies_the_rule_in_every_domain(label: str, action: str) -> None:
    """And the fix is the same everywhere: say how the state is produced.

    One rule, one remedy. A reviewer who has learned it on one application
    does not have to learn it again on the next.
    """
    case = qa(
        "T-1",
        "Some case",
        steps=[step(action)],
        preconditions=["A test fixture seeds the record in that state via the admin API."],
    )

    assert kinds_for(qa_cases=[case]) == [], label


@pytest.mark.parametrize(
    "mechanism",
    [
        "A fixture seeds the row.",
        "The harness creates it through the test-only API.",
        "A factory builds the record.",
        "The dependency is replaced with a stub.",
        "A mock reports that state.",
        "The state is simulated by the test double.",
        "Seeded by a database migration in the test environment.",
        "`subscription_factory` produces it.",
        "Configured in the sandbox before the run.",
    ],
)
def test_any_named_mechanism_satisfies_the_rule(mechanism: str) -> None:
    """The rule asks that a mechanism be named, not that it be named one way.

    A validator that accepted only the word "fixture" would be a style guide,
    and people would write the word without the fixture.
    """
    case = qa(
        "T-1",
        "Suspended subscription is read-only",
        steps=[step("Open a suspended subscription")],
        preconditions=[mechanism],
    )

    assert kinds_for(qa_cases=[case]) == []


def test_a_developer_case_in_an_unfamiliar_domain_must_build_its_state() -> None:
    case = unit(
        "U-1",
        "Archived repository rejects pushes",
        component="RepositoryService",
        function="push",
        assertions=["assert result.rejected is True"],
    )

    assert kinds_for(developer=[case]) == ["unreproducible_precondition"]

    fixed = {**case, "mocks_needed": ["`repository_factory` builds an archived repo"]}
    assert kinds_for(developer=[fixed]) == []


# --- 2. false positives, which are the expensive failure -------------------------


@pytest.mark.parametrize(
    "action",
    [
        "Click Continue",
        "Submit the form",
        "Open the dashboard",
        "Navigate to the summary page",
        "Press the back button",
        "Scroll to the footer",
        "Log out",
        "Refresh the page",
        "Confirm the dialog",
    ],
)
def test_a_click_or_navigation_step_needs_no_test_data(action: str) -> None:
    """Acceptance criterion: valid null-data actions are accepted.

    A click consumes nothing. Demanding `test_data` here would make the gate
    noise, and noise is what gets a gate switched off.
    """
    assert kinds_for(qa_cases=[qa("T-1", "A case", steps=[step(action)])]) == []


@pytest.mark.parametrize(
    "action",
    [
        "Enter the subscriber email",
        "Fill in the claim amount",
        "Type the patient identifier",
        "Upload the policy document",
    ],
)
def test_a_data_dependent_step_with_nothing_defined_anywhere_is_rejected(
    action: str,
) -> None:
    """The other half of the same criterion: genuinely incomplete data fails.

    No value in the step, none inline, none in `preconditions` — the case
    cannot be executed as written, in any domain.
    """
    assert kinds_for(qa_cases=[qa("T-1", "A case", steps=[step(action)])]) == ["missing_test_data"]


@pytest.mark.parametrize(
    ("action", "data"),
    [
        ("Enter an invalid policy number", "not-a-policy"),
        ("Enter an incorrect PIN", "0000"),
        ("Type a malformed IBAN", "GB00BARC2"),
        ("Provide a wrong verification code", "123456"),
        ("Enter a non-existent patient id", "P-000000"),
        ("Supply a missing mandatory field", "(left blank deliberately)"),
    ],
)
def test_a_negative_input_case_is_not_mistaken_for_a_state_dependency(
    action: str, data: str
) -> None:
    """The false positive the possessive and value-shaped guards exist to stop.

    "Invalid", "wrong" and "malformed" describe the string the tester types,
    not a state the system has to be put into. An earlier version of the rule
    demanded a fixture for "enter a different confirm password", which is
    exactly the kind of wrong answer that discredits a validator.
    """
    case = qa("T-1", "Rejects bad input", steps=[step(action, data)], category="negative")

    assert "unreproducible_precondition" not in kinds_for(qa_cases=[case])


def test_a_different_value_is_not_another_partys_data() -> None:
    """Ownership needs a possessive. "A different password" owns nothing."""
    assert state_dependency("Enter a different confirm password", supplies_a_value=True) is None
    assert state_dependency("Enter a different passcode", supplies_a_value=False) is None
    # ... while genuine cross-tenant access still is a state dependency.
    assert state_dependency("Open another user's invoice", supplies_a_value=False)
    assert state_dependency("Fetch a second customer's record", supplies_a_value=False)


@pytest.mark.parametrize(
    "expected",
    [
        "The subscription status changes to suspended and a banner says 'Billing paused'.",
        "HTTP 409 is returned with code SUBSCRIPTION_SUSPENDED.",
        "The claim total is 1250.00 and the audit log records the adjustment.",
        "The pipeline is marked failed and the commit status turns red.",
        "The account is locked and the user sees 'Too many attempts'.",
    ],
)
def test_a_precise_expected_result_is_never_called_vague(expected: str) -> None:
    """Outcome words in a precise sentence must not trip the vague check.

    The patterns are anchored to the whole string for this reason: "the
    account is locked" as an *outcome* is a real assertion, and the same words
    as a *precondition* are what the state rule looks at.
    """
    case = qa("T-1", "A case", steps=[step("Click Save")], expected=expected)

    assert kinds_for(qa_cases=[case]) == []


def test_an_outcome_state_does_not_demand_a_fixture() -> None:
    """A case that *causes* a lockout is not one that *requires* a locked account."""
    case = qa(
        "T-1",
        "Repeated failures lock the account",
        steps=[step("Submit the wrong password six times", "wrong-pass")],
        expected="The account is locked and a generic error is shown.",
        category="negative",
    )

    assert kinds_for(qa_cases=[case]) == []


# --- 3. one verdict per content, whatever the source type ------------------------

#: The same requirement as it would arrive from four adapters. The wording
#: differs the way real sources differ; the normalized requirement does not.
EQUIVALENT_SOURCES = {
    "pdf_specification": "Enter the registered email address",
    "english_transcript": "Enter the registered email address",
    "hinglish_voice_note": "Registered email address daalo",
    "playwright_walkthrough": "Fill input#email with the registered email address",
}


@pytest.mark.parametrize("origin", sorted(EQUIVALENT_SOURCES))
def test_equivalent_content_gets_the_same_verdict_whatever_produced_it(
    origin: str,
) -> None:
    """Acceptance criterion 3, stated as a test rather than as a comment.

    Each phrasing describes one data-dependent step with no value defined, so
    each must fail the same way. The gate takes a `TestSuite` and cannot see
    the adapter, which is the structural reason this holds — but a structural
    guarantee still deserves a behavioural test.
    """
    action = EQUIVALENT_SOURCES[origin]

    assert kinds_for(qa_cases=[qa("T-1", "Sign in", steps=[step(action)])]) == [
        "missing_test_data"
    ], origin


@pytest.mark.parametrize("origin", sorted(EQUIVALENT_SOURCES))
def test_the_same_fix_clears_the_verdict_for_every_source(origin: str) -> None:
    action = EQUIVALENT_SOURCES[origin]
    case = qa("T-1", "Sign in", steps=[step(action, "member@test.invalid")])

    assert kinds_for(qa_cases=[case]) == [], origin


# --- 4. languages: read what you can, decline the rest ---------------------------


@pytest.mark.parametrize(
    "action",
    [
        "Email address daalo",
        "Password likho",
        "OTP bharo",
        "Naya pata type karo",
        "Form bhejo",
    ],
)
def test_transliterated_hinglish_data_verbs_are_recognized(action: str) -> None:
    """Hinglish is Latin script, so the rules can honestly read it.

    This pipeline ingests Hinglish QA sessions, and a gate that silently had
    no opinion on half of them would be reporting a pass it never checked.
    """
    assert kinds_for(qa_cases=[qa("T-1", "A case", steps=[step(action)])]) == [
        "missing_test_data"
    ], action


@pytest.mark.parametrize(
    "action",
    [
        "பதிவுசெய்யப்பட்ட மின்னஞ்சலை உள்ளிடவும்",  # Tamil
        "पंजीकृत ईमेल दर्ज करें",  # Devanagari
        "নিবন্ধিত ইমেল লিখুন",  # Bengali
    ],
)
def test_a_script_the_rules_cannot_read_gets_no_verdict(action: str) -> None:
    """Silence, not a guess, and not a false pass dressed up as a check.

    The prose vocabularies are Latin-script. Rather than concluding "no verb
    matched, therefore fine" by accident, `_is_readable` makes the abstention
    deliberate: the case is left for human review. Asserted here so the
    abstention cannot be removed without someone noticing.
    """
    assert kinds_for(qa_cases=[qa("T-1", "ஒரு வழக்கு", steps=[step(action)])]) == [], action


def test_structural_checks_still_apply_to_non_latin_prose() -> None:
    """Abstaining on language is not abstaining on everything.

    A placeholder left in an assertion, or a symbol nothing defines, is a
    contradiction *within the artifact* — decidable without reading a word of
    the surrounding language.
    """
    case = unit(
        "U-1",
        "தசம கணிதம்",
        assertions=["assertEquals(expectedTotal, முடிவு)"],
    )

    assert kinds_for(developer=[case]) == ["undefined_expected_value"]

    case_with_todo = unit("U-2", "தசம கணிதம்", assertions=["assert total == TODO"])
    assert "placeholder_expected_value" in kinds_for(developer=[case_with_todo])


def test_a_non_latin_expected_result_is_not_called_vague() -> None:
    case = qa(
        "T-1",
        "A case",
        steps=[step("Click Save")],
        expected="கட்டணம் வெற்றிகரமாக முடிந்தது என்ற செய்தி காட்டப்படும்",
    )

    assert kinds_for(qa_cases=[case]) == []


# --- 5. no rule depends on an identifier or on this project ----------------------


def test_renaming_every_identifier_changes_no_verdict() -> None:
    """Acceptance criterion 5, enforced rather than asserted in prose.

    Test IDs, screen IDs and titles are diagnostics. If a verdict moved when
    they changed, some rule would be keying off a name, and the gate would
    silently stop working the moment the next project named things its own way.
    """
    cases = [
        qa(
            "QA-002", "Locked account", steps=[step("Open a locked account")], screen="login-screen"
        ),
        qa("QA-010", "Email trimming", steps=[step("Enter email with spaces", "nospaces@x.test")]),
        qa("QA-025", "Vague", steps=[step("Click Save")], expected="It works"),
    ]
    renamed = [
        qa("ZZ-900", "Suspended tenant", steps=[step("Open a locked account")], screen="eingang"),
        qa("ZZ-901", "Email trimming", steps=[step("Enter email with spaces", "nospaces@x.test")]),
        qa("ZZ-902", "Vague", steps=[step("Click Save")], expected="It works"),
    ]

    assert kinds_for(qa_cases=cases) == kinds_for(qa_cases=renamed)
    assert kinds_for(qa_cases=cases) == [
        "unreproducible_precondition",
        "test_data_contradicts_action",
        "vague_expected_result",
    ]
    # The diagnostics differ only in the address they carry.
    assert [p.test_id for p in problems_for(cases)] == ["QA-002", "QA-010", "QA-025"]
    assert [p.test_id for p in problems_for(renamed)] == ["ZZ-900", "ZZ-901", "ZZ-902"]


def test_no_production_rule_names_this_project_or_a_test_id() -> None:
    """Grepped, because it is a claim about the code and not about behaviour.

    A single ShopSphere noun or `QA-0..` literal in the module would mean the
    gate had been tuned to one suite, and the next project would inherit a
    validator that quietly does less than it appears to.
    """
    import re
    from pathlib import Path

    import app.testgen.quality as module

    source = Path(module.__file__).read_text(encoding="utf-8")
    body = source.split('"""', 2)[2]  # past the module docstring

    for forbidden in (
        "shopsphere",
        "SKU-",
        "TESTCPN",
        "savecart",
        "login-screen",
        "checkout-review",
        "BillingEngine",
    ):
        assert forbidden.lower() not in body.lower(), forbidden

    # No test-case identifier literals: `QA-002`, `UT-003` and friends.
    assert not re.search(r"\b(QA|UT|TC)-\d+\b", body)


def test_the_rule_tables_are_data_not_branches() -> None:
    """Extensibility, criterion 6: coverage grows by vocabulary, not by `if`.

    The two vocabularies the state rule composes are plain alternations, so a
    new state or a new entity is a word. This test is what notices if someone
    starts adding per-scenario special cases back.
    """
    import app.testgen.quality as module

    # Composed from vocabularies, each carrying many terms.
    assert module._STATE_QUALIFIER.count("|") > 40
    assert module._STATEFUL_ENTITY.count("|") > 40
    # And the enumerated scenario list is gone for good.
    assert not hasattr(module, "_STATE_SCENARIOS")


def test_a_new_vocabulary_term_extends_coverage_without_new_logic() -> None:
    """How the next defect category is meant to arrive.

    A state this build does not recognize is silent — conservative by design.
    Teaching the rule about it is adding the word to the vocabulary, and the
    existing rule functions then apply it everywhere at once.
    """
    assert state_dependency("Open an embargoed dataset", supplies_a_value=False) is None

    import re

    import app.testgen.quality as module

    extended = re.compile(
        module._QUALIFIED_ENTITY.pattern.replace("archived", "archived|embargoed"),
        re.IGNORECASE | re.VERBOSE,
    )
    assert extended.search("Open an embargoed record")


# --- 6. whole suites from unrelated applications ---------------------------------


def test_a_clean_saas_billing_suite_passes() -> None:
    """A good suite in a domain with no commerce vocabulary is left alone."""
    suite_qa = [
        qa(
            "BILL-1",
            "Plan upgrade is prorated",
            steps=[
                step("Open the billing page"),
                step("Select the annual plan", "plan=team-annual"),
                step("Confirm the change"),
            ],
            expected="The invoice preview shows a prorated credit of 42.00 for the unused period.",
            screen="billing",
        ),
        qa(
            "BILL-2",
            "Suspended subscription blocks seat changes",
            steps=[step("Open the seats page")],
            preconditions=[
                "`subscription_factory` seeds a suspended subscription for the test workspace."
            ],
            expected="The seat controls are disabled and a banner says 'Billing paused'.",
            screen="billing",
            category="business_rule",
        ),
    ]
    suite_dev = [
        unit(
            "BILL-U1",
            "Proration uses decimal arithmetic",
            component="ProrationCalculator",
            function="prorate",
            setup=['expectedCredit = Decimal("42.00")'],
            assertions=["assert prorate(seats=3, days_left=14) == expectedCredit"],
        )
    ]

    assert problems_for(suite_qa, suite_dev) == []


def test_a_defective_hospital_records_suite_is_caught_in_full() -> None:
    """Every rule firing at once, in a domain as far from retail as it gets."""
    suite_qa = [
        # state dependency with no mechanism
        qa(
            "EHR-1",
            "Deleted profile cannot be amended",
            steps=[step("Open a deleted patient profile")],
            screen="records",
        ),
        # data-dependent step with nothing defined
        qa("EHR-2", "Clinician search", steps=[step("Enter the clinician identifier")]),
        # value contradicts its own claim
        qa(
            "EHR-3",
            "Identifier is trimmed",
            steps=[step("Enter an identifier with surrounding spaces", "P-12345")],
        ),
        # asserts nothing
        qa("EHR-4", "Discharge", steps=[step("Click Discharge")], expected="It works"),
    ]
    suite_dev = [
        unit(
            "EHR-U1",
            "Dosage rounding",
            assertions=["assertEquals(expectedDose, computed)"],
        )
    ]

    assert kinds_for(qa_cases=suite_qa, developer=suite_dev) == [
        "unreproducible_precondition",
        "missing_test_data",
        "test_data_contradicts_action",
        "vague_expected_result",
        "undefined_expected_value",
    ]


def test_a_logistics_suite_mixing_valid_and_invalid_cases_is_judged_per_case() -> None:
    """Nothing is trimmed or rewritten, and a good case is not punished for a bad neighbour."""
    suite_qa = [
        qa(
            "LOG-1",
            "Scan a parcel",
            steps=[step("Scan the barcode", "PKG-0001"), step("Confirm the scan")],
            expected="The parcel status becomes 'At hub' and the scan is timestamped.",
        ),
        qa(
            "LOG-2",
            "Undeliverable shipment is flagged",
            steps=[step("Open an undeliverable shipment")],
            expected="The shipment shows 'Return to sender' and a reason code.",
        ),
    ]

    problems = problems_for(suite_qa)

    assert [problem.test_id for problem in problems] == ["LOG-2"]
    assert problems[0].kind == "unreproducible_precondition"


def test_the_diagnostic_names_the_phrase_the_artifact_used() -> None:
    """The message generalizes with the rule.

    The old check could only report one of twelve canned scenario names. The
    message now quotes what the case actually said, so a reviewer in an
    unfamiliar domain reads their own words back.
    """
    case = qa(
        "INS-1",
        "Cancelled policy",
        steps=[step("Reopen a cancelled policy")],
    )

    (problem,) = problems_for([case])

    assert "cancelled policy" in problem.detail.lower()
    assert problem.test_id == "INS-1"
    assert problem.path == "qa[0].preconditions"


# --- 7. the shapes the enumerated list used to miss ------------------------------
#
# Generalizing the rule did not only make it portable; it made it find four
# more genuine defects in the very suite the old version had already passed
# judgement on. Each is pinned here in a neutral domain, because each is a
# general shape rather than a ShopSphere incident.


@pytest.mark.parametrize(
    ("label", "action"),
    [
        # Entity first, qualifier second. The old patterns only read
        # qualifier-then-entity, so every phrasing in this order was invisible.
        ("dependency failure", "Induce gateway timeout during processing"),
        ("entity then state", "Advance the clock past the account lock"),
        ("service degraded", "Call the endpoint while the integration is degraded"),
    ],
)
def test_a_qualifier_after_its_entity_is_still_a_state_dependency(label: str, action: str) -> None:
    """English puts the state on either side of the noun; so does the rule now."""
    assert state_dependency(action, supplies_a_value=False) is not None, label


def test_a_duplicate_event_must_be_constructed() -> None:
    """Idempotency cases turn on a second identical event, which needs making."""
    case = qa(
        "IDEM-1",
        "Duplicate settlement webhook is ignored",
        steps=[step("Send a duplicate settlement webhook")],
        expected="The second event is ignored and the balance is unchanged.",
        category="business_rule",
    )

    assert kinds_for(qa_cases=[case]) == ["unreproducible_precondition"]

    fixed = {
        **case,
        "preconditions": [
            (
                "The harness re-posts the identical payload, so the duplicate "
                "is constructed rather than awaited."
            )
        ],
    }
    assert kinds_for(qa_cases=[fixed]) == []


def test_a_failed_dependency_state_must_be_forced() -> None:
    """ "Failed" is a state someone has to produce, not one a tester can wait for."""
    case = qa(
        "REF-1",
        "Failed settlement is surfaced safely",
        steps=[step("Open the failed settlement record")],
        expected="The customer sees 'delayed'; internal detail is not exposed.",
    )

    assert kinds_for(qa_cases=[case]) == ["unreproducible_precondition"]


def test_an_exact_quantity_is_a_seeded_state() -> None:
    """ "Stock at 5" is a fixture. A tester cannot wish a count into place."""
    assert state_dependency("Check the basket with stock at 5", supplies_a_value=False)
    assert state_dependency("Verify the wallet balance is zero", supplies_a_value=False)
    # ... but a quantity the step itself supplies is just input.
    assert (
        kinds_for(
            qa_cases=[
                qa(
                    "QTY-1",
                    "Quantity entry",
                    steps=[step("Enter the quantity", "5")],
                    preconditions=["Catalogue fixture seeds the item with stock set to 9."],
                )
            ]
        )
        == []
    )


def test_a_stale_read_needs_the_change_to_be_made_deliberately() -> None:
    """A case about staleness must say what changed, and when.

    Otherwise it is a case that hopes the data moves on its own, which is not
    a test — it is a flake waiting to be filed as one.
    """
    case = qa(
        "STALE-1",
        "Stale inventory is refetched on the next page",
        steps=[step("Navigate to page 2 of results")],
        expected="The next request recomputes availability from the server.",
        screen="search-results",
    )

    assert kinds_for(qa_cases=[case]) == ["unreproducible_precondition"]

    fixed = {
        **case,
        "preconditions": [
            (
                "Between the two requests the harness mutates one item's stock "
                "through the test-only inventory API."
            )
        ],
    }
    assert kinds_for(qa_cases=[fixed]) == []


# --- 8. the artifact must agree with itself --------------------------------------
#
# Manual review of a repaired suite turned up a class of defect no earlier rule
# could see: a case whose steps act on one fixture while its preconditions seed
# a different one, and an assertion comparing against a reference value nothing
# defines. Both are decidable from the artifact alone, so both are now rules
# rather than things a reviewer has to notice.


@pytest.mark.parametrize(
    ("label", "seeded", "acted_on"),
    [
        ("banking", "frozen_account", "suspended_account"),
        ("ci", "failing_pipeline", "pipeline_a"),
        ("healthcare", "archived_patient", "patient_a"),
        ("commerce", "primary_record", "record_a"),
        ("identity", "revoked_token", "token_1"),
    ],
)
def test_a_step_acting_on_an_unseeded_fixture_is_rejected(
    label: str, seeded: str, acted_on: str
) -> None:
    """Setup seeds one thing, the steps use another — in five domains.

    A case whose preconditions and steps name different records cannot be run
    by anyone. Nothing domain-specific is needed to see that: the two halves of
    the same case disagree, which is exactly the kind of defect a validator
    should catch before a reviewer has to.
    """
    case = qa(
        "T-1",
        "A case",
        steps=[step(f"Open `{acted_on}` and read its status")],
        preconditions=[f"A fixture seeds `{seeded}` through the admin API."],
    )

    problems = problems_for([case])

    assert [p.kind for p in problems] == ["undefined_fixture_reference"], label
    assert acted_on in problems[0].detail
    assert problems[0].path == "qa[0].steps[0].action"


@pytest.mark.parametrize(
    ("label", "name"),
    [
        ("banking", "frozen_account"),
        ("ci", "failing_pipeline"),
        ("logistics", "ORD-TEST-0009"),
        ("catalogue", "SKU-FIXTURE-1"),
    ],
)
def test_a_step_naming_the_fixture_its_preconditions_seed_is_silent(label: str, name: str) -> None:
    """And the rule is satisfied by agreement, in whatever naming style."""
    case = qa(
        "T-1",
        "A case",
        steps=[step(f"Open `{name}`")],
        preconditions=[f"A fixture seeds `{name}` before the run."],
    )

    assert kinds_for(qa_cases=[case]) == [], label


def test_a_fixture_named_only_in_test_data_is_checked_too() -> None:
    """A reference is a reference wherever the step puts it."""
    case = qa(
        "T-1",
        "A case",
        steps=[step("Sign in as the seeded operator", "`operator_b` / pw")],
        preconditions=["A fixture seeds `operator_a`."],
    )

    problems = problems_for([case])

    assert [p.kind for p in problems] == ["undefined_fixture_reference"]
    assert problems[0].path == "qa[0].steps[0].test_data"


def test_a_backticked_ui_label_is_not_treated_as_a_fixture() -> None:
    """The false-positive guard: only identifier-shaped tokens count.

    Backticks around prose — a button caption, a status name — are formatting,
    not a fixture declaration. Requiring a token with no spaces is what keeps
    this rule from arguing with the way people write steps.
    """
    case = qa(
        "T-1",
        "A case",
        steps=[step("Click `Add to Cart` and then `Proceed to Checkout`")],
    )

    assert kinds_for(qa_cases=[case]) == []


def test_the_match_is_case_insensitive_and_by_substring() -> None:
    """The rule asks that the name be accounted for, not transcribed."""
    case = qa(
        "T-1",
        "A case",
        steps=[step("Open `Order-Test-77`")],
        preconditions=["A fixture seeds order `ORDER-TEST-77` in the packed state."],
    )

    assert kinds_for(qa_cases=[case]) == []


def test_a_developer_assertion_naming_an_unbuilt_fixture_is_rejected() -> None:
    """Same rule, against the scope a unit case builds things in."""
    case = unit(
        "U-1",
        "Ledger rejects a frozen account",
        assertions=["assert transfer(`frozen_account`) is None"],
        setup=["`open_account` is created by the factory."],
    )

    problems = problems_for(developer=[case])

    assert [p.kind for p in problems] == ["undefined_fixture_reference"]
    assert problems[0].path == "developer[0].assertions[0]"

    fixed = {**case, "setup": ["`frozen_account` is built by the account factory."]}
    assert kinds_for(developer=[fixed]) == []


# --- reference values: named as such, so they must exist -------------------------


@pytest.mark.parametrize(
    ("label", "symbol"),
    [
        ("expected", "expectedBalance"),
        ("original", "original_total"),
        ("baseline", "baselineLatency"),
        ("previous", "previous_status"),
        ("prior", "priorBalance"),
        ("initial", "initial_count"),
    ],
)
def test_a_reference_value_the_case_never_defines_is_rejected(label: str, symbol: str) -> None:
    """An operand compared against, but never established.

    Keyed on the naming convention rather than on a list of identifiers, which
    is what makes it portable: an operand *called* `baselineLatency` promises a
    baseline the case measured, and if the case never measured one the
    assertion cannot run. The next project's `priorBalance` is covered without
    this module learning the word.
    """
    case = unit("U-1", "A case", assertions=[f"assert result.value > {symbol}"])

    problems = problems_for(developer=[case])

    assert [p.kind for p in problems] == ["undefined_expected_value"], label
    assert symbol in problems[0].detail


@pytest.mark.parametrize(
    ("label", "symbol", "definition"),
    [
        ("python", "original_total", "original_total = Decimal('900.00')"),
        ("js", "expectedQuantity", "expectedQuantity = 5"),
        ("java", "baselineLatency", "baselineLatency = Duration.ofMillis(200)"),
    ],
)
def test_defining_the_reference_value_in_setup_satisfies_the_rule(
    label: str, symbol: str, definition: str
) -> None:
    case = unit(
        "U-1",
        "A case",
        assertions=[f"assert result.value > {symbol}"],
        setup=[definition],
    )

    assert kinds_for(developer=[case]) == [], label


def test_the_assertions_own_subject_is_not_demanded_as_a_fixture() -> None:
    """The false-positive guard that decides how far this rule reaches.

    `calculatedTotal` is what the function under test returned — a local, not a
    fixture the case forgot. Flagging every undefined-looking identifier would
    reject correct unit tests wholesale, so only the naming convention counts
    and the rest is left to review.
    """
    case = unit(
        "U-1",
        "Decimal arithmetic",
        assertions=["assertEquals(expectedTotal, calculatedTotal)"],
        setup=['expectedTotal = new BigDecimal("999.99")'],
    )

    assert kinds_for(developer=[case]) == []


def test_the_english_words_expected_total_are_not_a_symbol() -> None:
    """Prose assertions are common, and "the expected total" is not an identifier."""
    case = unit(
        "U-1",
        "A case",
        assertions=["The returned invoice equals the expected total of 42.00"],
    )

    assert kinds_for(developer=[case]) == []


def test_both_self_consistency_rules_fire_together_across_domains() -> None:
    """One report a reviewer can act on in full, in an unrelated domain."""
    suite_qa = [
        qa(
            "WH-1",
            "Quarantined pallet cannot ship",
            steps=[step("Scan `pallet_b` at the outbound dock")],
            preconditions=["A fixture seeds `pallet_a` in the quarantined state."],
            expected="The scan is refused and the pallet stays quarantined.",
        )
    ]
    suite_dev = [
        unit(
            "WH-U1",
            "Dock throughput regression",
            assertions=["assert throughput > baseline_throughput"],
            setup=["`dock_fixture` seeds ten pallets."],
        )
    ]

    assert kinds_for(qa_cases=suite_qa, developer=suite_dev) == [
        "undefined_fixture_reference",
        "undefined_expected_value",
    ]


# --- 9. errors that block, and warnings that only inform -------------------------
#
# The audit that produced these rules turned up two different kinds of finding.
# "This step acts on a fixture nothing seeds" is a contradiction inside the
# artifact. "This outcome asserts a count the setup never mentions" is a strong
# hint that is occasionally a false alarm, because the number may be derivable.
# Blocking on the second would teach people to route around the gate; staying
# silent would waste a real signal. So the two are kept apart.


def warnings_for(**kwargs: Any) -> list[str]:
    suite = TestSuite.model_validate(
        {"qa": kwargs.get("qa_cases") or [], "developer": kwargs.get("developer") or []}
    )
    return [problem.kind for problem in review_warnings(suite)]


def test_check_quality_returns_only_blocking_findings() -> None:
    """The gate's contract is unchanged: everything it returns is an error.

    Generation and approval both refuse a suite `check_quality` faults, so a
    warning leaking into that list would start blocking work the validator
    cannot prove is wrong.
    """
    case = qa(
        "T-1",
        "A case",
        steps=[step("Open the dashboard")],
        expected="Exactly 7 rows are listed.",
    )
    suite = TestSuite.model_validate({"qa": [case], "developer": []})

    assert check_quality(suite) == []
    assert [p.severity for p in review_warnings(suite)] == [Severity.WARNING]
    assert all(p.severity is Severity.ERROR for p in check_quality(suite))


def test_severity_reaches_the_diagnostic_payload() -> None:
    """A reader of the stored diagnostic can tell the two apart."""
    case = qa(
        "T-1",
        "A case",
        steps=[step("Open `thing_b`")],
        preconditions=["A fixture seeds `thing_a`."],
        expected="Exactly 9 records are listed.",
    )
    suite = TestSuite.model_validate({"qa": [case], "developer": []})

    assert check_quality(suite)[0].to_dict()["severity"] == "error"
    assert review_warnings(suite)[0].to_dict()["severity"] == "warning"


# --- an exact count nothing establishes ------------------------------------------


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("pagination", "Exactly 20 results are shown on the first page."),
        ("inventory", "The picking list holds 14 items."),
        ("ledger", "Exactly 3 entries are written to the audit log."),
        ("ci", "The report lists 12 cases."),
    ],
)
def test_an_exact_count_the_setup_never_mentions_is_a_warning(label: str, expected: str) -> None:
    """The QA-017 shape in four domains: assert a number, seed nothing.

    A case like this passes or fails on whatever data happens to be present,
    which is the definition of a flake. It is a warning rather than an error
    because the count may be derived from something the setup does establish.
    """
    case = qa("T-1", "A case", steps=[step("Open the report")], expected=expected)

    assert warnings_for(qa_cases=[case]) == ["unsupported_exact_count"], label
    assert kinds_for(qa_cases=[case]) == [], "must not block"


def test_seeding_the_count_clears_the_warning() -> None:
    case = qa(
        "T-1",
        "A case",
        steps=[step("Open the report")],
        preconditions=["A fixture seeds 25 matching rows, so page 1 is full at 20."],
        expected="Exactly 20 results are shown on the first page.",
    )

    assert warnings_for(qa_cases=[case]) == []


def test_a_count_supplied_by_a_step_also_clears_it() -> None:
    """Wherever the number is established, the rule is satisfied."""
    case = qa(
        "T-1",
        "A case",
        steps=[step("Add units to the basket", "quantity=2")],
        expected="The basket shows 2 units.",
    )

    assert warnings_for(qa_cases=[case]) == []


@pytest.mark.parametrize(
    "expected",
    [
        "The response status is 404 rather than 403.",
        "HTTP 409 is returned with code STALE_STATE.",
        "The balance is 1499.00 after the adjustment.",
        "Exactly one request reaches the gateway.",
        "All eight listed fields are visible.",
    ],
)
def test_numbers_that_are_not_counts_are_left_alone(expected: str) -> None:
    """The false-positive guard that keeps this rule usable.

    A status code, a monetary amount and a spelled-out number are not seeded
    counts. Flagging them would bury the real signal under noise, which is the
    failure mode that gets a warning channel ignored.
    """
    case = qa("T-1", "A case", steps=[step("Submit the form")], expected=expected)

    assert warnings_for(qa_cases=[case]) == []


# --- waiting out real time -------------------------------------------------------


@pytest.mark.parametrize(
    ("label", "action"),
    [
        ("reservation", "Abandon the payment and wait 15 minutes"),
        ("session", "Wait 30 minutes for the session to expire"),
        ("retention", "Sleep for 48 hours so the retention job runs"),
        ("rate limit", "Pause 60 seconds until the rate limit resets"),
    ],
)
def test_waiting_out_a_real_duration_is_an_error(label: str, action: str) -> None:
    """Blocking, because the cost is certain rather than suspected.

    A suite that sleeps is a suite nobody runs, and a fifteen-minute step is
    decidably unreproducible at CI speed. Nothing semantic is being guessed:
    the case states the wait and names no way around it.
    """
    case = qa("T-1", "A case", steps=[step(action)])

    assert kinds_for(qa_cases=[case]) == ["real_time_dependency"], label


@pytest.mark.parametrize(
    "mechanism",
    [
        "The harness advances the test clock past the window.",
        "The interval is read from the configured timeout setting.",
        "The expiry is simulated by the scheduler stub.",
        "A frozen clock is moved forward in the fixture.",
        "`fake_timers` move time forward.",
    ],
)
def test_naming_a_clock_mechanism_clears_the_real_time_error(mechanism: str) -> None:
    """Again: name the mechanism, in whatever words."""
    case = qa(
        "T-1",
        "A case",
        steps=[step("Wait 15 minutes for the hold to lapse")],
        preconditions=[mechanism],
    )

    assert kinds_for(qa_cases=[case]) == []


def test_a_duration_without_a_wait_verb_is_not_flagged() -> None:
    """Mentioning an interval is not the same as living through one."""
    case = qa(
        "T-1",
        "A case",
        steps=[step("Advance the test clock past the 15 minute reservation window")],
    )

    assert kinds_for(qa_cases=[case]) == []


def test_a_developer_case_may_not_sleep_either() -> None:
    case = unit(
        "U-1",
        "Token expiry",
        assertions=["assert token.expired is True"],
        setup=["Sleep for 90 seconds so the token lapses."],
    )

    assert "real_time_dependency" in kinds_for(developer=[case])

    fixed = {**case, "setup": ["Advance the frozen clock past the token lifetime."]}
    assert kinds_for(developer=[fixed]) == []


# --- inferences must stay reviewable --------------------------------------------


def inferred_ref(reason: str | None) -> dict[str, Any]:
    return {"segment_id": SEG, "confidence": "inferred", "inference_reason": reason}


@pytest.mark.parametrize(
    ("label", "reason"),
    [
        ("one word", "Inferred."),
        ("pointer", "See the source."),
        ("restatement", "Implied by segment."),
    ],
)
def test_a_thin_inference_reason_is_a_warning(label: str, reason: str) -> None:
    """A marked inference is welcome; an unreviewable one defeats the marking.

    The whole value of `inferred` is that a human can weigh what was concluded
    and why. "Inferred." satisfies the schema and tells a reviewer nothing, so
    it is surfaced — as a warning, because "long enough" is a proxy for
    "reviewable" and not the thing itself.
    """
    case = qa("T-1", "A case", steps=[step("Open the page")])
    case["source_refs"] = [inferred_ref(reason)]

    assert warnings_for(qa_cases=[case]) == ["thin_inference_reason"], label
    assert kinds_for(qa_cases=[case]) == [], "an inference must never block"


def test_a_reasoned_inference_passes_untouched() -> None:
    """Legitimate uncertainty is the mechanism working, not a defect."""
    case = qa("T-1", "A case", steps=[step("Open the page")])
    case["source_refs"] = [
        inferred_ref(
            "The cited exchange establishes the rule for error states but never "
            "mentions the success path, so applying it here is inferred and needs "
            "product confirmation."
        )
    ]

    assert warnings_for(qa_cases=[case]) == []
    assert kinds_for(qa_cases=[case]) == []


def test_an_explicit_claim_is_never_asked_for_a_reason() -> None:
    """The rule applies to inferences only."""
    case = qa("T-1", "A case", steps=[step("Open the page")])

    assert case["source_refs"][0]["confidence"] == "explicit"
    assert warnings_for(qa_cases=[case]) == []


def test_a_thin_inference_on_a_developer_case_is_also_surfaced() -> None:
    case = unit("U-1", "A case", assertions=["assert result.ok is True"])
    case["source_refs"] = [inferred_ref("Guessed.")]

    assert warnings_for(developer=[case]) == ["thin_inference_reason"]


# --- an outcome naming a fixture the case never touched --------------------------


def test_an_expected_result_naming_an_unseeded_fixture_is_rejected() -> None:
    """The self-consistency rule, seen from the assertion end.

    A case asserting something about `ORDER-B` while its setup seeds `ORDER-A`
    is the same defect as a step acting on the wrong record, and just as
    decidable.
    """
    case = qa(
        "T-1",
        "A case",
        steps=[step("Cancel `order_a`")],
        preconditions=["A fixture seeds `order_a` in the processing state."],
        expected="`order_b` moves to the cancelled state.",
    )

    problems = problems_for([case])

    assert [p.kind for p in problems] == ["undefined_fixture_reference"]
    assert problems[0].path == "qa[0].expected_result"


def test_an_expected_result_naming_the_seeded_fixture_is_silent() -> None:
    case = qa(
        "T-1",
        "A case",
        steps=[step("Cancel `order_a`")],
        preconditions=["A fixture seeds `order_a` in the processing state."],
        expected="`order_a` moves to the cancelled state.",
    )

    assert kinds_for(qa_cases=[case]) == []


# --- the whole thing, on a suite from an unrelated domain ------------------------


def test_a_clean_cross_domain_suite_raises_neither_errors_nor_warnings() -> None:
    """The bar a repaired suite has to clear, proved on a synthetic domain."""
    suite_qa = [
        qa(
            "CLIN-1",
            "Archived record cannot be amended",
            steps=[
                step("Open `record_archived`", "record_archived"),
                step("Attempt to amend the diagnosis field", "diagnosis=updated"),
            ],
            preconditions=[
                (
                    "`record_archived` is seeded by the records factory in the "
                    "archived state through the test-only admin API."
                ),
                (
                    "`record_archived` is seeded for this case alone, so no other "
                    "case can change its state."
                ),
            ],
            expected="The amendment is refused and `record_archived` is unchanged.",
            screen="records",
            category="business_rule",
        ),
        qa(
            "CLIN-2",
            "Consent expiry is reached on a moved clock",
            steps=[step("Advance the frozen clock past the consent window")],
            preconditions=[
                (
                    "`consent_fixture` seeds a consent whose window is read from "
                    "the configured retention setting."
                ),
                "The harness advances a frozen clock rather than waiting.",
            ],
            expected="The consent is marked expired and re-consent is required.",
            screen="records",
        ),
    ]
    suite_dev = [
        unit(
            "CLIN-U1",
            "Dose rounding is exact",
            component="DoseCalculator",
            function="round_dose",
            setup=[
                "`dose_fixture` seeds a prescription of 2.5 mg per kg for a 12 kg patient.",
                "expected_dose = Decimal('30.0')",
            ],
            assertions=["assert round_dose(2.5, 12) == expected_dose"],
        )
    ]
    suite = TestSuite.model_validate({"qa": suite_qa, "developer": suite_dev})

    assert check_quality(suite) == []
    assert review_warnings(suite) == []


# --- 10. the gate's place in the pipeline, with warnings in play -----------------


def test_warnings_do_not_block_generation_approval_or_editing() -> None:
    """The severity split must not change what the pipeline refuses.

    Generation refuses a suite before persisting it, approval refuses to
    endorse one, and editing deliberately refuses neither. All three consult
    `check_quality`, so a warning reaching that list would start blocking work
    no validator can prove is wrong. Asserted by source: the blocking callers
    read the error list, not every finding.
    """
    from pathlib import Path

    import app.testgen.approval_service as approval
    import app.testgen.service as generation
    from app.testgen import quality, review

    for module in (generation, approval):
        body = Path(module.__file__).read_text(encoding="utf-8")
        assert "check_quality" in body, f"{module.__name__} must still gate on quality"

    # Approval sees no evidence and must not start consulting warnings: its
    # verdict is the error list, and nothing else.
    approval_body = Path(approval.__file__).read_text(encoding="utf-8")
    assert "review_warnings" not in approval_body

    # Generation *does* read them now - it holds the segments some findings are
    # decidable against, and it carries the result into its response and its
    # run record. So what source can still prove here is that the raise is
    # driven by the error list; that a warning never ends a run is asserted
    # behaviourally, in `tests/test_testgen_grounded_outcomes.py`.
    generation_body = Path(generation.__file__).read_text(encoding="utf-8")
    gate = generation_body.split("def _check_quality", 1)[1].split("\n    def ", 1)[0]
    raised = gate.split("raise TestSuiteQualityError", 1)[1]
    assert "review_warnings" not in raised, "a warning must not reach the failure path"
    assert "problems = check_quality(" in gate

    # Editing stays ungated, so a reviewer can create a version in order to fix
    # one. That is the asymmetry M6 relies on.
    assert "check_quality" not in Path(review.__file__).read_text(encoding="utf-8")

    # And the gate itself hands back only errors.
    suite = TestSuite.model_validate(
        {
            "qa": [
                qa(
                    "T-1",
                    "A case",
                    steps=[step("Open the report")],
                    expected="Exactly 11 rows are listed.",
                )
            ],
            "developer": [],
        }
    )
    assert quality.check_quality(suite) == []
    assert len(quality.review_warnings(suite)) == 1


def test_the_advisory_channel_needs_no_provider_or_database() -> None:
    """Warnings are as offline and as cheap as the errors beside them."""
    from pathlib import Path

    import app.testgen.quality as module

    body = Path(module.__file__).read_text(encoding="utf-8").split('"""', 2)[2]
    # Import statements, not bare words: "requests" and "orders" are ordinary
    # countable nouns and appear legitimately in the rule vocabularies.
    for forbidden in (
        "import sqlalchemy",
        "from sqlalchemy",
        "Session",
        "import httpx",
        "import requests",
        "generate_structured",
    ):
        assert forbidden not in body, forbidden


# --- 11. credentials a step uses must be the ones its setup established --------
#
# The most-repeated defect in this project's history, and the one that was
# corrected case by case instead of at source: a fixture seeded with one
# address and a step signing in with another. Every individual field was
# valid, so nothing caught it — the account simply did not exist, and the case
# exercised the unknown-credentials path while claiming to test a lockout, a
# verification state or a cart merge.
#
# It composes with the state rule rather than overlapping it: a case with *no*
# fixture at all is `unreproducible_precondition`; a case with a fixture whose
# credentials disagree with its steps is this. Together they cover both halves
# of "the account the step uses is the account the setup made".


CREDENTIAL_DOMAINS = [
    ("banking", "frozen_account", "frozen@bank.test", "frozen@banking.example"),
    ("healthcare", "archived_patient", "clinician@hospital.test", "clinician@hospital.example"),
    ("logistics", "depot_operator", "operator@depot.test", "operator@depot.example"),
    ("identity", "revoked_user", "revoked@idp.test", "revoked@idp.example"),
    ("billing", "suspended_subscriber", "billing@saas.test", "billing@saas.example"),
    ("warehouse", "picker_account", "picker@wh.test", "picker@wh.example"),
    ("commerce", "locked_user", "locked@shop.test", "locked@shop.example"),
]


def credential_case(
    fixture: str, seeded: str, used: str, *, name_the_fixture: bool = True
) -> dict[str, Any]:
    action = (
        f"Enter the credentials of `{fixture}`" if name_the_fixture else "Enter the credentials"
    )
    return qa(
        "T-1",
        "sign-in is refused",
        steps=[
            step(action, f"{used} / Str0ng!Pass1"),
            step("Submit the form"),
        ],
        preconditions=[
            (
                f"Account fixture seeds `{fixture}` with email {seeded} and "
                "password Str0ng!Pass1 through the test-only admin API."
            )
        ],
        expected="A generic error is shown and no session is created.",
        category="negative",
    )


@pytest.mark.parametrize(("label", "fixture", "seeded", "other"), CREDENTIAL_DOMAINS)
def test_a_step_signing_in_as_an_unseeded_account_is_rejected(
    label: str, fixture: str, seeded: str, other: str
) -> None:
    """An error: the step names the fixture and then uses someone else.

    Blocking rather than advisory, because the case contradicts itself
    outright — it says "use this fixture" and supplies credentials the fixture
    does not have. Seven unrelated domains, one rule, no domain vocabulary.
    """
    problems = problems_for([credential_case(fixture, seeded, other)])

    assert [p.kind for p in problems] == ["fixture_credential_mismatch"], label
    assert problems[0].severity is Severity.ERROR
    assert other in problems[0].detail
    assert seeded in problems[0].detail, "both sides are named"
    assert problems[0].path == "qa[0].steps[0].test_data"


@pytest.mark.parametrize(("label", "fixture", "seeded", "other"), CREDENTIAL_DOMAINS)
def test_using_the_seeded_account_is_silent(
    label: str, fixture: str, seeded: str, other: str
) -> None:
    """The fix is the same everywhere: use the credentials the setup made."""
    case = credential_case(fixture, seeded, seeded)

    assert kinds_for(qa_cases=[case]) == [], label
    assert warnings_for(qa_cases=[case]) == [], label


@pytest.mark.parametrize(("label", "fixture", "seeded", "other"), CREDENTIAL_DOMAINS)
def test_an_unnamed_fixture_is_a_warning_not_an_error(
    label: str, fixture: str, seeded: str, other: str
) -> None:
    """Without an explicit fixture reference the case may be introducing input.

    A registration case legitimately types an address that must *not* exist
    yet. So where the step does not say which fixture it is acting as, the
    finding is surfaced for review instead of blocking.
    """
    case = credential_case(fixture, seeded, other, name_the_fixture=False)

    assert kinds_for(qa_cases=[case]) == [], label
    assert warnings_for(qa_cases=[case]) == ["unseeded_credential_value"], label


# --- the false-positive guards that decide how far this rule reaches ----------


def test_a_padded_mixed_case_address_is_the_same_account() -> None:
    """The normalization case this rule must not break.

    A case whose whole subject is trimming supplies `"  User@Example.com  "`
    deliberately. Comparing raw would read the padded value the test exists to
    exercise as a different account and reject a correct case.
    """
    case = qa(
        "T-1",
        "the address is trimmed and lowercased",
        steps=[
            step(
                "Enter the email of `normalizing_user` with surrounding spaces",
                "  User@Example.com  ",
            )
        ],
        preconditions=[
            ("Account fixture seeds `normalizing_user` with canonical email user@example.com.")
        ],
        expected="Sign-in succeeds and the stored address is user@example.com.",
    )

    assert kinds_for(qa_cases=[case]) == []
    assert warnings_for(qa_cases=[case]) == []


def test_a_case_whose_setup_names_no_address_is_left_alone() -> None:
    """Nothing to contradict.

    A setup about products and a step typing a user's address have no
    relationship this rule can read, and demanding that every address be
    pre-declared would reject ordinary input cases.
    """
    case = qa(
        "T-1",
        "registration requires a unique address",
        steps=[step("Enter the email address", "newcomer@test.invalid")],
        preconditions=["Catalogue fixture seeds `SKU-TEST-1` with stock set to 5."],
        expected="Registration proceeds to the verification step.",
    )

    assert kinds_for(qa_cases=[case]) == []
    assert warnings_for(qa_cases=[case]) == []


def test_a_second_seeded_account_is_not_a_mismatch() -> None:
    """An authorization case needs two accounts, and uses both legitimately."""
    case = qa(
        "T-1",
        "one tenant cannot read another's record",
        steps=[
            step("Sign in as `intruder_user`", "intruder@idp.test / Str0ng!Pass1"),
            step("Request the record owned by `owner_user`", "record_id=REC-1"),
        ],
        preconditions=[
            (
                "Fixtures seed `owner_user` (owner@idp.test) and `intruder_user` "
                "(intruder@idp.test), each with password Str0ng!Pass1."
            ),
            "Record fixture seeds REC-1 belonging to `owner_user`.",
        ],
        expected="The response is 404 and the record is not disclosed.",
        category="negative",
    )

    assert kinds_for(qa_cases=[case]) == []
    assert warnings_for(qa_cases=[case]) == []


def test_a_step_with_no_test_data_is_never_flagged() -> None:
    """A click carries no credentials to disagree with."""
    case = qa(
        "T-1",
        "the session survives a reload",
        steps=[
            step("Sign in as `member`", "member@saas.test / Str0ng!Pass1"),
            step("Reload the page"),
        ],
        preconditions=["Account fixture seeds `member` with email member@saas.test."],
        expected="The session persists and the dashboard is shown.",
    )

    assert kinds_for(qa_cases=[case]) == []


def test_a_deliberately_unknown_address_in_a_negative_test_is_a_warning_only() -> None:
    """Requirement: legitimate negative tests are not rejected.

    Signing in with an address that does not exist is the *point* of this
    case. The step does not claim to be a fixture, so the finding is advisory
    and the suite still passes the gate.
    """
    case = qa(
        "T-1",
        "an unknown address is refused without disclosing whether it exists",
        steps=[step("Enter an address that was never registered", "ghost@idp.test / x")],
        preconditions=[
            (
                "Account fixture seeds `known_user` (known@idp.test) so the "
                "refusal cannot be attributed to an empty user table."
            )
        ],
        expected="A generic error is shown, identical to the wrong-password error.",
        category="negative",
    )

    assert kinds_for(qa_cases=[case]) == [], "a negative test is not blocked"
    assert warnings_for(qa_cases=[case]) == ["unseeded_credential_value"]


def test_the_rule_reads_no_domain_vocabulary() -> None:
    """Addresses are matched by shape, so no project's domains are special.

    Pinned by source: a rule that learned `test.invalid` or a company's domain
    would stop working on the next project's.
    """
    from pathlib import Path

    import app.testgen.quality as module

    body = Path(module.__file__).read_text(encoding="utf-8").split('"""', 2)[2]
    # A project's own domains, and a real mail provider. `example.com` is
    # deliberately not here: RFC 2606 reserves it for documentation, and the
    # padded-value hint uses it as an illustration inside a message a human
    # reads. An illustration in a hint is not a rule matching on a domain.
    for forbidden in ("test.invalid", "shopsphere", "@gmail", "@outlook"):
        assert forbidden.lower() not in body.lower(), forbidden
    # And the matcher itself is shape-based, with no literal domain in it.
    assert "local@host.tld" in body, "the documented shape"
