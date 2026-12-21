"""Executable generated cases: the live failures, fix by fix (M5.2).

Prompt v9, v10 and v11, plus the one validator correction among them.
Three of the four were the same shape: a constraint the contract enforces,
that the provider schema could not carry, and that the prompt did not state
in words. The fourth was the gate itself being wrong (section 6).

**v9 — reproducible setup.** A generation over a prose source came back
with 11 unusable cases and was rejected whole:

* 10 `unreproducible_precondition` — the preconditions were bare states.
  `"Zero stock"`, `"stock of 5"`, `"Discontinued item"`, `"duplicate payment"`,
  `"Payment timeout"`, `"Pending payment"`, `"failed refund"`. Each names what
  the case needs and nothing about how a test environment reaches it, so none
  of them can be run on a clean database or in CI.
* 1 `missing_test_data` — a step whose action was "Fill all fields but leave
  Accept Terms unchecked" supplied no values.

**Nothing in `app.testgen.quality` changed.** The gate was right both times;
`tests/test_testgen_quality.py` owns its behaviour and is untouched. What
changed is what the prompt *asks* for, because rule 21 had required a setup
mechanism since version 6 and the model ignored it. Three drafting faults
explain that, and version 9 fixes each one:

1. rule 21 carried only the failing example ("Use a locked account" is a wish)
   where rules 19 and 20 each carry a good/bad pair, so the model was told what
   to avoid and never shown what to write;
2. rule 15's compact-shape list said to list a precondition *only* when the
   case cannot run without it, which reads as a reason to keep them terse —
   directly against rule 21;
3. rule 20's example of a step that needs no `test_data` licensed a step that
   names the fields it fills to supply none.

So these tests come in two halves: the prose now says the right thing, and a
suite shaped like the live failure is still rejected while a compliant one is
accepted. The second half matters more — it is what proves the fix is about
reproducibility and not about relaxing anything.

Offline throughout: `FakeProvider` only, no key, no network, no tokens.
"""

import json
import uuid
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.config import Settings
from app.core.errors import (
    LLMError,
    TestSuiteQualityError,
    TestSuiteSizeError,
    TraceabilityError,
)
from app.models.artifact import TestCaseVersion as SuiteVersionRow
from app.schemas.testing import TestSuite
from app.testgen.prompt import (
    OUTPUT_DISCIPLINE_RULES,
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    TEST_QUALITY_RULES,
)
from app.testgen.quality import check_quality
from app.testgen.service import (
    MAX_REPAIR_ATTEMPTS,
    PURPOSE,
    REPAIR_PURPOSE,
    TestGenerationService,
)
from tests.fakes import FakeProvider
from tests.testgen_fixtures import (
    Seeded,
    seed_approved,
    suite_with_an_unsourced_case,
    valid_suite_payload,
)

pytestmark = pytest.mark.usefixtures("db_session")


@pytest.fixture
def seeded(db_session: Session) -> Seeded:
    return seed_approved(db_session)


def service(provider: FakeProvider) -> TestGenerationService:
    """A service at the live single-call default: no repair to lean on."""
    return TestGenerationService(
        provider=provider, settings=Settings(_env_file=None, testgen_max_gap_fill_passes=0)
    )


def with_qa_case(seeded: Seeded, **overrides: Any) -> dict[str, Any]:
    """The passing suite, with its first case replaced by `overrides`."""
    payload = valid_suite_payload(seeded)
    payload["qa"][0] = {**payload["qa"][0], **overrides}
    return payload


def versions_for(db_session: Session, project_id: uuid.UUID) -> list[SuiteVersionRow]:
    return list(
        db_session.execute(
            sa.select(SuiteVersionRow).where(SuiteVersionRow.project_id == project_id)
        ).scalars()
    )


def problem_kinds(payload: dict[str, Any]) -> list[str]:
    return [problem.kind for problem in check_quality(TestSuite.model_validate(payload))]


# --- 1. the prompt asks for the mechanism, and shows one ------------------------


def test_rule_21_tells_the_model_to_write_the_mechanism_not_the_state() -> None:
    """The positive exemplar rules 19 and 20 had and rule 21 did not."""
    assert "**Write the mechanism, not the state.**" in TEST_QUALITY_RULES
    assert "**Write the mechanism, not the state.**" in SYSTEM_PROMPT


def test_rule_21_shows_a_compliant_precondition_for_a_bare_state() -> None:
    """A rejected state beside the precondition that would have passed.

    Both halves matter: the bare form is what the live run produced, and the
    rewritten form is what `app.testgen.quality._SETUP_MECHANISMS` accepts.
    """
    assert '"Zero stock"' in TEST_QUALITY_RULES
    assert "seed the product with stock 0 through the inventory fixture" in TEST_QUALITY_RULES
    assert '"Payment timeout"' in TEST_QUALITY_RULES
    assert "configure the payment stub to time out" in TEST_QUALITY_RULES


def test_rule_21_names_the_states_the_live_run_failed_on() -> None:
    """Generic state words, not this application's screens or test IDs.

    The list is the vocabulary of non-default records — it must stay domain
    agnostic, so the assertion is that the *states* are named and that no
    ShopSphere identifier leaked into the prompt with them.
    """
    for state in ("pending", "timed out", "refunded", "restricted", "out of stock"):
        assert state in TEST_QUALITY_RULES, state

    lowered = SYSTEM_PROMPT.lower()
    for leak in ("shopsphere", "qa-008", "qa-022", "product-details"):
        assert leak not in lowered, f"{leak} must not be hardcoded in the prompt"


def test_rule_21_says_what_to_do_when_the_source_cannot_support_a_mechanism() -> None:
    """The honest escape hatch: mark the limit, do not invent a fixture.

    Without this the fix would push the model from one failure into a worse
    one — inventing an admin screen or an API that no segment establishes.
    """
    assert "rather than inventing a mechanism" in TEST_QUALITY_RULES
    assert (
        "claim no fixture, API or admin screen that the source does not support"
        in TEST_QUALITY_RULES
    )


def test_rule_15_no_longer_argues_against_preconditions() -> None:
    """The contradiction that made rule 21 lose.

    The compact-shape list is what a model follows when it is being terse, and
    it used to end at "never one the `screen_id` already implies".
    """
    assert "always one for a record in a non-default state" in OUTPUT_DISCIPLINE_RULES
    assert "which rule 21 says how to write" in OUTPUT_DISCIPLINE_RULES


def test_rule_20_requires_values_for_the_fields_a_step_names() -> None:
    """The `missing_test_data` half of the live failure.

    "Fill all fields but leave Accept Terms unchecked" names the fields it
    fills, so it carries their values; the old wording's example of a step that
    needs none read as permission.
    """
    assert "step that names the fields it fills carries their values" in TEST_QUALITY_RULES
    # The genuine null case survives: a step adding no input of its own.
    assert "Use null when the step supplies no input of its own" in TEST_QUALITY_RULES


# --- 2. the failing shapes are still rejected ----------------------------------
#
# The point of the exercise. A prompt change cannot be trusted to have left the
# gate alone, so these drive the real service over the real validator.


@pytest.mark.parametrize(
    "precondition",
    [
        "Zero stock",
        "stock of 5",
        "Discontinued item",
        "duplicate payment",
        "Payment timeout",
        "Pending payment",
        "failed refund",
    ],
)
def test_a_bare_state_precondition_is_still_rejected(
    db_session: Session, seeded: Seeded, precondition: str
) -> None:
    """Each state from the live failure, named without a mechanism."""
    payload = with_qa_case(
        seeded,
        title="the case depends on a special state",
        preconditions=[precondition],
    )

    with pytest.raises(TestSuiteQualityError) as exc:
        service(FakeProvider.always(payload)).generate(db_session, project_id=seeded.project_id)

    assert "unreproducible_precondition" in exc.value.details["problem_kinds"]
    assert versions_for(db_session, seeded.project_id) == [], "nothing is persisted"


def test_a_step_that_consumes_input_without_data_is_still_rejected(
    db_session: Session, seeded: Seeded
) -> None:
    """The live run's one `missing_test_data` case, verbatim in shape."""
    payload = with_qa_case(
        seeded,
        title="registration requires the terms to be accepted",
        # No precondition either: rule 20 accepts a value stated there
        # instead, and the live case stated one in neither place.
        preconditions=[],
        steps=[{"action": "Fill all fields but leave Accept Terms unchecked"}],
    )

    with pytest.raises(TestSuiteQualityError) as exc:
        service(FakeProvider.always(payload)).generate(db_session, project_id=seeded.project_id)

    assert "missing_test_data" in exc.value.details["problem_kinds"]
    assert versions_for(db_session, seeded.project_id) == []


# --- 3. the compliant shapes are accepted --------------------------------------


@pytest.mark.parametrize(
    "precondition",
    [
        "Seed the product with stock 0 through the inventory fixture",
        "Seed a user with three failed attempts through the account factory",
        "Configure the payment stub to time out on the authorize call",
        "Create a refund in the failed state through the admin API",
        "Simulate a duplicate payment by replaying the gateway webhook",
    ],
)
def test_a_precondition_naming_its_mechanism_is_accepted(seeded: Seeded, precondition: str) -> None:
    """The rewritten form of each rejected state passes the gate.

    Asserted against the validator directly, because the claim is about this
    one case rather than about the whole run.
    """
    payload = with_qa_case(
        seeded,
        title="the case depends on a special state",
        preconditions=[precondition],
    )

    assert problem_kinds(payload) == []


def test_a_compliant_suite_generates_and_persists_one_version(
    db_session: Session, seeded: Seeded
) -> None:
    """End to end: a reproducible suite reaches the database.

    The counterpart every rejection test needs — a gate that refused
    everything would pass all of them.
    """
    payload = with_qa_case(
        seeded,
        title="checkout is blocked when the product is out of stock",
        preconditions=["Seed the product with stock 0 through the inventory fixture"],
        steps=[
            {"action": "Open the product page", "test_data": "SKU-1"},
            {"action": "Add to cart"},
        ],
        expected_result="'Out of stock' is shown and the cart stays empty",
    )

    response = service(FakeProvider.always(payload)).generate(
        db_session, project_id=seeded.project_id
    )

    assert response.test_suite_version.version_no == 1
    assert len(versions_for(db_session, seeded.project_id)) == 1


def test_a_step_with_its_values_is_accepted(seeded: Seeded) -> None:
    """The `missing_test_data` case, corrected rather than deleted."""
    payload = with_qa_case(
        seeded,
        title="registration requires the terms to be accepted",
        steps=[
            {
                "action": "Fill every field and leave Accept Terms unchecked",
                "test_data": "name=Test User, email=user@example.com, password=Passw0rd!",
            },
            {"action": "Submit"},
        ],
    )

    assert problem_kinds(payload) == []


# --- 4. what must not have moved -----------------------------------------------


def test_the_qa_step_floor_is_untouched(seeded: Seeded) -> None:
    """Version 8's rule survives version 9: `steps` is never empty.

    Pinned here because this fix edited rule 20, which is the rule next to it.
    """
    payload = with_qa_case(seeded, steps=[])

    with pytest.raises(ValidationError) as exc:
        TestSuite.model_validate(payload)
    assert "steps" in str(exc.value)

    assert "**Every QA case has at least one step.**" in SYSTEM_PROMPT


def test_the_gate_is_still_blind_to_the_input_modality(seeded: Seeded) -> None:
    """A transcript-derived case is held to exactly this bar, and no other.

    The prompt is shared by every modality, so a change made for a prose
    failure must not give a transcript-derived suite a different verdict.
    `tests/test_testgen_cross_modality.py` owns the broader claim; this pins
    the two shapes this fix is about.
    """
    bare = with_qa_case(seeded, preconditions=["Payment timeout"])
    reproducible = with_qa_case(seeded, preconditions=["Configure the payment stub to time out"])

    # The verdict follows the precondition's content, never the segment's
    # `source_type` — which no quality check reads.
    assert problem_kinds(bare) == ["unreproducible_precondition"]
    assert problem_kinds(reproducible) == []


# --- 5. `test_data`: null or a non-empty string, never "" ----------------------
#
# Prompt v10. A later live run answered `qa.8.steps.0.test_data` with `""` and
# Pydantic rejected the suite with `string_too_short`. The bound is real
# (`VerbatimStr` is `min_length=1`) and, like every length bound, it never
# reaches the model: `app.llm.gemini` keeps no `minLength`, so the decoder is
# offered a bare `string | null`. Version 9's wording had invited the empty
# string by saying a field left blank still "carries those values".
#
# The gate is unchanged; what changed is that the prompt now names both legal
# shapes. These tests pin the contract and the prose together, because the
# contract alone was already correct when the failure happened.

#: The value the contract refuses, and why.
#:
#: Whitespace-only was here too, under `QATestStep._test_data_not_blank`, and
#: a ParcelPilot generation proved that wrong - see
#: `test_a_whitespace_only_value_is_data_and_is_kept` below. `""` is unchanged
#: and is the bound the recorded live failure actually tripped.
REJECTED_TEST_DATA = [
    ("", "string_too_short"),
]


@pytest.mark.parametrize(("value", "reason"), REJECTED_TEST_DATA)
def test_an_empty_test_data_is_refused_by_the_contract(
    seeded: Seeded, value: str, reason: str
) -> None:
    """`""` is a second spelling of null, and `min_length` still refuses it."""
    payload = with_qa_case(
        seeded,
        steps=[{"action": "Enter the email address", "test_data": value}],
    )

    with pytest.raises(ValidationError) as exc:
        TestSuite.model_validate(payload)
    assert reason in str(exc.value)


def test_a_whitespace_only_value_is_data_and_is_kept(seeded: Seeded) -> None:
    """The ParcelPilot case, which the contract used to make unexpressible.

    A whitespace-only input is what a blank-field validation test enters, and
    `VerbatimStr` exists precisely so that padding survives parsing. The value
    is kept exactly, because a test that enters three spaces and stores two is
    testing something else.
    """
    payload = with_qa_case(
        seeded,
        steps=[
            {
                "action": "Enter only spaces in Sender name and try to save.",
                "test_data": "   ",
            }
        ],
    )

    suite = TestSuite.model_validate(payload)

    assert suite.qa[0].steps[0].test_data == "   "
    assert problem_kinds(payload) == [], "and the gate has no objection either"


def test_the_two_rules_about_a_blank_input_are_jointly_satisfiable(
    seeded: Seeded,
) -> None:
    """The contradiction two paid generations were spent on.

    The action consumes an input, so `app.testgen.quality` requires one; the
    input under test is whitespace, so the only truthful value is whitespace.
    While the contract refused that value there was no answer a model could
    give that kept the case: null was `missing_test_data`, and any non-blank
    value tested something the case does not claim.
    """
    action = "Enter only spaces in Sender name and try to save."
    truthful = with_qa_case(seeded, steps=[{"action": action, "test_data": "   "}])
    emptied = with_qa_case(seeded, steps=[{"action": action, "test_data": None}])

    assert problem_kinds(truthful) == [], "the truthful value is now expressible"
    assert problem_kinds(emptied) == ["missing_test_data"], "and null still is not"


def test_an_empty_test_data_fails_the_run_and_persists_nothing(
    db_session: Session, seeded: Seeded
) -> None:
    """The live failure end to end, at the single-call default.

    The provider boundary is where this is caught, so the error is the
    schema-validation one rather than a quality problem.
    """
    payload = with_qa_case(
        seeded,
        steps=[{"action": "Enter the email address", "test_data": ""}],
    )

    with pytest.raises(Exception) as exc:  # LLMError from the provider boundary
        service(FakeProvider.always(payload)).generate(db_session, project_id=seeded.project_id)

    assert "schema" in str(exc.value).lower()
    assert versions_for(db_session, seeded.project_id) == []


def test_null_test_data_is_accepted_for_a_step_that_supplies_no_input(
    seeded: Seeded,
) -> None:
    """The legitimate null: a step adding no input of its own."""
    payload = with_qa_case(
        seeded,
        steps=[
            {"action": "Enter the email address", "test_data": "user@example.com"},
            {"action": "Submit the form", "test_data": None},
        ],
    )

    assert TestSuite.model_validate(payload)
    assert problem_kinds(payload) == []


def test_a_deliberately_blank_field_is_described_rather_than_left_empty(
    seeded: Seeded,
) -> None:
    """The representation v10 asks for, and the one the gate accepts.

    The case still tests an unchecked box; it says so in words beside the
    values it does supply, instead of encoding "blank" as an empty string.
    """
    payload = with_qa_case(
        seeded,
        title="registration requires the terms to be accepted",
        preconditions=[],
        steps=[
            {
                "action": "Fill every field and leave Accept Terms unchecked",
                "test_data": (
                    "email user@example.com, password Passw0rd!, Accept Terms left unchecked"
                ),
            },
            {"action": "Submit"},
        ],
        expected_result="'Accept the terms to continue' is shown",
    )

    assert TestSuite.model_validate(payload)
    assert problem_kinds(payload) == []


def test_padding_is_still_preserved_as_data(seeded: Seeded) -> None:
    """`VerbatimStr`, not `NonEmptyStr`: surrounding whitespace is the value.

    Pinned beside the empty-string rule because the two are one step apart: a
    fix that refused padding to refuse `""` would silently break every trimming
    case.
    """
    payload = with_qa_case(
        seeded,
        steps=[{"action": "Enter an email with padding", "test_data": "  Test@Example.com  "}],
    )

    suite = TestSuite.model_validate(payload)
    assert suite.qa[0].steps[0].test_data == "  Test@Example.com  "


def test_rule_20_states_both_legal_shapes_of_test_data() -> None:
    """The prose half: the wire carries `string | null` and nothing more."""
    assert (
        '**`test_data` is either null or a non-empty string; `""` is never valid.**'
        in TEST_QUALITY_RULES
    )
    assert "Use null when the step supplies no input of its own" in TEST_QUALITY_RULES
    assert "never written as an empty string" in TEST_QUALITY_RULES
    # And it reaches the model, not just the module.
    assert '`""` is never valid' in SYSTEM_PROMPT


def test_rule_20_shows_how_to_describe_a_blank_field() -> None:
    """The exemplar, so "leave it unchecked" has a representation to use."""
    assert "is *described* in that same non-empty \nstring" in TEST_QUALITY_RULES or (
        "is *described* in that same non-empty" in TEST_QUALITY_RULES
    )
    assert '"email user@example.com, Accept Terms left unchecked"' in TEST_QUALITY_RULES


# --- 6. an observation step is not a data-entry step ---------------------------
#
# Prompt v11's other half, and the one that is a *validator* bug rather than an
# instruction gap. Several `_DATA_VERBS` are also ordinary nouns, and a
# verification step is exactly where they appear as nouns, so
# "Verify screen layout contains no input fields" was reported as consuming an
# input. Rejecting a suite for that teaches a generator to stop writing
# verification steps, which is the opposite of what the gate is for.
#
# The rule is that the imperative verb governs: a step's action is an
# instruction, so what it opens with says what it does.

#: Observation actions whose nouns collide with the data verbs. Each one was a
#: false positive; none of them enters anything.
OBSERVATION_ACTIONS = [
    "Verify screen layout contains no input fields",
    "Confirm the field type is password",
    "Check that the upload button is disabled",
    "Observe a set of options is shown",
    "Ensure no input is required on this screen",
    "Review the uploaded file list",
    "Inspect the form for a type mismatch",
    "Assert the search input is focused",
]

#: Actions that really do consume a value, which must still be required.
ENTRY_ACTIONS = [
    "Enter the email address",
    "Fill all fields but leave Accept Terms unchecked",
    "Type the coupon code",
    "Provide the password",
    "Upload the receipt",
    "Set the quantity",
    "Apply the coupon",
    # Leads with a data verb, so the observation at the end does not excuse it.
    "Enter the code and verify the error",
]


def one_step_case(seeded: Seeded, action: str) -> dict[str, Any]:
    """The passing suite, with its first case reduced to one step and no data."""
    return with_qa_case(
        seeded,
        title="a case with a single step",
        preconditions=[],
        steps=[{"action": action}],
    )


@pytest.mark.parametrize("action", OBSERVATION_ACTIONS)
def test_an_observation_step_needs_no_test_data(seeded: Seeded, action: str) -> None:
    """A step that only looks at something is complete with `test_data` null."""
    assert problem_kinds(one_step_case(seeded, action)) == [], action


@pytest.mark.parametrize("action", ENTRY_ACTIONS)
def test_an_entry_step_still_requires_test_data(seeded: Seeded, action: str) -> None:
    """The gate is unchanged where it was right: these consume a value.

    The counterpart that makes the fix a correction rather than a relaxation —
    without it, excusing the false positives could have excused everything.
    """
    assert problem_kinds(one_step_case(seeded, action)) == ["missing_test_data"], action


@pytest.mark.parametrize("action", ENTRY_ACTIONS)
def test_an_entry_step_is_satisfied_by_a_value(seeded: Seeded, action: str) -> None:
    """And supplying the value clears it, for every one of them."""
    payload = with_qa_case(
        seeded,
        title="a case with a single step",
        preconditions=[],
        steps=[{"action": action, "test_data": "email user@example.com, quantity 2"}],
    )

    assert problem_kinds(payload) == [], action


def test_the_guard_is_anchored_to_the_leading_verb(seeded: Seeded) -> None:
    """Not a keyword search: an observation verb later in the sentence is the
    object of the step, not the act.

    This is what stops the fix from becoming a way to opt out of the data
    requirement by appending "and verify the result" to any action.
    """
    buried = one_step_case(seeded, "Enter the email address and verify the error")
    leading = one_step_case(seeded, "Verify the error after the email is entered")

    assert problem_kinds(buried) == ["missing_test_data"]
    assert problem_kinds(leading) == []


def test_rule_21_says_where_the_mechanism_goes() -> None:
    """v11: the validator reads `preconditions`, so the prompt names it.

    `app.testgen.quality` builds its evidence from `preconditions` and each
    step's `test_data`. A mechanism written into the title or the action is
    invisible to it, and nothing in the prompt had said so.
    """
    assert "must say **in `preconditions`, how that state is produced**" in TEST_QUALITY_RULES
    assert "in `preconditions`" in SYSTEM_PROMPT


# --- 7. a step that deliberately submits nothing --------------------------------
#
# The last live false positive. "Click Log In button without entering data" is a
# negative case whose whole point is the empty submission: `_DATA_VERBS` matched
# `entering` and the `without` governing it was ignored, so a correct test was
# reported as missing its value.
#
# The distinguishing signal is **order**, not vocabulary. A step that enters
# something and then leaves something else alone names the entry first; a step
# that enters nothing has no data verb before the negating phrase. That is what
# keeps this from becoming a way to opt out of the data requirement.

#: Actions that state they supply nothing. Each is a real test.
NO_INPUT_ACTIONS = [
    "Click Log In button without entering data",
    "Submit the form without entering the password",
    "Click Continue without any input",
    "Submit with no data",
    "Leave all input fields empty and submit",
    "Leave the password blank",
    "Submit the blank form",
    "Tap Save with empty fields",
    "Press Continue with no credentials entered",
]

#: Actions that supply a value *and* mention leaving something else alone. The
#: entry comes first, so the requirement still stands.
MIXED_ENTRY_ACTIONS = [
    "Enter the email but leave the password blank",
    "Fill all fields but leave Accept Terms unchecked",
    "Type the coupon code and leave the notes field empty",
]


@pytest.mark.parametrize("action", NO_INPUT_ACTIONS)
def test_a_step_that_submits_nothing_needs_no_test_data(seeded: Seeded, action: str) -> None:
    """An empty submission is a test, not an incomplete one."""
    assert problem_kinds(one_step_case(seeded, action)) == [], action


@pytest.mark.parametrize("action", MIXED_ENTRY_ACTIONS)
def test_a_step_that_enters_and_omits_still_requires_its_value(seeded: Seeded, action: str) -> None:
    """The asymmetry that makes the rule safe.

    Each of these says it leaves a field alone, which is exactly the phrasing
    the no-input rule recognizes — but each also enters something first, so the
    value it does supply is still required. Without this, "... but leave X
    blank" would excuse every entry action.
    """
    assert problem_kinds(one_step_case(seeded, action)) == ["missing_test_data"], action


@pytest.mark.parametrize("action", MIXED_ENTRY_ACTIONS)
def test_a_mixed_step_is_satisfied_by_naming_the_values(seeded: Seeded, action: str) -> None:
    """And describing both halves clears it, which is what rule 20 asks for."""
    payload = with_qa_case(
        seeded,
        title="a case with a single step",
        preconditions=[],
        steps=[
            {
                "action": action,
                "test_data": "email user@example.com, the other field left blank",
            }
        ],
    )

    assert problem_kinds(payload) == [], action


def test_the_no_input_rule_turns_on_order_not_keywords(seeded: Seeded) -> None:
    """One sentence, two orderings, two verdicts.

    The only difference is which comes first, which is the whole mechanism.
    """
    enters_then_omits = one_step_case(seeded, "Enter the email and leave the password blank")
    omits_only = one_step_case(seeded, "Leave the email and password blank")

    assert problem_kinds(enters_then_omits) == ["missing_test_data"]
    assert problem_kinds(omits_only) == []


def test_a_negated_claim_does_not_excuse_a_supplied_value(seeded: Seeded) -> None:
    """The other half of the gate is untouched by this rule.

    A step that says it enters nothing but supplies a value anyway is a
    contradiction the `_INPUT_CLAIMS` checks still own; the no-input rule only
    ever decides whether a *null* value is acceptable, so it cannot hide one.
    """
    payload = with_qa_case(
        seeded,
        title="rejects an email with surrounding spaces",
        preconditions=[],
        steps=[
            {
                "action": "Enter the email with surrounding spaces",
                "test_data": "user@example.com",
            }
        ],
    )

    assert problem_kinds(payload) == ["test_data_contradicts_action"]


# --- 8. the bounded repair, end to end -----------------------------------------
#
# One Swagger execution may make at most two provider calls: the generation and
# one targeted repair. The repair is handed the rejected suite and the
# validator's own per-case problems, and the **entire** pipeline runs again on
# what comes back. A repaired suite that still fails is refused; nothing
# invalid is ever persisted and there is no third call.
#
# Quality failures were excluded from repair until now, on the reasoning that
# their defects are spread across a whole suite. Four live runs disagreed: the
# problems arrived as a handful of named cases with exact paths, and a third of
# them were validator false positives rather than defects.


def repair_service(provider: FakeProvider, **overrides: Any) -> TestGenerationService:
    """A service at the shipped defaults, which now afford one repair."""
    return TestGenerationService(
        provider=provider,
        settings=Settings(_env_file=None, testgen_max_gap_fill_passes=0, **overrides),
    )


def unreproducible(seeded: Seeded) -> dict[str, Any]:
    """A suite failing exactly one repairable quality check.

    **A suspended subscription, not a locked account.** Both are bare states
    the gate rejects, and that verdict is what these tests depend on — but
    `SEGMENT_TEXTS` states the lockout rule ("Five consecutive failed sign-ins
    lock the account for 15 minutes."), so a locked account is now settled
    deterministically by `app.testgen.executability` before any repair call is
    spent. Nothing in the seeded source says how a subscription becomes
    suspended, so this state still takes the bounded model-repair path these
    tests exist to pin.

    The locked-account behaviour moved rather than disappearing:
    `tests/test_testgen_quality.py` owns both halves of it now.
    """
    return with_qa_case(
        seeded,
        title="login is blocked for a suspended subscription",
        preconditions=["Use a suspended subscription"],
    )


def test_a_valid_first_response_succeeds_in_one_call(db_session: Session, seeded: Seeded) -> None:
    """Repair is available, not mandatory: a good suite costs one call."""
    provider = FakeProvider(valid_suite_payload(seeded))

    response = repair_service(provider).generate(db_session, project_id=seeded.project_id)

    assert provider.call_count == 1
    assert provider.purposes == [PURPOSE]
    assert response.test_suite_version.version_no == 1
    assert len(versions_for(db_session, seeded.project_id)) == 1


def test_a_correctable_quality_failure_is_repaired_in_exactly_two_calls(
    db_session: Session, seeded: Seeded
) -> None:
    """The headline behaviour: one bad suite, one repair, one stored version."""
    provider = FakeProvider(unreproducible(seeded), valid_suite_payload(seeded))

    response = repair_service(provider).generate(db_session, project_id=seeded.project_id)

    assert provider.call_count == 2
    assert provider.purposes == [PURPOSE, REPAIR_PURPOSE]
    assert response.status.value == "succeeded"
    stored = versions_for(db_session, seeded.project_id)
    assert len(stored) == 1, "the repaired suite, and only it"
    # The stored artifact is the repaired one, not the rejected one.
    assert check_quality(TestSuite.model_validate(stored[0].artifact)) == []


def test_an_invalid_repaired_response_is_rejected_and_persists_nothing(
    db_session: Session, seeded: Seeded
) -> None:
    """The repair is re-validated by the whole pipeline, not trusted."""
    provider = FakeProvider(unreproducible(seeded), unreproducible(seeded))

    with pytest.raises(TestSuiteQualityError) as exc:
        repair_service(provider).generate(db_session, project_id=seeded.project_id)

    assert provider.call_count == 2, "no third call"
    assert versions_for(db_session, seeded.project_id) == []
    # The final error is actionable: it names the cases, not just the failure.
    assert exc.value.details["affected_test_ids"]
    assert exc.value.details["quality_problems"][0]["path"].startswith("qa[")


def test_a_repair_that_breaks_a_different_gate_is_still_rejected(
    db_session: Session, seeded: Seeded
) -> None:
    """Every gate runs again, not only the one that failed first.

    The repair here fixes the precondition and breaks traceability instead. A
    pipeline that re-checked only the original complaint would persist it.
    """
    provider = FakeProvider(unreproducible(seeded), suite_with_an_unsourced_case(seeded))

    with pytest.raises(TraceabilityError):
        repair_service(provider).generate(db_session, project_id=seeded.project_id)

    assert provider.call_count == 2
    assert versions_for(db_session, seeded.project_id) == []


def test_a_repair_provider_failure_causes_no_third_call(
    db_session: Session, seeded: Seeded
) -> None:
    """The repair call raising ends the run; it does not buy another."""
    provider = FakeProvider(unreproducible(seeded), LLMError("provider exploded"))

    with pytest.raises(LLMError, match="provider exploded"):
        repair_service(provider).generate(db_session, project_id=seeded.project_id)

    assert provider.call_count == 2
    assert versions_for(db_session, seeded.project_id) == []


def test_a_size_failure_still_buys_no_repair(db_session: Session, seeded: Seeded) -> None:
    """The one exclusion that survives, and why.

    An over-cap suite asked again with a larger prompt is how one truncation
    becomes two, so `TestSuiteSizeError` is refused on the first call however
    much budget the run has.
    """
    oversized = valid_suite_payload(seeded, per_screen=9)
    provider = FakeProvider.always(oversized)

    with pytest.raises(TestSuiteSizeError):
        repair_service(provider).generate(db_session, project_id=seeded.project_id)

    assert provider.call_count == 1, "a size failure is not repairable at any budget"
    assert versions_for(db_session, seeded.project_id) == []


def test_the_repair_prompt_asks_to_preserve_what_was_valid(
    db_session: Session, seeded: Seeded
) -> None:
    """Correction, not regeneration: IDs, citations and coverage must survive."""
    provider = FakeProvider(unreproducible(seeded), valid_suite_payload(seeded))
    repair_service(provider).generate(db_session, project_id=seeded.project_id)

    prompt = provider.calls[1].prompt
    assert "Change only what the problems" in prompt
    assert "keep the cases you already had" in prompt
    assert "at least one entry in `source_refs`" in prompt
    assert "QA cases for EVERY screen" in prompt


def test_the_two_call_ceiling_is_the_code_not_the_configuration(
    db_session: Session, seeded: Seeded
) -> None:
    """Raising the budget cannot add attempts: the loop is a bounded `range`."""
    provider = FakeProvider.always(unreproducible(seeded))

    with pytest.raises(TestSuiteQualityError):
        repair_service(
            provider,
            testgen_max_provider_calls_per_run=10,
            testgen_max_output_tokens_per_run=160_000,
        ).generate(db_session, project_id=seeded.project_id)

    assert provider.call_count == MAX_REPAIR_ATTEMPTS + 1 == 2


# --- 9. a failed generation must leave a record --------------------------------
#
# The gap that made the last failure undiagnosable. A generation that fails
# validation is rolled back with its run, so its `llm_calls` rows and its
# `processing_runs` row both disappear. After four rejected live runs the
# database could not answer "did the repair call run, and what did it return":
# every `processing_runs` row in the project read `succeeded`, because each
# failure had erased itself.
#
# `app.flow.service` already wrote per-call telemetry to a file, outside the
# transaction, for exactly this reason. Test generation now does the same.


def telemetry_rows(directory: Path) -> list[dict[str, Any]]:
    """Every telemetry line written under `directory`, in order."""
    rows: list[dict[str, Any]] = []
    for path in sorted(directory.glob("*.jsonl")):
        lines = path.read_text(encoding="utf-8").splitlines()
        rows += [json.loads(line) for line in lines if line.strip()]
    return rows


def test_a_rejected_generation_still_records_both_calls(
    db_session: Session, seeded: Seeded, tmp_path: Path
) -> None:
    """The record survives the rollback that erases everything else.

    Both calls are described, so the next failure can be diagnosed without
    guessing whether the repair ran.
    """
    provider = FakeProvider.always(unreproducible(seeded))

    with pytest.raises(TestSuiteQualityError):
        repair_service(provider, flow_telemetry_dir=str(tmp_path)).generate(
            db_session, project_id=seeded.project_id
        )

    # Nothing survived in the database...
    assert versions_for(db_session, seeded.project_id) == []
    # ... and the telemetry says what was spent anyway.
    rows = telemetry_rows(tmp_path)
    assert [row["purpose"] for row in rows] == [PURPOSE, REPAIR_PURPOSE]
    assert [row["attempt"] for row in rows] == [0, 1]
    assert all(row["status"] == "succeeded" for row in rows), "the calls worked"
    assert rows[-1]["calls_made"] == 2


def test_the_telemetry_names_the_prompt_version_that_produced_the_suite(
    db_session: Session, seeded: Seeded, tmp_path: Path
) -> None:
    """So a failure can be attributed to the instructions that caused it."""
    provider = FakeProvider(valid_suite_payload(seeded))
    repair_service(provider, flow_telemetry_dir=str(tmp_path)).generate(
        db_session, project_id=seeded.project_id
    )

    row = telemetry_rows(tmp_path)[0]
    assert row["prompt_version"] == PROMPT_VERSION
    assert row["segment_count"] > 0
    assert row["max_output_tokens"] > 0


def test_the_telemetry_carries_no_prompt_text_or_credential(
    db_session: Session, seeded: Seeded, tmp_path: Path
) -> None:
    """A cost record, not a transcript. Diagnostics must stay safe to keep."""
    provider = FakeProvider(valid_suite_payload(seeded))
    repair_service(provider, flow_telemetry_dir=str(tmp_path)).generate(
        db_session, project_id=seeded.project_id
    )

    blob = json.dumps(telemetry_rows(tmp_path))
    for leaked in ("APPROVED FLOW", "SOURCE SEGMENTS", "api_key", "Bearer"):
        assert leaked not in blob, leaked


def test_telemetry_is_off_when_no_directory_is_configured(
    db_session: Session, seeded: Seeded
) -> None:
    """Opt-out stays possible, and costs nothing when taken."""
    provider = FakeProvider(valid_suite_payload(seeded))
    response = repair_service(provider, flow_telemetry_dir=None).generate(
        db_session, project_id=seeded.project_id
    )

    assert response.test_suite_version.version_no == 1


# --- 10. the repair is told how to fix each kind of problem ---------------------
#
# The second half of the diagnosis. The repair instruction gave remediation
# guidance for *size* and *coverage* only - "if one says a screen is short, add
# cases" - and said nothing about how to correct an executability problem,
# which is the class that has actually been failing.


def test_the_repair_instruction_says_how_to_fix_each_quality_problem(
    db_session: Session, seeded: Seeded
) -> None:
    """Path-directed, field-level corrections, per problem kind."""
    provider = FakeProvider(unreproducible(seeded), valid_suite_payload(seeded))
    repair_service(provider).generate(db_session, project_id=seeded.project_id)
    prompt = provider.calls[1].prompt

    # Use the path; change a field, not a case.
    assert "Every problem names a " in prompt
    assert "leave every other case exactly as it is" in prompt
    # An unreproducible precondition: name the mechanism, concretely.
    assert "names the fixture, seed, factory, admin step, configuration, stub" in prompt
    assert "concretely enough for a tester or a CI job" in prompt
    # A contradicted value: match the action character for character.
    assert "matches the action character for character" in prompt
    assert "keeps its leading and trailing spaces" in prompt
    # A missing value.
    assert "put the value in" in prompt


def test_the_repair_instruction_forbids_inventing_a_mechanism(
    db_session: Session, seeded: Seeded
) -> None:
    """The failure mode the remediation guidance could otherwise cause.

    Told to make a precondition reproducible, a model with nothing to work
    from could invent an admin endpoint. The instruction says to disclose the
    limit instead, which is the honest correction.
    """
    provider = FakeProvider(unreproducible(seeded), valid_suite_payload(seeded))
    repair_service(provider).generate(db_session, project_id=seeded.project_id)
    prompt = provider.calls[1].prompt

    assert "Use only what the SOURCE SEGMENTS support" in prompt
    assert "cite the segment as `inferred`" in prompt
    assert "never invent an endpoint, an admin screen or a capability" in prompt


def test_the_repair_instruction_preserves_identity_and_citations(
    db_session: Session, seeded: Seeded
) -> None:
    """A renamed or re-cited case reads as a different one; coverage is lost."""
    provider = FakeProvider(unreproducible(seeded), valid_suite_payload(seeded))
    repair_service(provider).generate(db_session, project_id=seeded.project_id)
    prompt = provider.calls[1].prompt

    assert "Keep that case" in prompt
    assert "`source_refs` and its `screen_id` unchanged" in prompt
    assert "with the same coverage" in prompt


def test_a_padding_contradiction_is_repairable_end_to_end(
    db_session: Session, seeded: Seeded
) -> None:
    """The live run's `test_data_contradiction`, corrected on the second call.

    The first suite claims a padded input and supplies an unpadded value; the
    repair supplies the padding. The stored artifact keeps the whitespace
    verbatim, which is the whole point of `VerbatimStr`.
    """
    contradicted = with_qa_case(
        seeded,
        title="login trims and lowercases the email",
        steps=[
            {
                "action": "Enter the email with surrounding spaces and uppercase",
                "test_data": "Test@Example.com",
            },
            {"action": "Submit"},
        ],
    )
    corrected = with_qa_case(
        seeded,
        title="login trims and lowercases the email",
        steps=[
            {
                "action": "Enter the email with surrounding spaces and uppercase",
                "test_data": "  Test@Example.com  ",
            },
            {"action": "Submit"},
        ],
    )
    provider = FakeProvider(contradicted, corrected)

    response = repair_service(provider).generate(db_session, project_id=seeded.project_id)

    assert provider.call_count == 2
    assert response.status.value == "succeeded"
    stored = versions_for(db_session, seeded.project_id)[0]
    kept = TestSuite.model_validate(stored.artifact).qa[0].steps[0].test_data
    assert kept == "  Test@Example.com  ", "the repaired padding survived verbatim"
