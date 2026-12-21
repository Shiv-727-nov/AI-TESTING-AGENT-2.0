"""A generated suite must be executable, not merely valid (M5.2).

The live run that prompted this passed every M5 gate — 55 QA cases, 6 developer
cases, traceability clean — and still could not be run. Four defects, all of
them decidable from the artifact:

* a step claiming to enter an email "with spaces and uppercase" whose
  `test_data` was `Test@Example.com`;
* a lockout case whose entire precondition was "use a locked account";
* `expected_result` of "Information is shown as per marketplace support";
* an assertion comparing against `expectedDecimal`, never defined.

`app.testgen.quality` rejects those four classes and nothing semantic. This
module tests both halves of that: the defects it must catch, and — at least as
important — the legitimate cases it must leave alone. A quality gate with false
positives is worse than none, because it blocks correct work and teaches the
operator to disable it.

**One contract for every input format.** The gate takes a `TestSuite`, which is
what every adapter's segments converge on, so a PDF, a transcript and an audio
transcription are held to the same rules by construction. The last section
asserts that rather than trusting it.

**No provider is called anywhere in this file.** `FakeProvider` only.
"""

import uuid
from typing import Any

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.config import Settings
from app.core.errors import (
    LLMError,
    TestSuiteQualityError,
    TestSuiteSizeError,
    TestSuiteValidationError,
    TraceabilityError,
)
from app.llm.base import REPAIRABLE_OUTPUT
from app.models import ProcessingRun
from app.models.artifact import TestCaseVersion as SuiteVersionRow
from app.models.enums import SourceType
from app.schemas.testing import TestSuite
from app.testgen.prompt import TEST_QUALITY_RULES
from app.testgen.quality import check_quality
from app.testgen.service import (
    MAX_REPAIR_ATTEMPTS,
    REPAIR_PURPOSE,
    TestGenerationService,
)
from tests.fakes import FakeProvider
from tests.testgen_fixtures import (
    Seeded,
    developer_only_suite,
    explicit,
    qa_only_suite,
    seed_approved,
    suite_with_an_unsourced_case,
    valid_suite_payload,
)

pytestmark = pytest.mark.usefixtures("db_session")


def settings(**overrides: object) -> Settings:
    return Settings(_env_file=None, testgen_max_gap_fill_passes=0, **overrides)


def service(provider: FakeProvider, **overrides: object) -> TestGenerationService:
    return TestGenerationService(provider=provider, settings=settings(**overrides))


#: Affords the repair round — two provider calls, and the output tokens for
#: both. Used only to prove that a quality failure still does not take the
#: second call: the exclusion is a classification, not an artefact of the
#: single-call live default. Nothing here changes a production setting.
REPAIR_ENABLED = {
    "testgen_max_provider_calls_per_run": 2,
    "testgen_max_output_tokens_per_run": 32_000,
}


@pytest.fixture
def seeded(db_session: Session) -> Seeded:
    return seed_approved(db_session)


def versions_for(db_session: Session, project_id: uuid.UUID) -> list[SuiteVersionRow]:
    return list(
        db_session.execute(
            sa.select(SuiteVersionRow).where(SuiteVersionRow.project_id == project_id)
        ).scalars()
    )


def run_for(db_session: Session, project_id: uuid.UUID) -> ProcessingRun:
    return db_session.execute(
        sa.select(ProcessingRun).where(ProcessingRun.project_id == project_id)
    ).scalar_one()


# --- payload builders -------------------------------------------------------------
#
# Each one starts from the happy-path suite — 5 QA cases per screen, 2 developer
# cases, fully traceable — and changes exactly one case. Everything else stays
# valid, so a rejection is attributable to the mutation and an acceptance means
# the gate stayed silent about a legitimate case.


def with_qa_case(seeded: Seeded, **overrides: Any) -> dict[str, Any]:
    """The happy-path suite whose first `login` case carries `overrides`."""
    payload = valid_suite_payload(seeded)
    payload["qa"][0] = {**payload["qa"][0], **overrides}
    return payload


def with_developer_case(seeded: Seeded, **overrides: Any) -> dict[str, Any]:
    payload = valid_suite_payload(seeded)
    payload["developer"][0] = {**payload["developer"][0], **overrides}
    return payload


def quality_problems(payload: dict[str, Any]) -> list[str]:
    """The validator's verdict on a payload, as `kind` slugs."""
    return [problem.kind for problem in check_quality(TestSuite.model_validate(payload))]


def generate(db_session: Session, seeded: Seeded, payload: dict[str, Any]) -> Any:
    """One offline generation of `payload`, at the live single-call default."""
    provider = FakeProvider.always(payload)
    return provider, service(provider).generate(db_session, project_id=seeded.project_id)


# --- 1. test data must match the scenario -----------------------------------------


def test_an_email_normalization_step_without_the_spaces_is_rejected(
    db_session: Session, seeded: Seeded
) -> None:
    """The live defect, exactly as it was written.

    The action claims the input is padded; the value is not. The case cannot
    exercise the normalization rule it says it tests, so the suite is refused
    rather than stored as coverage of something it does not cover.
    """
    payload = with_qa_case(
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

    provider = FakeProvider.always(payload)
    with pytest.raises(TestSuiteQualityError) as exc:
        service(provider).generate(db_session, project_id=seeded.project_id)

    assert exc.value.details["problem_kinds"] == {"test_data_contradicts_action": 1}
    assert exc.value.details["affected_test_ids"] == ["QA-LOGI-001"]
    problem = exc.value.details["quality_problems"][0]
    assert problem["path"] == "qa[0].steps[0]"
    assert problem["test_id"] == "QA-LOGI-001"
    assert "no leading or trailing whitespace" in problem["detail"]
    assert "'Test@Example.com'" in problem["detail"], "the offending value is quoted"


def test_an_email_normalization_step_with_the_spaces_passes(
    db_session: Session, seeded: Seeded
) -> None:
    """The same case written correctly must not be touched."""
    payload = with_qa_case(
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

    assert quality_problems(payload) == []

    _provider, response = generate(db_session, seeded, payload)
    assert response.status.value == "succeeded"
    stored = versions_for(db_session, seeded.project_id)[0]
    kept = TestSuite.model_validate(stored.artifact).qa[0].steps[0].test_data
    assert kept == "  Test@Example.com  ", "the padding survived persistence verbatim"


@pytest.mark.parametrize(
    ("action", "value", "expected"),
    [
        # Claim and value agree — silence.
        ("Enter the email", "user@example.com", []),
        ("Enter the padded email", "  user@example.com  ", []),
        ("Enter an uppercase coupon", "SAVE10", []),
        ("Enter a lowercase email", "user@example.com", []),
        ("Enter an email with spaces", "first last@example.com", []),
        # Claim and value disagree.
        ("Enter the padded email", "user@example.com", ["test_data_contradicts_action"]),
        (
            "Register with an email containing spaces",
            "user@example.com",
            ["test_data_contradicts_action"],
        ),
        ("Enter a lowercase email", "USER@EXAMPLE.COM", ["test_data_contradicts_action"]),
        ("Enter an uppercase coupon", "save10", ["test_data_contradicts_action"]),
    ],
)
def test_an_input_claim_is_checked_against_the_value_supplied(
    seeded: Seeded, action: str, value: str, expected: list[str]
) -> None:
    """Only properties of the string itself, and only when a value was given.

    A bare "with spaces" is satisfied by *any* whitespace, because the spaces
    a case means may legitimately be inside the value; "padded" names the
    outside and is satisfied only by outer whitespace. Both still catch the
    live failure, where the value had no whitespace at all.
    """
    payload = with_qa_case(
        seeded, steps=[{"action": action, "test_data": value}, {"action": "Submit"}]
    )
    assert quality_problems(payload) == expected


@pytest.mark.parametrize(
    "action",
    ["Submit", "Click Sign in", "Open the cart", "Continue to payment", "Review the total"],
)
def test_null_test_data_on_a_click_only_action_is_allowed(seeded: Seeded, action: str) -> None:
    """Requirement: `test_data` is not demanded of every step.

    A click after earlier steps filled the form needs no input, and inventing
    one would be noise. These actions name no input, so nothing is asked of
    them.
    """
    payload = with_qa_case(
        seeded,
        steps=[
            {"action": "Enter the email", "test_data": "user@example.com"},
            {"action": action},
        ],
    )
    assert quality_problems(payload) == []


def test_a_data_dependent_action_with_no_value_or_setup_is_rejected(
    db_session: Session, seeded: Seeded
) -> None:
    """A step that consumes an input must have one somewhere.

    No `test_data`, no value in the action, no `preconditions` and no other
    step carrying data: a tester reading this case cannot run it.
    """
    payload = with_qa_case(
        seeded,
        title="login rejects an unknown coupon",
        preconditions=[],
        steps=[{"action": "Enter the coupon code"}],
    )

    provider = FakeProvider.always(payload)
    with pytest.raises(TestSuiteQualityError) as exc:
        service(provider).generate(db_session, project_id=seeded.project_id)

    assert exc.value.details["problem_kinds"] == {"missing_test_data": 1}
    assert "consumes an input" in exc.value.details["quality_problems"][0]["detail"]
    assert versions_for(db_session, seeded.project_id) == []


@pytest.mark.parametrize(
    ("steps", "preconditions"),
    [
        # The value is in the action.
        ([{"action": "Enter the coupon code SAVE10"}], []),
        ([{"action": "Enter the email 'user@example.com'"}], []),
        ([{"action": "Set the quantity to 5"}], []),
        # The value is in the preconditions.
        (
            [{"action": "Enter the coupon code"}],
            ["The coupon fixture SAVE10 is seeded and active"],
        ),
        # The value is in a sibling step.
        (
            [
                {"action": "Enter the email", "test_data": "user@example.com"},
                {"action": "Enter the password"},
            ],
            [],
        ),
    ],
)
def test_a_value_defined_anywhere_in_the_case_satisfies_the_rule(
    seeded: Seeded, steps: list[dict[str, Any]], preconditions: list[str]
) -> None:
    """Three legitimate places to put it, and any one of them is enough.

    This is the false-positive guard for the rule above: the contract asks that
    the value exist where a reader can find it, not that every step repeat it.
    """
    payload = with_qa_case(seeded, steps=steps, preconditions=preconditions)
    assert quality_problems(payload) == []


# --- 2. preconditions must be reproducible ----------------------------------------


def test_a_locked_account_case_is_repaired_from_the_rule_the_source_states(
    db_session: Session, seeded: Seeded
) -> None:
    """ "Use a locked account" is still a wish — and this source answers it.

    **Behaviour changed deliberately.** This case used to be rejected outright,
    and the gate's verdict on it is unchanged: `check_quality` still reports
    `unreproducible_precondition`, because the precondition still names no
    mechanism. What changed is what the service does next.

    `SEGMENT_TEXTS` includes "Five consecutive failed sign-ins lock the account
    for 15 minutes.", so this project's own source states how an account
    becomes locked. `app.testgen.executability` writes that procedure into the
    precondition, quoting the segment, and revalidates — which costs no
    provider call and is strictly better than refusing a suite over something
    the document already settles.

    The companion test below keeps the other half: a state the source does
    *not* explain is still rejected.
    """
    payload = with_qa_case(
        seeded,
        title="login is blocked for a locked account",
        preconditions=["Use a locked account"],
    )

    provider = FakeProvider.always(payload)
    response = service(provider).generate(db_session, project_id=seeded.project_id)

    # One call: the deterministic repair runs before the bounded re-ask.
    assert provider.call_count == 1

    stored = versions_for(db_session, seeded.project_id)
    assert len(stored) == 1
    precondition = stored[0].artifact["qa"][0]["preconditions"][0]
    assert precondition.startswith("Use a locked account"), "the author's wording is kept"
    assert "Five consecutive failed sign-ins" in precondition, "the source's own words"
    assert seeded.seg(4) in precondition, "the citation travels with the claim"

    # The repair is reported, not silent.
    assert "executability_repaired" in {w.kind for w in response.quality_warnings}


def test_a_state_the_source_cannot_explain_is_still_rejected(
    db_session: Session, seeded: Seeded
) -> None:
    """The other half: no source statement, no repair, no suite.

    Nothing in `SEGMENT_TEXTS` says how a subscription becomes suspended, so
    there is nothing to write in and the suite is refused exactly as before.
    """
    payload = with_qa_case(
        seeded,
        title="login is blocked for a suspended subscription",
        preconditions=["Use a suspended subscription"],
    )

    provider = FakeProvider.always(payload)
    with pytest.raises(TestSuiteQualityError) as exc:
        service(provider).generate(db_session, project_id=seeded.project_id)

    assert exc.value.details["problem_kinds"] == {"unreproducible_precondition": 1}
    problem = exc.value.details["quality_problems"][0]
    assert problem["path"] == "qa[0].preconditions"
    assert "suspended subscription" in problem["detail"]
    assert "fixture, seed, configuration, simulation" in problem["detail"]
    assert versions_for(db_session, seeded.project_id) == []


def test_a_state_dependent_case_with_explicit_setup_passes(
    db_session: Session, seeded: Seeded
) -> None:
    """The same case, with the mechanism named, is accepted unchanged."""
    payload = with_qa_case(
        seeded,
        title="login is blocked for a locked account",
        preconditions=[
            ("Seed the `locked_user` fixture with 5 failed attempts so the account is locked"),
        ],
    )

    assert quality_problems(payload) == []
    _provider, response = generate(db_session, seeded, payload)
    assert response.status.value == "succeeded"


@pytest.mark.parametrize(
    ("title", "precondition", "expected"),
    [
        # Recognized states, with no mechanism: rejected.
        (
            "checkout with an expired coupon",
            "Use an expired coupon",
            ["unreproducible_precondition"],
        ),
        (
            "checkout when stock is zero",
            "The product has zero stock",
            ["unreproducible_precondition"],
        ),
        (
            "checkout of a discontinued product",
            "Pick a discontinued product",
            ["unreproducible_precondition"],
        ),
        (
            "payment on a gateway timeout",
            "The payment gateway times out",
            ["unreproducible_precondition"],
        ),
        (
            "webhook replay is idempotent",
            "Send a duplicate webhook",
            ["unreproducible_precondition"],
        ),
        (
            "an unverified account cannot sign in",
            "Use an unverified account",
            ["unreproducible_precondition"],
        ),
        # The same states, with a mechanism: accepted.
        (
            "checkout with an expired coupon",
            "Seed coupon EXPIRED10 with an end date in the past",
            [],
        ),
        ("checkout when stock is zero", "Set the stock of SKU-1 to 0 via the admin API", []),
        ("payment on a gateway timeout", "Configure the gateway stub to time out", []),
        ("webhook replay is idempotent", "Simulate a duplicate delivery of event evt_1", []),
        # No recognized state at all: never asked for setup.
        ("login signs in with valid credentials", "A registered, active user exists", []),
        ("login locks after five failed attempts", "A registered, active user exists", []),
    ],
)
def test_reproducibility_is_demanded_only_for_recognized_states(
    seeded: Seeded, title: str, precondition: str, expected: list[str]
) -> None:
    """Conservative in both directions.

    The list of states is short and explicit, and any one of many mechanism
    words satisfies it — so an ordinary case is never asked to justify itself,
    and a case that genuinely needs a fixture cannot pretend it does not. The
    last two rows matter most: "locks after five failed attempts" *causes* a
    lockout rather than requiring one, so it is not a state-dependent case.
    """
    payload = with_qa_case(seeded, title=title, preconditions=[precondition])
    assert quality_problems(payload) == expected


# --- 3. expected results must be observable ---------------------------------------


@pytest.mark.parametrize(
    "expected_result",
    [
        "Information is shown as per marketplace support.",
        "The system handles this correctly.",
        "A standard status is returned.",
        "The operation succeeds.",
        "It works as expected.",
        "The behaviour is correct.",
    ],
)
def test_a_vague_expected_result_is_rejected(
    db_session: Session, seeded: Seeded, expected_result: str
) -> None:
    """Nothing a tester could pass or fail.

    The chosen contract is rejection, not a warning: the suite is persisted
    immutably and a reviewer reading it later has no way to tell an unasserted
    case from an asserted one, so it must not be stored.
    """
    payload = with_qa_case(seeded, expected_result=expected_result)

    provider = FakeProvider.always(payload)
    with pytest.raises(TestSuiteQualityError) as exc:
        service(provider).generate(db_session, project_id=seeded.project_id)

    assert exc.value.details["problem_kinds"] == {"vague_expected_result": 1}
    assert "states no observable outcome" in (exc.value.details["quality_problems"][0]["detail"])
    assert "`inference_reason`" in exc.value.details["quality_problems"][0]["detail"], (
        "the fix offered is to mark the uncertainty, not to invent precision"
    )


@pytest.mark.parametrize(
    "expected_result",
    [
        "The error 'Enter a valid email' is shown",
        "The account locks for 15 minutes",
        "The order total is 1000.00 and HTTP 201 is returned",
        "The user lands on the dashboard",
        "Submission is blocked",
        # Contains a word the vague patterns use, but asserts something.
        "The order succeeds and order id ORD-1 is displayed",
        "The operation succeeds with HTTP 204 and an empty body",
    ],
)
def test_a_precise_expected_result_is_left_alone(seeded: Seeded, expected_result: str) -> None:
    """The patterns are anchored to the whole string for this reason.

    A keyword search would reject the last two rows, which are precise results
    that happen to contain "succeeds".
    """
    payload = with_qa_case(seeded, expected_result=expected_result)
    assert quality_problems(payload) == []


# --- 4. developer tests must be implementable -------------------------------------


def test_an_assertion_against_an_undefined_placeholder_is_rejected(
    db_session: Session, seeded: Seeded
) -> None:
    """The live defect: `expectedDecimal`, compared against but never set."""
    payload = with_developer_case(
        seeded,
        title="order total is rounded to two places",
        function_under_test="order_total",
        setup=[],
        assertions=["order_total(cart) == expectedDecimal"],
    )

    provider = FakeProvider.always(payload)
    with pytest.raises(TestSuiteQualityError) as exc:
        service(provider).generate(db_session, project_id=seeded.project_id)

    assert exc.value.details["problem_kinds"] == {"undefined_expected_value": 1}
    problem = exc.value.details["quality_problems"][0]
    assert problem["path"] == "developer[0].assertions[0]"
    assert problem["test_id"] == "UT-001"
    assert "'expectedDecimal'" in problem["detail"]
    assert versions_for(db_session, seeded.project_id) == []


def test_an_exact_monetary_boundary_with_defined_setup_passes(
    db_session: Session, seeded: Seeded
) -> None:
    """The same case, done properly: the value is defined and asserted exactly.

    Both halves of rule 22's developer clause — the exact expected value *and*
    the invariant — which is what the cart-merge defect was missing.
    """
    payload = with_developer_case(
        seeded,
        title="free shipping applies at exactly 1000.00",
        component="ShippingPolicy",
        function_under_test="shipping_fee",
        setup=[
            "expectedFee = Decimal('0.00')",
            "cart = cart_factory(subtotal=Decimal('1000.00'))",
        ],
        assertions=[
            "shipping_fee(cart) == expectedFee",
            "shipping_fee(cart_factory(subtotal=Decimal('999.99'))) > Decimal('0.00')",
        ],
    )

    assert quality_problems(payload) == []
    _provider, response = generate(db_session, seeded, payload)
    assert response.status.value == "succeeded"
    assert response.test_suite_version.developer_count == 2


@pytest.mark.parametrize(
    ("setup", "assertions", "expected"),
    [
        # Defined in setup, or inlined: silence.
        (["expectedTotal = Decimal('10.00')"], ["total() == expectedTotal"], []),
        ([], ["total() == Decimal('10.00')"], []),
        ([], ["validateEmail('x') is False"], []),
        # Defined in a mock rather than setup: also enough.
        ([], ["gateway.charge() == expectedCharge"], []),
        # Undefined symbol.
        ([], ["total() == expectedTotal"], ["undefined_expected_value"]),
        # Placeholders.
        ([], ["total() == TODO"], ["placeholder_expected_value"]),
        ([], ["total() == <expected value>"], ["placeholder_expected_value"]),
        # Not an assertion at all.
        ([], ["The function works"], ["non_actionable_assertion"]),
        ([], ["assert True"], ["non_actionable_assertion"]),
        # The English word "expected" is not a symbol.
        ([], ["total() equals the expected amount of 10.00"], []),
        # An elided call is vague but not a contradiction: prompt-only.
        ([], ["evaluate(...) is True"], []),
    ],
)
def test_developer_assertions_must_name_values_they_can_resolve(
    seeded: Seeded, setup: list[str], assertions: list[str], expected: list[str]
) -> None:
    """`expected*` is only treated as a symbol when it looks like one.

    The row for "the expected amount of 10.00" is the false-positive guard: a
    prose assertion using the English word must not be mistaken for an
    undefined identifier.
    """
    mocks = ["gateway: payment gateway stub returning expectedCharge"]
    payload = with_developer_case(seeded, setup=setup, assertions=assertions, mocks_needed=mocks)
    assert quality_problems(payload) == expected


def test_a_unit_case_needing_state_must_build_it(seeded: Seeded) -> None:
    """A developer case builds its state in `setup` or replaces it in a mock."""
    bare = with_developer_case(
        seeded,
        title="is_locked is true for a locked account",
        function_under_test="is_locked",
        setup=[],
        mocks_needed=[],
        assertions=["is_locked(user) is True"],
    )
    assert quality_problems(bare) == ["unreproducible_precondition"]

    built = with_developer_case(
        seeded,
        title="is_locked is true for a locked account",
        function_under_test="is_locked",
        setup=["user = user_factory(failed_attempts=5)"],
        mocks_needed=[],
        assertions=["is_locked(user) is True"],
    )
    assert quality_problems(built) == []


# --- 5. the happy path is not disturbed -------------------------------------------


def test_the_fixture_suite_has_no_quality_problems(seeded: Seeded) -> None:
    """The broadest false-positive guard in the file.

    Ten QA cases across two screens and two developer cases, written as a
    reasonable model would write them. Every one must pass untouched, or the
    gate is too strict to ship.
    """
    assert check_quality(TestSuite.model_validate(valid_suite_payload(seeded))) == []


def test_a_fifty_five_case_suite_at_the_coverage_minimum_still_passes(
    seeded: Seeded,
) -> None:
    """The live shape: the gate must scale to a real suite without tripping."""
    payload = valid_suite_payload(seeded, per_screen=8, developer=4)
    assert len(payload["qa"]) == 16
    assert check_quality(TestSuite.model_validate(payload)) == []


# --- 6. the existing contracts are untouched --------------------------------------


def test_missing_traceability_still_fails_before_quality(
    db_session: Session, seeded: Seeded
) -> None:
    """Requirement 10: the existing gates keep their precedence.

    An uncited case is a traceability failure, and stays one — quality runs
    after it, so a suite that is wrong in a simpler way is reported that way.
    """
    provider = FakeProvider.always(suite_with_an_unsourced_case(seeded))

    with pytest.raises(TraceabilityError):
        service(provider).generate(db_session, project_id=seeded.project_id)

    assert versions_for(db_session, seeded.project_id) == []


def test_an_invented_segment_citation_still_fails(db_session: Session, seeded: Seeded) -> None:
    """A quality-perfect case may not buy itself a citation it does not have.

    The cited ID is canonical in *format* and absent from the catalogue, which
    is what keeps the traceability validator the gate here: since
    `app.testgen.references`, a malformed ID is refused earlier still, at parse
    time. `testgen_source_ref_enum_max=0` disables the provider-side enum for
    the same reason - this test is about the validator.
    """
    payload = with_qa_case(seeded, source_refs=[explicit("seg_ffffff_0001")])
    provider = FakeProvider.always(payload)

    with pytest.raises(TraceabilityError):
        service(provider, testgen_source_ref_enum_max=0).generate(
            db_session, project_id=seeded.project_id
        )


@pytest.mark.parametrize("one_sided", [qa_only_suite, developer_only_suite])
def test_both_kinds_of_case_are_still_mandatory(
    db_session: Session, seeded: Seeded, one_sided: Any
) -> None:
    """Requirement 12: refused at the schema boundary, as before."""
    provider = FakeProvider.always(one_sided(seeded))

    with pytest.raises(LLMError):
        service(provider).generate(db_session, project_id=seeded.project_id)

    assert versions_for(db_session, seeded.project_id) == []


def test_a_quality_failure_persists_nothing_and_records_why(
    db_session: Session, seeded: Seeded
) -> None:
    """Requirement 11, in full: no version, and an actionable diagnosis.

    Nothing is trimmed, rewritten or synthesised — the suite is refused whole
    and the run says which case was at fault.
    """
    payload = with_qa_case(seeded, expected_result="The system handles this correctly.")
    provider = FakeProvider.always(payload)

    with pytest.raises(TestSuiteQualityError):
        service(provider).generate(db_session, project_id=seeded.project_id)

    assert versions_for(db_session, seeded.project_id) == []
    run = run_for(db_session, seeded.project_id)
    assert run.status.value == "failed"
    assert run.test_case_version_id is None
    assert run.error_details["code"] == "test_suite_quality_error"
    assert run.error_details["details"]["affected_test_ids"] == ["QA-LOGI-001"]
    assert run.error_details["details"]["problem_count"] == 1
    # Two: the generation and the one repair it is allowed. `FakeProvider.always`
    # returns the same unusable suite to both, so the run ends on the bound.
    assert run.input_summary["provider_calls"] == 2


def test_a_quality_failure_costs_exactly_two_provider_calls(
    db_session: Session, seeded: Seeded
) -> None:
    """One repair, then stop. The bound is the point, not the repair.

    `FakeProvider.always` returns the same unusable suite both times, so this
    is the worst case: the repair is attempted once, fails the same gate, and
    the run ends. No third call, nothing persisted.
    """
    payload = with_qa_case(seeded, expected_result="The operation succeeds.")
    provider = FakeProvider.always(payload)

    with pytest.raises(TestSuiteQualityError):
        service(provider).generate(db_session, project_id=seeded.project_id)

    assert provider.call_count == 2
    assert provider.purposes == ["test_generation", REPAIR_PURPOSE]


def test_the_quality_error_is_422_and_repairable_once() -> None:
    """Two independent decisions, and this pins both.

    *What the client is told* — a `TestSuiteValidationError`, so the router's
    existing 422 branch maps it with its own `code`, no new `except` needed.

    *Whether to pay for another call* — yes, once. The class was excluded from
    repair on the reasoning that its defects are judgement failures spread
    across a whole suite; live runs returned a handful of named cases with
    exact paths instead, a third of them validator false positives. A re-ask
    carrying that list has something specific to correct.

    `TestSuiteSizeError` stays excluded, where the original reasoning holds: a
    model that already wrote too much, asked again with a larger prompt, is how
    one truncation becomes two.
    """
    quality = TestSuiteQualityError("bad", problems=["x"])

    assert isinstance(quality, TestSuiteValidationError)
    assert quality.code == "test_suite_quality_error"
    assert TestGenerationService._is_repairable(quality) is True
    assert (
        TestGenerationService._is_repairable(TestSuiteSizeError("too big", problems=["x"])) is False
    )
    assert (
        TestGenerationService._is_repairable(
            TestSuiteValidationError("unknown screen", problems=["x"])
        )
        is True
    )


def test_a_quality_failure_is_repaired_once_and_the_repair_sees_the_problems(
    db_session: Session, seeded: Seeded
) -> None:
    """The repair is targeted: it is handed the exact cases that failed.

    A re-ask that only said "try again" would be a second full-price guess.
    The prompt carries the validator's own per-case lines, so the model is
    correcting named cases rather than regenerating the suite.
    """
    # A *suspended subscription*, deliberately: nothing in `SEGMENT_TEXTS`
    # states how one is produced, so the deterministic repair cannot settle it
    # and the bounded model re-ask is still what runs. A locked account would
    # now be repaired from the source before any repair call — see
    # `test_a_locked_account_case_is_repaired_from_the_rule_the_source_states`.
    bad = with_qa_case(
        seeded,
        title="login is blocked for a suspended subscription",
        preconditions=["Use a suspended subscription"],
    )
    good = valid_suite_payload(seeded)
    provider = FakeProvider(bad, good)

    response = service(provider).generate(db_session, project_id=seeded.project_id)

    assert provider.call_count == 2
    assert provider.purposes == ["test_generation", REPAIR_PURPOSE]
    assert response.test_suite_version.version_no == 1

    repair_prompt = provider.calls[1].prompt
    assert "PREVIOUS ATTEMPT WAS REJECTED" in repair_prompt
    assert (
        "unreproducible_precondition" in repair_prompt or "suspended subscription" in repair_prompt
    )
    # The rejected artifact travels with the problems, so the paths resolve.
    assert "QA-" in repair_prompt

    # Exactly one version, from the repaired suite, and the run agrees with the
    # provider about what was spent.
    stored = versions_for(db_session, seeded.project_id)
    assert len(stored) == 1
    run = run_for(db_session, seeded.project_id)
    assert run.status.value == "succeeded"
    assert run.input_summary["provider_calls"] == 2

    # The bound is a `range`, not a loop: one repair is all there is.
    assert MAX_REPAIR_ATTEMPTS == 1


def test_only_the_two_excluded_classes_skip_the_repair_round() -> None:
    """A guard on the exclusion list, so it cannot grow by accident."""
    assert TestGenerationService._is_repairable(TraceabilityError("uncited", details={})) is True
    assert (
        TestGenerationService._is_repairable(
            LLMError("bad json", details={REPAIRABLE_OUTPUT: True})
        )
        is True
    )
    assert (
        TestGenerationService._is_repairable(
            LLMError("truncated", details={"stop_reason": "MAX_TOKENS"})
        )
        is False
    )


def test_the_stored_contract_stays_permissive_for_human_edits(
    seeded: Seeded,
) -> None:
    """Generation-only, by construction.

    `TestSuite` is what a human-edited suite is validated against, and a
    reviewer may legitimately save a case mid-edit. So the quality gate lives
    in the generation service and nowhere else: this payload parses fine as a
    stored artifact and is only refused when a *model* produces it.
    """
    poor = with_qa_case(seeded, expected_result="The operation succeeds.")

    assert TestSuite.model_validate(poor), "the stored contract still accepts it"
    assert quality_problems(poor) == ["vague_expected_result"]


def test_the_quality_module_is_called_from_generation_and_approval_only() -> None:
    """Pinned by source, because it is an architectural claim.

    When M5.2 wrote this, generation was the only caller, and the rule was
    that a future reviewer endpoint wanting these checks must opt in
    deliberately rather than inheriting them because an import happened to be
    convenient. M6's approval service is that deliberate opt-in: approving is
    the assertion that a suite is fit to export, so it re-applies the gate the
    generator was held to.

    What the list still forbids is the mistake: `app/testgen/review.py` and
    `app/testgen/review_service.py` are *not* callers, and must not become
    them. An edit is a draft — a reviewer saving a half-written precondition
    has to be able to save it — and `tests/test_testgen_review.py` pins that
    from the other side.
    """
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    callers = [
        path.relative_to(root).as_posix()
        for path in (root / "app").rglob("*.py")
        if "check_quality" in path.read_text(encoding="utf-8")
    ]
    assert sorted(callers) == [
        "app/testgen/approval_service.py",
        # The deliberate opt-in this guard exists to force. The executability
        # layer re-runs the gate to triage its problems and to revalidate a
        # deterministic repair; it decides no verdict of its own, and
        # `app/testgen/executability.py` documents why it must not.
        "app/testgen/executability.py",
        "app/testgen/quality.py",
        "app/testgen/service.py",
    ]


# --- 7. one contract for every input format ---------------------------------------


@pytest.mark.parametrize(
    "source_type",
    [
        SourceType.PDF,
        SourceType.TRANSCRIPT,
        SourceType.AUDIO,
        SourceType.MARKDOWN,
        # `HTML` is what `app.ingestion.adapters.walkthrough` records for a
        # Playwright capture. It was missing from this list, which left the
        # one modality whose reconstruction takes a different path through
        # `app.flow.service` as the only one never checked against this gate.
        SourceType.HTML,
        SourceType.TEXT,
        SourceType.DOCX,
    ],
)
def test_the_same_suite_is_judged_identically_whatever_the_input_format(
    db_session: Session, source_type: SourceType
) -> None:
    """Requirement 13: equivalent normalized content, identical verdict.

    Every adapter converges on `SourceSegment` before generation, so a Tamil
    transcript, a requirements PDF and an audio transcription reach this gate
    as the same thing. The segments here carry identical text and differ only
    in `source_type`; the quality verdict must not notice.
    """
    seeded = seed_approved(db_session, source_type=source_type)
    payload = with_qa_case(
        seeded,
        title="login is blocked for a locked account",
        preconditions=["Use a locked account"],
        expected_result="The system handles this correctly.",
    )

    provider = FakeProvider.always(payload)
    with pytest.raises(TestSuiteQualityError) as exc:
        service(provider).generate(db_session, project_id=seeded.project_id)

    assert exc.value.details["problem_kinds"] == {
        "unreproducible_precondition": 1,
        "vague_expected_result": 1,
    }
    assert exc.value.details["affected_test_ids"] == ["QA-LOGI-001"]
    assert versions_for(db_session, seeded.project_id) == []


def test_the_quality_gate_cannot_branch_on_the_input_format() -> None:
    """Asserted structurally, not by agreement.

    The validator takes a `TestSuite`, which carries no source type at all, and
    its module names none. There is therefore no per-format path to keep in
    step — which is the design, and a grep is the cheapest way to keep it.
    """
    from pathlib import Path

    import app.testgen.quality as module

    source = Path(module.__file__).read_text(encoding="utf-8")
    body = source.split('"""', 2)[2]  # past the module docstring
    for forbidden in ("source_type", "SourceType", "transcript", "walkthrough", "pdf"):
        assert forbidden not in body, forbidden


# --- 8. the prompt asks for all of it ---------------------------------------------


def test_the_prompt_states_the_quality_contract() -> None:
    """Rules 19-23, for the half no validator can decide.

    The deterministic gate catches contradictions; the prompt is what asks for
    the right boundary value, the right exact message and a marked inference
    where the source is silent. Both are needed, and neither replaces the
    other.
    """
    rules = TEST_QUALITY_RULES

    assert "EXECUTABLE CASES" in rules
    # 19: data that exercises the case, with the live failure as the example.
    assert "`  Test@Example.com  `, never `Test@Example.com`" in rules
    assert "`999.99` and `1000.00`" in rules
    # 20: where a value may live, and the two shapes `test_data` may take.
    # v10 replaced "is null when the step genuinely needs no separate input"
    # with the explicit pair, after a live run answered the bare `string | null`
    # the wire carries with `""`.
    assert '**`test_data` is either null or a non-empty string; `""` is never valid.**' in rules
    assert "Use null when the step supplies no input of its own" in rules
    assert "never two that disagree" in rules
    assert "say it is a fixture, and invent no rule to go with it" in rules
    # 21: reproducible state. v9 replaced "is not a precondition, it is a wish"
    # with the same verdict plus the compliant form beside it, after a live run
    # returned ten bare states against a rule that only showed the failing one.
    assert "**Write the mechanism, not the state.**" in rules
    assert "A bare state names what you want and not how to get it" in rules
    assert "seed the product with stock 0 through the inventory fixture" in rules
    assert "Name no real production record" in rules
    # 22: observable assertions, both kinds.
    assert "never a bare `expectedDecimal` the case never sets" in rules
    assert "assert that quantity as well as any \ninvariant" in rules or ("as well as any" in rules)
    assert "leave `file_path_hint` null unless the \nsource actually names a file" in rules or (
        "file_path_hint` null" in rules
    )
    # 23: uncertainty is preserved, never dressed up.
    assert "Precision is never invented" in rules
    assert 'confidence "inferred"' in rules
    assert "`inference_reason`" in rules
