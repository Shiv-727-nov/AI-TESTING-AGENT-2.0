"""Both kinds of case are mandatory, enforced where a model cannot ignore it (M5).

The fourth live failure, and the first that was not a truncation: the call
completed inside its budget and returned 24 QA cases with **no `developer` key
at all**.

Why that was possible, all four causes together:

* `app.schemas.TestSuite.developer` has `default_factory=list`, so it is not in
  the generated JSON schema's `required` array and has no `minItems` — the
  decoder was free to omit it;
* `TestSuite`'s own validator asks only that *one* of the two lists be filled,
  so the omission parsed cleanly;
* the prompt listed `qa` first everywhere, and rule 17 said to write the QA
  cases *then* the developer ones;
* the prompt stated six maximums and **no minimum**, while telling the model to
  stop once the useful coverage was represented.

The fix is two-layered and this module tests both layers:

* `app.testgen.schemas.GeneratedTestSuite` — the schema handed to the provider
  marks both lists required and non-empty. `required` reaches Gemini;
  `min_length` is enforced by Pydantic on parse, because
  `app.llm.gemini.gemini_response_schema` strips `minItems` deliberately.
* prompt v4 — developer cases are listed first, declared non-optional, given a
  floor of one, and explicitly protected from being squeezed out by QA. v5 kept
  every one of those properties and added the QA side of the same idea: a floor
  of 5 QA cases for **every screen** in the approved flow. The two floors are
  independent — developer cases are a separate category and never count towards
  per-screen QA coverage — which is why this module pins them separately.

The stored contract stays permissive, because a human edit may legitimately be
one-sided. `tests/test_schemas_testing.py` pins that and is untouched.

**No provider is called anywhere in this file.** `FakeProvider` only.
"""

import uuid

import pytest
import sqlalchemy as sa
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.config import Settings
from app.core.errors import LLMError, TestSuiteValidationError
from app.llm.gemini import gemini_response_schema
from app.models import ProcessingRun
from app.models.artifact import TestCaseVersion as SuiteVersionRow
from app.schemas.testing import TestSuite
from app.testgen.prompt import (
    DEFAULT_SUITE_LIMITS,
    OUTPUT_DISCIPLINE_RULES,
    PROMPT_VERSION,
    REFERENCE_SCREEN_COUNT,
    SYSTEM_PROMPT,
    TEST_SUITE_RULES,
)
from app.testgen.schemas import GeneratedTestSuite
from app.testgen.service import TestGenerationService
from tests.fakes import FakeProvider
from tests.testgen_fixtures import (
    FIXTURE_SCREEN_IDS,
    QA_CASES_PER_SCREEN,
    Seeded,
    developer_only_suite,
    qa_only_suite,
    seed_approved,
    valid_suite_payload,
)

pytestmark = pytest.mark.usefixtures("db_session")

#: Enables the repair round, so a test can show that a failure is refused on its
#: own terms rather than merely because the live default affords one call.
REPAIR_ENABLED = {
    "testgen_max_provider_calls_per_run": 2,
    # Two calls at the 16,000 per-call ceiling; see the truncation module.
    "testgen_max_output_tokens_per_run": 32_000,
}

#: The fixture flow's two screens at 5 QA cases each, plus 2 developer cases.
EXPECTED_QA_COUNT = len(FIXTURE_SCREEN_IDS) * QA_CASES_PER_SCREEN
EXPECTED_DEVELOPER_COUNT = 2


def settings(**overrides: object) -> Settings:
    return Settings(_env_file=None, testgen_max_gap_fill_passes=0, **overrides)


def service(provider: FakeProvider, **overrides: object) -> TestGenerationService:
    return TestGenerationService(provider=provider, settings=settings(**overrides))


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


# --- 1 & 2. the generation schema -------------------------------------------------


def test_the_generation_schema_requires_both_case_lists() -> None:
    schema = GeneratedTestSuite.model_json_schema()
    assert set(schema["required"]) >= {"qa", "developer"}
    assert schema["properties"]["qa"]["minItems"] == 1
    assert schema["properties"]["developer"]["minItems"] == 1


def test_the_generation_schema_rejects_zero_developer_cases(seeded: Seeded) -> None:
    with pytest.raises(ValidationError) as exc:
        GeneratedTestSuite.model_validate(qa_only_suite(seeded))

    assert "developer" in str(exc.value)


def test_the_generation_schema_rejects_zero_qa_cases(seeded: Seeded) -> None:
    with pytest.raises(ValidationError):
        GeneratedTestSuite.model_validate(developer_only_suite(seeded))


def test_the_generation_schema_rejects_an_explicitly_empty_list(seeded: Seeded) -> None:
    """`"developer": []` is as wrong as omitting the key, and caught too."""
    payload = valid_suite_payload(seeded)
    payload["developer"] = []
    with pytest.raises(ValidationError):
        GeneratedTestSuite.model_validate(payload)


def test_the_generation_schema_accepts_at_least_one_of_each(seeded: Seeded) -> None:
    payload = valid_suite_payload(seeded)
    payload["qa"] = payload["qa"][:1]
    payload["developer"] = payload["developer"][:1]

    suite = GeneratedTestSuite.model_validate(payload)
    assert len(suite.qa) == 1
    assert len(suite.developer) == 1


def test_the_requirement_survives_the_reduction_gemini_applies() -> None:
    """`required` must reach the model; `minItems` is stripped on purpose.

    `app.llm.gemini` removes the array-length keywords because a large bound was
    rejected semantically with a bare 400. So `required` is the half that
    constrains the decoder, and Pydantic is the half that catches `[]`.
    """
    reduced = gemini_response_schema(GeneratedTestSuite)

    assert set(reduced["required"]) >= {"qa", "developer"}
    assert "minItems" not in reduced["properties"]["developer"]


def test_the_stored_contract_stays_permissive(seeded: Seeded) -> None:
    """A human edit may legitimately be one-sided; M1 pins this."""
    assert TestSuite.model_validate(qa_only_suite(seeded))
    assert TestSuite.model_validate(developer_only_suite(seeded))
    assert issubclass(GeneratedTestSuite, TestSuite)


# --- 3, 4 & 5. the prompt ---------------------------------------------------------


def test_the_prompt_version_records_the_change() -> None:
    """22 adds rule 21's pointer to the TEST ENVIRONMENT section."""
    assert PROMPT_VERSION == 24


def test_the_prompt_declares_both_sections_mandatory() -> None:
    assert "neither is" in SYSTEM_PROMPT
    assert "rejected if either is empty" in SYSTEM_PROMPT
    # v5 states it in rule 17, where it sits alongside the screen-coverage
    # requirement: one rule, both ways a suite can come back incomplete.
    assert "Cover every screen, and both sections" in OUTPUT_DISCIPLINE_RULES
    assert "both sections exist" in OUTPUT_DISCIPLINE_RULES


def test_the_prompt_says_developer_cases_come_first() -> None:
    """The ordering fix survives v5, which had every reason to undo it.

    v5 is about QA coverage per screen, so the obvious drafting mistake would
    have been to put the QA work first again — and the live failure this module
    exists for is a model that wrote QA cases until it ran out of room.
    """
    assert "Write these FIRST" in SYSTEM_PROMPT
    assert "Write the developer cases first, then the QA cases screen by screen" in (
        OUTPUT_DISCIPLINE_RULES
    )
    assert "Write both kinds of case, **developer first**" in TEST_SUITE_RULES


def test_developer_is_listed_before_qa_in_the_prompt() -> None:
    """Order of presentation, not just an instruction about order."""
    assert SYSTEM_PROMPT.index("developer —") < SYSTEM_PROMPT.index("qa —")


def test_the_prompt_states_a_floor_for_each_kind() -> None:
    """The floor that was missing: six maximums and no minimum.

    v5 kept the developer floor as an absolute number and made the QA floor
    per screen, which is the product requirement: every screen in the approved
    flow owes at least `min_qa_per_screen` cases, so the suite minimum is
    derived from the flow (11 screens -> 55) rather than being a number of its
    own. Both floors are stated to the model as numbers.
    """
    limits = DEFAULT_SUITE_LIMITS
    assert f"At least {limits.min_developer}, at most {limits.max_developer}" in SYSTEM_PROMPT
    assert f"At least {limits.min_qa_per_screen} for EVERY screen" in SYSTEM_PROMPT
    assert (
        f"{limits.required_qa(REFERENCE_SCREEN_COUNT)} at minimum across this flow's "
        f"{REFERENCE_SCREEN_COUNT} screens" in SYSTEM_PROMPT
    )
    assert (
        f"Every screen in the APPROVED FLOW needs at least "
        f"{limits.min_qa_per_screen} QA cases" in OUTPUT_DISCIPLINE_RULES
    )
    assert "Those are floors, not targets to stop at" in OUTPUT_DISCIPLINE_RULES


def test_the_developer_floor_is_not_satisfied_by_qa_coverage() -> None:
    """The two floors are independent, and the prompt says so.

    A model told it owes 55 QA cases could reasonably conclude the developer
    section is the part to sacrifice. The system prompt separates them: the
    developer floor is its own number, and the QA floor is explicitly per
    screen rather than a share of some combined budget.
    """
    assert "developer — unit cases" in SYSTEM_PROMPT
    assert "qa — manual/functional cases" in SYSTEM_PROMPT
    assert "both** of these sections" in SYSTEM_PROMPT
    # A unit case targets a function, so it is not owed per screen at all.
    assert "each targeting one function of one component" in SYSTEM_PROMPT


def test_the_prompt_forbids_spending_the_budget_on_qa() -> None:
    """The live failure, forbidden in the rule that now also owns coverage.

    v5 re-aimed this sentence: the thing a model must not do is spend the whole
    response on the *first few screens*, and dropping the developer section is
    named as the other way to come back incomplete. Both are rejections, stated
    in the same breath so neither reads as the cheaper option.
    """
    assert "do NOT spend the output on the first few screens" in (OUTPUT_DISCIPLINE_RULES)
    assert "so is one with an empty `developer` section" in OUTPUT_DISCIPLINE_RULES
    assert "do not stop until every screen has its 5 and both sections exist" in (
        OUTPUT_DISCIPLINE_RULES
    )
    assert "If you are running long, make the remaining cases shorter" in (
        OUTPUT_DISCIPLINE_RULES
    ), "the response shrinks per case, never by dropping a screen or a section"


def test_the_stop_instruction_no_longer_licenses_stopping_after_qa() -> None:
    """The clause that let it stop early is gone, not merely qualified.

    v3 said to stop "as soon as the useful coverage is represented", which a
    model reading a QA-first prompt satisfied after the QA section. v4 made it
    "IN BOTH SECTIONS"; v5 replaced the clause entirely with a condition that
    cannot be met early — every screen covered *and* both sections present.
    """
    assert "stop as soon as the useful coverage is represented" not in (OUTPUT_DISCIPLINE_RULES)
    assert "do not stop until every screen has its 5 and both sections exist" in (
        OUTPUT_DISCIPLINE_RULES
    )
    # The only unconditional stop instruction left is about the JSON document.
    assert "STOP as soon as the JSON document is closed" in OUTPUT_DISCIPLINE_RULES


def test_the_prompt_says_what_developer_cases_are_for() -> None:
    """Not a duplicate of the UI cases — requirement B."""
    assert "backend and business-rule behaviour" in TEST_SUITE_RULES
    assert "rather than driving a screen" in TEST_SUITE_RULES
    assert "not duplicated in `qa`" in TEST_SUITE_RULES


def test_the_prompt_did_not_grow_substantially() -> None:
    """Compactness is a standing requirement, so it is measured every time.

    v3 was 8,158 characters, and this fix — the developer floor, the ordering,
    the developer-case guidance — cost under 1,000 by replacing text rather
    than appending to it. v5 added the per-screen arithmetic for about the same
    again. v6 appended the EXECUTABLE CASES block, which is genuinely new
    instruction rather than a rewording: ~2,900 characters, roughly 730 input
    tokens on a ~14,000-token prompt, a ~5% input cost for the rules that make
    a generated case runnable. v8 added the per-QA-case step floor for 196
    characters, stated inside rules 9 and 15 rather than as a new rule, and
    was trimmed to fit this ceiling rather than raising it — which is the
    decision this test exists to force.

    v9 is the first addition to take the other answer, deliberately: +698
    characters, and the ceiling moves 12,500 -> 13,400. Rule 21 needed a
    compliant exemplar, not a longer prohibition — it had been asking for a
    setup mechanism since v6 and a live run still returned ten bare states,
    and the two rules that contradicted it had to stop. ~175 input tokens on
    a ~14,000-token prompt buys the difference between a suite that is
    executable and one the quality gate rejects whole, which is a paid call
    lost. The margin above the current size is the same ~270 characters v6
    left, so the next addition is still a decision.

    The ceiling sits deliberately close above the current size, so the next
    addition is a decision rather than a drift. It bounds the *input* only — no
    output ceiling, provider-call count or budget assumption moves with it.

    v16 takes v9's answer again, and for a comparable reason: +1,159
    characters, the ceiling 17,800 -> 18,900. Rule 11 named six kinds of case
    while `category` carries nineteen, so twelve of them - boundary/`edge`
    among them - were reachable only by a model that read the enum and guessed
    when each applied. Stating the vocabulary costs ~230 characters; stating
    which declared thing *earns* each one is what makes it actionable rather
    than a menu. The rest is the sentence
    `app.testgen.analysis.behaviour_coverage` now measures - every declared
    validation and rule earns a case that tries to violate it - because a gate
    should ask for what it checks, and a measured all-positive suite passed
    every gate before it did.

    ~290 input tokens on a ~14,000-token prompt, roughly 2%. The alternative
    was to leave the prompt alone and let the new deterministic warning report
    the gap *after* the paid call, which spends a repair round or a reviewer's
    attention on what the instruction can prevent. The margin above the current
    size is ~211 characters, so the next addition is still a decision.

    v18 moved it again, 18,900 -> 19,800, for rule 10's grounding rule and rule
    29's `behavior_support`. Both replaced instructions that told the model to
    invent - a function name it had not seen, and a confidence it had not
    earned - so neither was trimmed to fit. The reckoning is in
    `app.testgen.prompt`'s version notes; the margin above the current size is
    ~217 characters, so the next addition is still a decision.

    v22 moved it to 20,200, for one sentence in rule 21 pointing at the TEST
    ENVIRONMENT section. The decision was the same shape as v18's: rule 21 had
    demanded a setup mechanism since v6 and simultaneously forbidden claiming
    one the source does not support, with nothing saying what it *does* -
    which is the bind that produced ten unrunnable CampusOne cases. The
    sentence was tightened twice before the bound was moved at all, and it
    buys the one thing the rule was missing. Margin above the current size is
    ~140 characters.

    v23 moved it to 20,800, for rule 28's `target` clause and a new rule 30.
    The same shape again, and measured: rule 28 had forbidden an invented
    identifier since v6 while never saying which names exist, and the stored
    YouTube suite answered with 42 invented targets out of 73 - every one of
    them a step no browser could perform. The clause now points at the
    ADDRESSABLE CONTROLS section, which is built from the same evidence index
    the conversion resolves against, so the closed set the model copies from
    is the closed set the resolver can resolve. Rule 30 is the same kind of
    gap: authentication was detected by reading a case's words, and a case
    that needs a session can now say so instead. Both rules were tightened
    (-302 characters) before the bound was moved at all. Margin above the
    current size is ~121 characters.

    v24 moved it to 21,800, for three clauses the *backend* now reads and
    previously could not. Each pays for itself in a defect that reached a real
    project, and the bound was moved because 20,800 had ~121 characters left -
    there was nothing to tighten that would have bought three rules.

    * Rule 28's `element state` clause asks the sentence to name the state.
      The conversion now reads checked, unchecked, enabled, disabled and
      focused as themselves and reports a capability gap for one no engine
      checks. Before, every state question was answered `element_visible` - so
      a case stating "the checkbox is in a checked state" was exported READY
      carrying an assertion that holds whether or not the box is checked.
    * Rule 31 now says `preconditions` **and nowhere else**, because that is
      now literally true: the classifier reads that field and no other. The
      previous one read a case's title, objective, outcome and step text, and
      refused two of the smoke test's three cases for containing the words
      "login" and "sign in" - cases whose entire purpose was to test the
      sign-in form.
    * Rule 32 is new and is the navigation boundary. A case's outcome is
      evaluated after all its steps, against whatever screen they left the
      browser on; the conversion now resolves it against that destination.
      Before, an outcome was resolved against the screen the case *started*
      on, so a case that clicked "Sign in" asserted that the link it had just
      left was still visible - a failure against an application behaving
      correctly.

    Margin above the current size is ~190 characters.
    """
    assert len(SYSTEM_PROMPT) < 21_800


# --- 6. the size caps are unchanged -----------------------------------------------


def test_the_developer_caps_are_unchanged_by_this_fix() -> None:
    """What this fix was allowed to move, and what it was not.

    The developer bounds are this fix's own subject and are untouched by the
    per-screen redesign that followed it: still a floor of 1 and a ceiling of
    12. The QA bounds *did* change — they became per-screen — because the
    product requires coverage of every screen, not a suite-wide quota. So the
    QA side is pinned in its new form rather than at its old numbers.
    """
    configured = settings()
    assert configured.testgen_min_developer_cases == 1
    assert configured.testgen_max_developer_cases == 12
    assert (DEFAULT_SUITE_LIMITS.min_developer, DEFAULT_SUITE_LIMITS.max_developer) == (
        1,
        12,
    )
    assert configured.testgen_min_qa_cases_per_screen == 5
    assert configured.testgen_max_qa_cases_per_screen == 8
    assert configured.testgen_max_total_cases == 100
    assert DEFAULT_SUITE_LIMITS.required_qa(REFERENCE_SCREEN_COUNT) == 55


def test_the_per_call_output_ceilings_are_unchanged_by_this_fix() -> None:
    """The fix made the artifact *correct*, not the bucket bigger.

    The ceiling has since been recalculated from the per-screen coverage
    requirement — 16,000, sized in `tests/test_testgen_truncation.py` — and
    that per-call number is what this test is about. The *run* ceiling later
    doubled, which is a different claim: the run may now make two calls, and
    each one is still held to the sized 16,000.
    """
    configured = settings()
    assert configured.testgen_max_output_tokens == 16_000
    assert configured.testgen_repair_max_output_tokens == 16_000
    assert configured.testgen_thinking_level == "low"
    # Two calls' worth, because the run affords the generation and one repair.
    assert configured.testgen_max_provider_calls_per_run == 2
    assert configured.testgen_max_output_tokens_per_run == 32_000


# --- 7, 8 & 9. the live failure, end to end ---------------------------------------


def test_the_live_qa_only_response_fails(db_session: Session, seeded: Seeded) -> None:
    """Requirement 7: the exact shape the live run returned.

    The reported schema name is the per-run contract built by
    `app.testgen.references` - a `GeneratedTestSuite` subclass that additionally
    binds `source_refs` to this request's catalogue. What matters here is
    unchanged: the *strict generation* contract refused a suite with no
    `developer` cases, which the permissive stored `TestSuite` would have
    accepted.
    """
    provider = FakeProvider.always(qa_only_suite(seeded))

    with pytest.raises(LLMError) as exc:
        service(provider).generate(db_session, project_id=seeded.project_id)

    assert exc.value.details["schema"] == "CitedTestSuite"
    from app.testgen.schemas import GeneratedTestSuite

    assert issubclass(
        service(provider)._suite_schema(
            service(provider)._load_scope(db_session, project_id=seeded.project_id)
        ),
        GeneratedTestSuite,
    ), "still the strict generation contract, only narrowed"


def test_the_live_qa_only_response_is_repaired_once_then_refused(
    db_session: Session, seeded: Seeded
) -> None:
    """Requirement 8: the run is BOUNDED - one generation, one repair, stop.

    **This test used to assert one call, and that was never the live behaviour.**
    `testgen_max_provider_calls_per_run` is 2 (asserted directly just above), and
    a QA-only answer is refused at *parse* time by `GeneratedTestSuite` - which
    is precisely the failure a real provider marks repairable and hands to the
    bounded loop. So production has always spent the repair here. The old
    expectation held only because `tests.fakes.FakeProvider` did not mark its
    schema rejections repairable, and a test double that is unfaithful about
    which failures are recoverable hides exactly the behaviour worth pinning.

    What matters is unchanged and is what this now asserts: the answer is never
    accepted, the second attempt is a *repair* rather than a blind retry, and
    there is no third call at any provider behaviour.
    """
    provider = FakeProvider.always(qa_only_suite(seeded))

    with pytest.raises(LLMError):
        service(provider).generate(db_session, project_id=seeded.project_id)

    assert provider.call_count == 2, "the generation and its one allowed repair"
    assert provider.purposes == ["test_generation", "test_generation_repair"]


def test_a_single_call_configuration_still_buys_exactly_one(
    db_session: Session, seeded: Seeded
) -> None:
    """And the bound is the setting, so one call is one call when asked for.

    The guarantee the test above was reaching for, pinned where it is actually
    true: at a per-run ceiling of 1 the repair cannot be afforded and the first
    rejection ends the run.
    """
    provider = FakeProvider.always(qa_only_suite(seeded))

    with pytest.raises(LLMError):
        service(provider, testgen_max_provider_calls_per_run=1).generate(
            db_session, project_id=seeded.project_id
        )

    assert provider.call_count == 1
    assert provider.purposes == ["test_generation"]


def test_the_live_qa_only_response_persists_nothing(db_session: Session, seeded: Seeded) -> None:
    """Requirement 9: no partial `TestCaseVersion`, and the run says why."""
    provider = FakeProvider.always(qa_only_suite(seeded))

    with pytest.raises(LLMError):
        service(provider).generate(db_session, project_id=seeded.project_id)

    assert versions_for(db_session, seeded.project_id) == []
    run = run_for(db_session, seeded.project_id)
    assert run.status.value == "failed"
    assert run.test_case_version_id is None
    assert run.error_details["code"] == "llm_error"


def test_a_one_sided_response_is_refused_even_with_repair_enabled(
    db_session: Session, seeded: Seeded
) -> None:
    """Enabling repair does not make a one-sided suite acceptable.

    It is allowed to re-ask once — a missing section is a small, local
    correction — but a suite that is still one-sided after that is refused, and
    nothing is stored either way.
    """
    provider = FakeProvider.always(qa_only_suite(seeded))

    with pytest.raises(LLMError):
        service(provider, **REPAIR_ENABLED).generate(db_session, project_id=seeded.project_id)

    assert versions_for(db_session, seeded.project_id) == []


def test_the_service_gate_remains_the_authority(db_session: Session, seeded: Seeded) -> None:
    """Requirement C: the deterministic check is kept, not replaced.

    Nothing a provider returns can reach it now, because the schema refuses a
    one-sided suite first. Exercised directly so it cannot rot — the service
    decides what is acceptable, not the vendor's schema compliance.
    """
    gate = service(FakeProvider())
    one_sided = TestSuite.model_validate(qa_only_suite(seeded))

    with pytest.raises(TestSuiteValidationError) as exc:
        gate._check_against_flow(one_sided, flow=seeded.flow)

    assert exc.value.details["missing_case_kinds"] == ["developer"]


def test_no_qa_case_is_converted_into_a_developer_case(db_session: Session, seeded: Seeded) -> None:
    """Requirement E: the developer cases must be genuinely generated.

    A QA-only response fails; it is never rescued by the service synthesising
    developer cases from the QA ones.
    """
    provider = FakeProvider.always(qa_only_suite(seeded))
    with pytest.raises(LLMError):
        service(provider).generate(db_session, project_id=seeded.project_id)

    assert versions_for(db_session, seeded.project_id) == []
    # And the service holds no machinery that could have done it.
    from pathlib import Path

    import app.testgen.service as module

    source = Path(module.__file__).read_text(encoding="utf-8")
    for forbidden in ("UnitTestCase(", "developer.append", "developer=["):
        assert forbidden not in source


# --- 10, 11 & 12. nothing else changed --------------------------------------------


def test_a_suite_with_both_kinds_still_succeeds(db_session: Session, seeded: Seeded) -> None:
    """Requirement 10: the happy path is untouched."""
    provider = FakeProvider(valid_suite_payload(seeded))
    response = service(provider).generate(db_session, project_id=seeded.project_id)

    assert response.status.value == "succeeded"
    assert response.test_suite_version.qa_count == EXPECTED_QA_COUNT
    assert response.test_suite_version.developer_count == EXPECTED_DEVELOPER_COUNT
    assert response.traceability.ok
    assert len(versions_for(db_session, seeded.project_id)) == 1


def test_a_suite_exactly_at_the_floors_succeeds(db_session: Session, seeded: Seeded) -> None:
    """The floors are attainable, and a suite that just meets them passes.

    This replaces an assertion that one QA case and one developer case were
    enough. They no longer are, and that is the product decision this module's
    sibling enforces: the QA floor is 5 *per screen*, so the smallest legal
    suite for this two-screen flow is 10 QA cases — while the developer floor
    is still 1, unchanged, because developer cases are not owed per screen.
    """
    payload = valid_suite_payload(seeded)
    payload["developer"] = payload["developer"][:1]

    response = service(FakeProvider(payload)).generate(db_session, project_id=seeded.project_id)
    assert (
        response.test_suite_version.qa_count,
        response.test_suite_version.developer_count,
    ) == (EXPECTED_QA_COUNT, DEFAULT_SUITE_LIMITS.min_developer)


def test_one_qa_case_per_screen_is_no_longer_enough(db_session: Session, seeded: Seeded) -> None:
    """The other half of the decision, stated as a test.

    A suite with a case for every screen used to pass — the flow was covered in
    the only sense anything checked. It is now rejected, because one case per
    screen is not a tested screen, and the rejection says which screens are
    short and by how much.
    """
    payload = valid_suite_payload(seeded, per_screen=1)
    assert len(payload["qa"]) == 2, "one case for each of the two screens"

    with pytest.raises(TestSuiteValidationError) as exc:
        service(FakeProvider.always(payload)).generate(db_session, project_id=seeded.project_id)

    assert exc.value.details["qa_cases_by_screen"] == {"login": 1, "dashboard": 1}
    assert exc.value.details["screens_below_minimum"] == {"login": 1, "dashboard": 1}
    assert exc.value.details["required_qa_cases"] == EXPECTED_QA_COUNT
    assert versions_for(db_session, seeded.project_id) == []


def test_the_stored_artifact_reads_back_through_the_permissive_contract(
    db_session: Session, seeded: Seeded
) -> None:
    """The strict schema is for generation only; storage is unchanged."""
    payload = valid_suite_payload(seeded)
    service(FakeProvider(payload)).generate(db_session, project_id=seeded.project_id)

    stored = versions_for(db_session, seeded.project_id)[0]
    assert TestSuite.model_validate(stored.artifact) == TestSuite.model_validate(payload)


def test_the_approved_flow_remains_unchanged(db_session: Session, seeded: Seeded) -> None:
    """Requirement 11."""
    import json

    from app.models import FlowVersion

    version = db_session.get(FlowVersion, seeded.approved_version_id)
    before = json.dumps(version.artifact, sort_keys=True)

    service(FakeProvider(valid_suite_payload(seeded))).generate(
        db_session, project_id=seeded.project_id
    )

    db_session.expire(version)
    assert json.dumps(version.artifact, sort_keys=True) == before
    assert version.is_current is True


def test_only_the_approved_flow_segments_are_supplied(db_session: Session, seeded: Seeded) -> None:
    """Requirement 12/F: the scope restriction survives this fix."""
    from tests.test_testgen_scope import add_unrelated_segments

    unrelated = add_unrelated_segments(db_session, seeded.project_id, 14, marker="bothkinds")
    provider = FakeProvider(valid_suite_payload(seeded))
    service(provider).generate(db_session, project_id=seeded.project_id)

    prompt = provider.last_call.prompt
    assert "SOURCE SEGMENTS (5)" in prompt
    for seg in seeded.segment_ids:
        assert f"[{seg}]" in prompt
    for seg in unrelated:
        assert seg not in prompt
