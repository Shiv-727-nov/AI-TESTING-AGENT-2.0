"""Regressions for the first live generation's `MAX_TOKENS` truncation (M5).

What happened: an 11-screen approved flow carrying 89 rules was sent to
`gemini-3-flash-preview` with a 16,000-token output ceiling. The response spent
15,985 of it — 1,698 on thinking — and stopped at `MAX_TOKENS` with no usable
suite. Two independent causes, so two independent sets of assertions here:

* **the prompt did not bound the response.** Nothing asked for compact fields,
  nothing said to group related checks instead of writing near-duplicates, and
  nothing said to stop after the JSON. For 103 distinct testable propositions
  that reads as a request for 150+ cases.
* **the ceiling was never sized from a real approved flow.** 16,000 was the
  global `llm_max_output_tokens` default, and on Gemini 3 thinking bills inside
  it.

And one thing that was already right and must stay right: a truncated response
is **discarded**, never persisted as a partial suite, and never repaired —
re-asking costs another full generation and the repair prompt is larger than
the original.

No provider is called: the truncation is reproduced with the `LLMError` the
Gemini provider raises for `stop_reason == "MAX_TOKENS"`, built here with the
same shape (`app/llm/gemini.py` deliberately omits `REPAIRABLE_OUTPUT` from it).
"""

import uuid

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.config import Settings
from app.core.errors import LLMError, TraceabilityError
from app.llm.base import REPAIRABLE_OUTPUT
from app.models import LLMCall, ProcessingRun
from app.models.artifact import TestCaseVersion as SuiteVersionRow
from app.models.enums import LLMCallStatus, ProcessingRunStatus
from app.schemas.flow import Flow
from app.schemas.source import SourceSegment
from app.testgen.prompt import (
    DEFAULT_SUITE_LIMITS,
    OUTPUT_DISCIPLINE_RULES,
    PROMPT_VERSION,
    REFERENCE_SCREEN_COUNT,
    SYSTEM_PROMPT,
    TEST_SUITE_RULES,
    PromptContext,
    build_test_suite_prompt,
    build_test_suite_repair_prompt,
)
from app.testgen.service import MAX_REPAIR_ATTEMPTS, PURPOSE, TestGenerationService
from tests.factories import valid_flow_data
from tests.fakes import FakeProvider
from tests.testgen_fixtures import (
    FIXTURE_SCREEN_IDS,
    QA_CASES_PER_SCREEN,
    Seeded,
    qa_only_suite,
    seed_approved,
    suite_with_an_unsourced_case,
    valid_suite_payload,
)

pytestmark = pytest.mark.usefixtures("db_session")

#: The live failure, as the provider reports it. `stop_reason` is what
#: `app.llm.gemini` keys on, and the absence of `REPAIRABLE_OUTPUT` is the
#: whole point: see `app.llm.base.REPAIRABLE_OUTPUT`.
TRUNCATED = LLMError(
    "provider response hit max_tokens before completing the output",
    details={
        "provider": "gemini",
        "model": "gemini-3-flash-preview",
        "stop_reason": "MAX_TOKENS",
        "usage": {"input_tokens": 23_472, "output_tokens": 15_985},
        "thoughts_token_count": 1_698,
    },
)


def settings(**overrides: object) -> Settings:
    return Settings(_env_file=None, testgen_max_gap_fill_passes=0, **overrides)


def service(provider: FakeProvider, **overrides: object) -> TestGenerationService:
    return TestGenerationService(provider=provider, settings=settings(**overrides))


#: The configuration that **enables the repair round**. The live default is one
#: provider call (`testgen_max_provider_calls_per_run=1`), so a test that wants
#: to observe a repair has to say so — which is the point: it makes every
#: second-call test state the cost it is opting into.
REPAIR_ENABLED = {
    "testgen_max_provider_calls_per_run": 2,
    # Two calls at the 16,000 per-call ceiling. Not a relaxed guard — a sized
    # one: `test_enabling_repair_is_a_configuration_change_not_a_code_change`
    # below asserts that a run allowed two calls can afford both of them.
    "testgen_max_output_tokens_per_run": 32_000,
}

#: The fixture flow's two screens at 5 QA cases each, plus 2 developer cases.
EXPECTED_QA_COUNT = len(FIXTURE_SCREEN_IDS) * QA_CASES_PER_SCREEN
EXPECTED_DEVELOPER_COUNT = 2

#: Output cost of one case, measured from the live run's own response: ~112
#: tokens for a compact QA case, ~104 for a developer case. The per-call
#: ceiling is sized from these, so they are stated once and used by the test
#: that checks the arithmetic rather than being buried in a comment.
QA_CASE_TOKENS = 112
DEVELOPER_CASE_TOKENS = 104


def repairing_service(provider: FakeProvider, **overrides: object) -> TestGenerationService:
    """A service configured to afford one repair call."""
    return service(provider, **{**REPAIR_ENABLED, **overrides})


@pytest.fixture
def seeded(db_session: Session) -> Seeded:
    return seed_approved(db_session)


@pytest.fixture
def built_prompt() -> object:
    """A built prompt, from a small flow: the prose under test is the same."""
    context = PromptContext(project_name="Authentication Screens")
    flow = Flow.model_validate(valid_flow_data())
    segments = [
        SourceSegment.model_validate(
            {
                "segment_id": "seg_abc123_0001",
                "text": "The login screen has an email field.",
                "source_type": "pdf",
                "ordinal": 1,
            }
        )
    ]
    return build_test_suite_prompt(context, flow, segments)


def versions_for(db_session: Session, project_id: uuid.UUID) -> list[SuiteVersionRow]:
    return list(
        db_session.execute(
            sa.select(SuiteVersionRow).where(SuiteVersionRow.project_id == project_id)
        ).scalars()
    )


# --- the prompt now bounds the response -------------------------------------------


def test_the_system_prompt_carries_the_output_discipline_rules() -> None:
    assert OUTPUT_DISCIPLINE_RULES in SYSTEM_PROMPT
    assert "OUTPUT DISCIPLINE" in SYSTEM_PROMPT


def test_the_prompt_asks_for_compact_fields() -> None:
    """Requirement 3: concise titles, preconditions, steps, expected results."""
    assert "Keep every field short" in OUTPUT_DISCIPLINE_RULES
    assert "`title` is one clause" in OUTPUT_DISCIPLINE_RULES
    assert "`expected_result` is one observable outcome" in OUTPUT_DISCIPLINE_RULES
    assert "List a precondition only when" in OUTPUT_DISCIPLINE_RULES
    # Replaced the vaguer "fewest steps" with an explicit per-case maximum.
    assert "at most 6 `steps`" in OUTPUT_DISCIPLINE_RULES
    assert "at most 5 `assertions`" in OUTPUT_DISCIPLINE_RULES
    assert "one or two `source_refs`" in OUTPUT_DISCIPLINE_RULES


def test_the_prompt_forbids_prose_outside_the_json() -> None:
    assert "Write no prose outside the JSON" in OUTPUT_DISCIPLINE_RULES
    # Case-insensitive: the rule opens its sentence with "No commentary, ...".
    lowered = OUTPUT_DISCIPLINE_RULES.lower()
    for banned in ("no commentary", "no preamble", "no markdown", "no code fences"):
        assert banned in lowered, banned


def test_the_prompt_tells_the_model_to_stop_after_the_json() -> None:
    """Requirement 6, stated in the rules and again in the task line."""
    assert "STOP as soon as the JSON document is closed" in OUTPUT_DISCIPLINE_RULES
    assert "Emit nothing after it" in OUTPUT_DISCIPLINE_RULES


def test_the_prompt_prefers_grouping_over_near_duplicates() -> None:
    """Requirement 5."""
    assert "Group, do not duplicate" in OUTPUT_DISCIPLINE_RULES
    assert "belong in ONE case" in OUTPUT_DISCIPLINE_RULES
    assert "put the values in `test_data`" in OUTPUT_DISCIPLINE_RULES


def test_the_prompt_protects_the_coverage_kinds_from_being_dropped() -> None:
    """Requirement 4: compaction must not be paid for with coverage."""
    for kind in (
        "happy path",
        "negative",
        "validation",
        "boundary",
        "security/authorization",
        "state-transition",
    ):
        assert kind in TEST_SUITE_RULES, kind
    assert "never what you drop to save room" in TEST_SUITE_RULES
    assert "grouping costs no coverage" in OUTPUT_DISCIPLINE_RULES


def test_the_prompt_requires_both_qa_and_developer_cases() -> None:
    """Stated in the rules and again in the task line.

    v5 moved the wording into rule 17, which now has to carry two failures at
    once: a suite that skips screens and a suite that skips a whole section.
    The sentence names both, so the same rule rejects both.
    """
    assert "Cover every screen, and both sections, before you finish" in (OUTPUT_DISCIPLINE_RULES)
    assert "empty `developer` section however good its QA cases are" in (OUTPUT_DISCIPLINE_RULES)
    assert "do not stop until every screen has its 5 and both sections exist" in (
        OUTPUT_DISCIPLINE_RULES
    )
    assert "Write both kinds of case" in TEST_SUITE_RULES


def test_the_task_line_restates_the_bound(built_prompt: object) -> None:
    """Both halves of it: the floor the suite owes and the ceiling it may not
    pass. The floor is new in v5 — the first live run had six maximums and no
    minimum anywhere — and the task line is where the two meet, computed for
    the flow actually being sent (this fixture has two screens).
    """
    user = built_prompt.user
    assert "both `qa` and `developer` must be non-empty" in user
    assert "needs at least 5 QA cases" in user
    assert "at least 10 QA cases" in user
    assert "at least 1 developer case" in user
    assert "at most 8 QA cases for any one screen" in user
    assert "at most 12 developer cases" in user
    assert "at most 100 cases in total" in user
    assert "Combine related checks into one case" in user
    assert "stop as soon as the JSON document is closed" in user


def test_the_repair_prompt_does_not_invite_a_bigger_suite(
    built_prompt: object,
) -> None:
    """A repair that grows the suite is a second way to hit the ceiling.

    v5 made the instruction conditional rather than absolute, and it had to:
    one of the things a repair is now asked to fix is a screen with too few
    cases, and that correction *is* more cases. So the blanket "do not grow the
    suite while correcting it" became "change only what the problems name" —
    which still refuses an unprompted rewrite, and still restates every
    ceiling so the correction cannot overshoot into one.
    """
    repair = build_test_suite_repair_prompt(built_prompt, problems=["qa[0] cites nothing"])

    assert "Change only what the problems" in repair.user
    assert "keep the cases you already had, at the same size" in repair.user
    assert "if one says a screen is short, add cases for that screen" in repair.user
    assert "both `qa` and `developer` must still be non-empty" in repair.user
    assert "at least 5 and at most 8 QA cases for EVERY screen" in repair.user
    assert "at most 100 in total" in repair.user
    assert "stop as soon as the JSON document is closed" in repair.user


def test_the_prompt_version_records_the_change() -> None:
    """A stored suite must be traceable to the prompt that produced it."""
    assert PROMPT_VERSION == 22


# --- the ceilings are sized, and are used ------------------------------------------


def test_the_per_call_ceiling_is_sixteen_thousand() -> None:
    """Three runs proved the bucket was never the problem.

    16,000 truncated, 32,000 truncated, and 16,000 truncated again on the
    *repair* call. What bounds the artifact is the narrowed catalogue and the
    per-screen case caps, so the ceiling is a backstop rather than the control.

    It is back at 16,000 rather than the 12,000 this module first pinned, and
    that is a recalculation, not a retreat: 12,000 was sized for a 36-case
    suite, and a suite that must carry at least 55 QA cases for an 11-screen
    flow does not fit the same bucket. The next test does the arithmetic.
    """
    assert settings().testgen_max_output_tokens == 16_000


def test_the_repair_ceiling_matches_the_initial_one() -> None:
    """A repair returns the whole corrected suite, not a patch.

    **This assertion used to hold for the wrong reason.** The two ceilings were
    independent settings with the same literal default, so equality was a
    coincidence of the defaults and this test could not see it break: raising
    `TESTGEN_MAX_OUTPUT_TOKENS` to 40,000 left the repair at 16,000 and a live
    run truncated at 15,983 with MAX_TOKENS. The repair ceiling now *derives*
    from the generation ceiling, so the second assertion here is the one with
    teeth, and `tests/test_testgen_output_ceiling.py` holds the rest.
    """
    configured = settings()
    assert configured.testgen_repair_output_ceiling == (configured.testgen_max_output_tokens)
    raised = settings(testgen_max_output_tokens=40_000)
    assert raised.testgen_repair_output_ceiling == 40_000


def test_the_ceiling_is_sized_from_the_largest_legal_suite() -> None:
    """The bucket follows the artifact, and the artifact follows the flow.

    The real approved flow has 11 screens, so at the defaults the biggest suite
    the caps permit is 88 QA cases (8 per screen) plus 12 developer cases, and
    the smallest legal one is 55 QA plus 1 developer. At the measured per-case
    cost the worst case is ~11,100 tokens — 69% of the ceiling, leaving room
    for thinking, which bills inside it on Gemini 3.

    This is the test that fails if someone raises `max_qa_cases_per_screen`
    without raising the ceiling to match, which is the mistake that produced
    three truncations.
    """
    configured = settings()
    limits = DEFAULT_SUITE_LIMITS
    screens = REFERENCE_SCREEN_COUNT

    worst = (
        limits.allowed_qa(screens) * QA_CASE_TOKENS + limits.max_developer * DEVELOPER_CASE_TOKENS
    )
    assert worst < configured.testgen_max_output_tokens
    assert worst < 0.8 * configured.testgen_max_output_tokens, "no room for thinking"

    required = (
        limits.required_qa(screens) * QA_CASE_TOKENS + limits.min_developer * DEVELOPER_CASE_TOKENS
    )
    assert required == 55 * QA_CASE_TOKENS + DEVELOPER_CASE_TOKENS
    assert required < 0.5 * configured.testgen_max_output_tokens, (
        "the coverage the product requires must fit comfortably, not barely"
    )


def test_the_live_per_run_ceiling_is_two_calls_worth() -> None:
    """Live generation is the call plus one repair, so the ceiling covers both.

    Sized to the call count rather than raised hopefully: a repair returns the
    whole corrected suite, so it needs the same room the first call had.
    """
    configured = settings()
    assert configured.testgen_max_provider_calls_per_run == 2
    assert configured.testgen_max_output_tokens_per_run == 32_000
    assert configured.testgen_max_output_tokens_per_run == (
        configured.testgen_max_provider_calls_per_run * configured.testgen_max_output_tokens
    )


def test_repair_is_now_the_live_default_and_still_bounded_at_one() -> None:
    """It is the default, and the bound is in the code rather than the budget."""
    assert MAX_REPAIR_ATTEMPTS == 1, "one repair, enumerated by a range"
    enabled = settings(**REPAIR_ENABLED)
    assert enabled.testgen_max_provider_calls_per_run == 2
    assert settings().testgen_max_provider_calls_per_run == 2, "the live default"
    both = enabled.testgen_max_output_tokens + enabled.testgen_repair_max_output_tokens
    assert both <= enabled.testgen_max_output_tokens_per_run


def test_the_ceiling_is_not_a_blank_cheque() -> None:
    """Sized, and no larger: the *per-call* ceiling is still 16,000.

    The 32,000 that truncated was a single call given twice the room. The run
    ceiling is now 32,000 because the run may make two calls, which is a
    different claim: each call is still held to the sized 16,000.
    """
    configured = settings()
    assert configured.testgen_max_output_tokens <= 16_000
    assert configured.testgen_repair_max_output_tokens <= 16_000
    # Exactly what the live configuration can spend across the run, and no more.
    assert configured.testgen_max_output_tokens_per_run == (
        configured.testgen_max_output_tokens + configured.testgen_repair_max_output_tokens
    )


def test_thinking_is_reduced_but_still_enabled() -> None:
    """Requirement 8: thinking bills inside the output ceiling on Gemini 3."""
    configured = settings()
    assert configured.testgen_thinking_level == "low"
    assert configured.testgen_repair_thinking_level == "low"


def test_the_configured_ceiling_and_thinking_reach_the_provider(
    db_session: Session, seeded: Seeded
) -> None:
    provider = FakeProvider(valid_suite_payload(seeded))
    service(provider).generate(db_session, project_id=seeded.project_id)

    assert provider.last_call.max_output_tokens == 16_000
    assert provider.last_call.thinking_level == "low"


def test_the_repair_call_uses_the_repair_ceiling(db_session: Session, seeded: Seeded) -> None:
    provider = FakeProvider(suite_with_an_unsourced_case(seeded), valid_suite_payload(seeded))
    repairing_service(
        provider,
        testgen_repair_max_output_tokens=20_000,
        # The per-run guard still binds, so a bigger repair ceiling means
        # raising the run's budget to cover both calls rather than letting the
        # second call overrun it.
        testgen_max_output_tokens_per_run=36_000,
        testgen_repair_thinking_level="minimal",
    ).generate(db_session, project_id=seeded.project_id)

    assert provider.calls[0].max_output_tokens == 16_000
    assert provider.calls[1].max_output_tokens == 20_000
    assert provider.calls[1].thinking_level == "minimal"


def test_an_override_still_wins(db_session: Session, seeded: Seeded) -> None:
    """The ceiling is a setting, so an operator can still tune it per run."""
    provider = FakeProvider(valid_suite_payload(seeded))
    service(
        provider,
        testgen_max_output_tokens=24_000,
        # The per-run ceiling binds too, so tuning one means tuning both.
        testgen_max_output_tokens_per_run=24_000,
    ).generate(db_session, project_id=seeded.project_id)
    assert provider.last_call.max_output_tokens == 24_000


# --- a truncated response is never persisted ---------------------------------------


def test_the_truncation_the_live_run_hit_is_not_marked_repairable() -> None:
    """The precondition the next three tests rely on."""
    assert REPAIRABLE_OUTPUT not in TRUNCATED.details
    assert TestGenerationService._is_repairable(TRUNCATED) is False


def test_a_truncated_response_persists_no_suite(db_session: Session, seeded: Seeded) -> None:
    """Requirement 10: fail cleanly, never store a partial suite."""
    provider = FakeProvider(TRUNCATED)

    with pytest.raises(LLMError) as exc:
        service(provider).generate(db_session, project_id=seeded.project_id)

    assert exc.value.details["stop_reason"] == "MAX_TOKENS"
    assert versions_for(db_session, seeded.project_id) == []


def test_a_truncated_response_is_not_repaired(db_session: Session, seeded: Seeded) -> None:
    """Re-asking costs a whole generation and the repair prompt is larger."""
    provider = FakeProvider(TRUNCATED, valid_suite_payload(seeded))

    with pytest.raises(LLMError):
        service(provider).generate(db_session, project_id=seeded.project_id)

    assert provider.call_count == 1, "no second call was bought"


def test_a_truncated_run_records_the_diagnosis(db_session: Session, seeded: Seeded) -> None:
    provider = FakeProvider(TRUNCATED)
    with pytest.raises(LLMError):
        service(provider).generate(db_session, project_id=seeded.project_id)

    run = db_session.execute(
        sa.select(ProcessingRun).where(ProcessingRun.project_id == seeded.project_id)
    ).scalar_one()
    assert run.status is ProcessingRunStatus.FAILED
    assert run.test_case_version_id is None
    assert run.error_details["code"] == "llm_error"
    assert run.error_details["details"]["stop_reason"] == "MAX_TOKENS"


def test_a_truncated_call_is_audited_with_what_it_cost(db_session: Session, seeded: Seeded) -> None:
    """The most expensive outcome in the system must not record zero tokens."""
    provider = FakeProvider(TRUNCATED)
    with pytest.raises(LLMError):
        service(provider).generate(db_session, project_id=seeded.project_id)

    call = db_session.execute(
        sa.select(LLMCall).where(LLMCall.project_id == seeded.project_id)
    ).scalar_one()
    assert call.status is LLMCallStatus.FAILED
    assert call.purpose == PURPOSE
    assert call.input_tokens == 23_472
    assert call.output_tokens == 15_985
    assert call.request_metadata["max_output_tokens"] == 16_000


def test_a_truncated_repair_also_persists_nothing(db_session: Session, seeded: Seeded) -> None:
    """The second call can truncate too, and the outcome is the same."""
    provider = FakeProvider(suite_with_an_unsourced_case(seeded), TRUNCATED)

    with pytest.raises(LLMError):
        repairing_service(provider).generate(db_session, project_id=seeded.project_id)

    assert provider.call_count == 2
    assert versions_for(db_session, seeded.project_id) == []


# --- the existing design is intact -------------------------------------------------


def test_the_repair_round_is_still_bounded_at_one(db_session: Session, seeded: Seeded) -> None:
    """Requirement 9: the fix must not have loosened the bound."""
    assert MAX_REPAIR_ATTEMPTS == 1
    provider = FakeProvider.always(suite_with_an_unsourced_case(seeded))

    with pytest.raises(TraceabilityError):
        repairing_service(provider).generate(db_session, project_id=seeded.project_id)

    assert provider.call_count == 2


def test_a_rejected_suite_is_still_repaired_once_and_accepted(
    db_session: Session, seeded: Seeded
) -> None:
    provider = FakeProvider(suite_with_an_unsourced_case(seeded), valid_suite_payload(seeded))
    response = repairing_service(provider).generate(db_session, project_id=seeded.project_id)

    assert provider.call_count == 2
    assert response.test_suite_version.version_no == 1


def test_a_successful_generation_still_works_unchanged(db_session: Session, seeded: Seeded) -> None:
    """The regression guard: the happy path is untouched by all of this."""
    provider = FakeProvider(valid_suite_payload(seeded))
    response = service(provider).generate(db_session, project_id=seeded.project_id)

    assert response.status.value == "succeeded"
    assert response.test_suite_version.version_no == 1
    assert response.test_suite_version.qa_count == EXPECTED_QA_COUNT
    assert response.test_suite_version.developer_count == EXPECTED_DEVELOPER_COUNT
    assert response.traceability.ok
    assert len(versions_for(db_session, seeded.project_id)) == 1


def test_both_kinds_are_still_required_of_the_generated_suite(
    db_session: Session, seeded: Seeded
) -> None:
    """Enforced, not merely requested — now at the schema boundary."""
    provider = FakeProvider.always(qa_only_suite(seeded))

    with pytest.raises(LLMError):
        service(provider).generate(db_session, project_id=seeded.project_id)

    assert versions_for(db_session, seeded.project_id) == []
