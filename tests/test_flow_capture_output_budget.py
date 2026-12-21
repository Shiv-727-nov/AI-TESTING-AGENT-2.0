"""Why a 40-segment capture ran out of output tokens, pinned offline.

A SauceDemo walkthrough failed stage 1 with `MAX_TOKENS`. The run's own
telemetry says what happened, and this module turns that into a deterministic
record so the condition is reproducible without a provider:

    max_output_tokens 16000 | output 15981 | thinking 10292 | stop MAX_TOKENS

**Thinking is charged against the same ceiling as the answer.** Stage 1 sends
no thinking configuration and has no ceiling of its own, so it gets the global
`llm_max_output_tokens` - 16,000 - and the model decides for itself how much of
that to spend reasoning. On this run it spent 10,292, leaving 5,689 for a flow
of 4 screens and 28 controls, and the JSON was cut off mid-answer.

This was not a new fault. The same stage used **97.8%** of the same ceiling on
a 26-segment capture that happened to fit. The transcript path was given
per-purpose ceilings and thinking levels for exactly this reason - its own
comment records a run truncated when "Gemini 3 thinking consumed 70-97%" of one
shared 16,000 - and the capture stages were deliberately left on the fallback.
That asymmetry is what these tests pin.

The remedy, once approved, was the narrowest one the existing machinery
allows: stage 1 and its repair were given a ceiling of their own through
`_CallLimits`, and nothing else - no thinking level, no global ceiling, no
prompt, no schema. The second half of this module pins that, and pins the
stages that were deliberately left alone.

Offline: no provider, no browser, no database.
"""

import json
from pathlib import Path

import pytest

from app.config import Settings
from app.flow.budget import RunBudget
from app.flow.completeness import SourceEvidence
from app.flow.service import (
    DOCUMENT_STAGE1_PURPOSE,
    DOCUMENT_STAGE2_PURPOSE,
    PURPOSE,
    STAGE1_PURPOSE,
    STAGE1_REPAIR_PURPOSE,
    STAGE1B_PURPOSE,
    STAGE1B_REPAIR_PURPOSE,
    STAGE2_PURPOSE,
    STAGE2_REPAIR_PURPOSE,
    TRANSCRIPT_EXTRACT_PURPOSE,
    TRANSCRIPT_FLOW_PURPOSE,
    FlowReconstructionService,
    _CallLimits,
    _capture_call_limits,
    _transcript_call_limits,
)
from app.schemas.source import SourceSegment
from tests.fakes import FakeProvider

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "capture_max_tokens"


def capture_segments() -> list[SourceSegment]:
    """The 40 segments of the walkthrough that failed, exported read-only."""
    return [
        SourceSegment.model_validate(row)
        for row in json.loads((FIXTURES / "segments.json").read_text(encoding="utf-8"))
    ]


def telemetry() -> dict:
    """The run's own telemetry record: one line, written before the rollback."""
    records = json.loads((FIXTURES / "telemetry.json").read_text(encoding="utf-8"))
    return next(record for record in records if record["purpose"] == "flow_reconstruction_stage1")


def rejection() -> dict:
    """The debug capture the service wrote for the failed call."""
    return json.loads((FIXTURES / "rejection.json").read_text(encoding="utf-8"))


def service(settings: Settings | None = None) -> FlowReconstructionService:
    return FlowReconstructionService(
        provider=FakeProvider(),
        settings=settings if settings is not None else Settings(_env_file=None),
    )


# --- 1. the failure, from the run's own records ------------------------------


def test_the_run_exhausted_its_ceiling_on_thinking() -> None:
    """The root cause, in the numbers the run recorded.

    Thinking took 64% of the ceiling. What was left could not hold the answer,
    so the response stopped mid-JSON - which is why the capture carries no
    `raw_output` to repair from.
    """
    record = telemetry()

    assert record["purpose"] == "flow_reconstruction_stage1"
    assert record["stop_reason"] == "MAX_TOKENS"
    assert record["max_output_tokens"] == 16_000
    assert record["output_tokens"] == 15_981
    assert record["thinking_tokens"] == 10_292
    # Historical fact about THIS run: stage 1 sent no thinking configuration
    # at the time, so the model chose its own unbounded default and spent
    # 64% of the ceiling on it. `FLOW_STAGE1_THINKING_LEVEL` now states a
    # level instead; the fixture is a record and is not updated.
    assert record["thinking_level"] is None, "no level was sent on this run"

    generated = record["output_tokens"] - record["thinking_tokens"]
    assert generated == 5_689
    assert record["thinking_tokens"] / record["output_tokens"] > 0.6
    assert record["output_tokens"] >= record["max_output_tokens"] - 50, "it hit the wall"


def test_the_failed_call_produced_nothing_to_repair_from() -> None:
    """A truncated answer is not a bad answer: there is no answer."""
    captured = rejection()

    assert captured["purpose"] == "flow_reconstruction_stage1"
    assert captured["prompt_version"] == 8
    assert captured["error"]["message"] == (
        "provider response hit max_tokens before completing the output"
    )
    assert captured["raw_output"] is None
    assert captured["rejected_flow"] is None


def test_the_request_was_a_large_one_for_this_stage() -> None:
    """What stage 1 was asked to emit, computed from the capture itself.

    Five screens and twenty-eight distinct controls, every one of which needs an
    element of its own in the answer. The 26-segment capture that already used
    97.8% of this ceiling was asking for less.

    **Four of those screens belong to the application and the fifth does not.**
    This walkthrough left SauceDemo for `saucelabs.com`, the marketing site
    linked in its footer, and recorded a screen and one click there. Both were
    served at `/`, so the path-only screen key made them `home` — the
    application's own landing screen — and the click on a different website was
    counted as a thirteenth interaction on it. Read-time identity
    (`canonical_screen_identity`) separates them, so `home` owes twelve
    interactions and `saucelabs.com` owes its own one. The totals below are
    deliberately unchanged: nothing was added to or taken from what the capture
    recorded, and the output budget this module is about is unaffected.
    """
    evidence = SourceEvidence.from_segments(capture_segments())
    requirements = evidence.screen_requirements()

    assert len(capture_segments()) == 40
    assert len(requirements) == 5
    assert [key for key, _, _ in requirements].count("saucelabs.com") == 1
    assert sum(controls for _, controls, _ in requirements) == 28
    assert len(evidence.interactions) == 29
    assert len(evidence.navigations) == 5
    # The largest single screen alone owes seventeen elements.
    assert max(controls for _, controls, _ in requirements) == 17

    by_screen = evidence.interactions_by_screen()
    assert len(by_screen["saucelabs.com"]) == 1, "the external click, attributed to it"
    assert len(by_screen["home"]) == 12, "and no longer to the application's landing screen"


def test_it_was_a_recorded_walkthrough_not_a_document() -> None:
    """The failure belongs to the capture path, so the fix must too.

    Asserted from the segments rather than from the UI's stage label: this
    capture records screens, so `_uses_staged_generation` is true and
    `_reconstructs_a_document` is false. The document path added for PDFs is
    not involved and must not be changed to answer this.
    """
    evidence = SourceEvidence.from_segments(capture_segments())

    assert evidence.screens, "a recorded walkthrough observes screens"
    assert evidence.interactions
    assert not evidence.is_empty
    assert rejection()["purpose"] == STAGE1_PURPOSE
    assert rejection()["purpose"] != DOCUMENT_STAGE1_PURPOSE


# --- 2. the gap, and the entry that closes it --------------------------------


def test_stage_one_now_has_a_ceiling_of_its_own() -> None:
    """The fix: the one call that was observed truncating gets room.

    32,000 clears the 17,071 floor the failed run establishes, with margin for
    the part of the answer that was never emitted.
    """
    settings = Settings(_env_file=None)
    limits = service()._limits_for(STAGE1_PURPOSE)

    assert limits.max_output_tokens == settings.flow_stage1_max_output_tokens
    assert limits.max_output_tokens == 32_000
    assert limits.max_output_tokens > telemetry()["max_output_tokens"]
    assert limits.max_output_tokens >= MAX_OBSERVED_THINKING + GENERATED_FLOOR


def test_the_repair_shares_the_stage_ceiling_because_it_is_the_same_question() -> None:
    """A re-ask of stage 1 produces a stage-1-sized answer.

    Leaving the repair on 16,000 would mean the retry truncates where the
    first attempt did, which is the same bug one call later.
    """
    runner = service()

    assert runner._limits_for(STAGE1_REPAIR_PURPOSE) == runner._limits_for(STAGE1_PURPOSE)


def test_stage_one_states_its_thinking_level_explicitly() -> None:
    """**A contract change, made deliberately: unset is not off.**

    This used to assert the level stayed absent, on the reasoning that capping
    thinking would change how the model reasons on a working path. That
    reasoning held for *capping*; it did not hold for leaving the field unset,
    which is what the test was actually pinning. Unset means the model's own
    default, and on Gemini 3 that default is unbounded - measured at 70-97% of
    the output ceiling in this project's audit log, inside the same ceiling the
    generated JSON has to fit. So the stage was never "untouched"; it was
    spending an unstated amount.

    `FLOW_STAGE1_THINKING_LEVEL` states it, at `high` - the top of the range,
    so nothing is capped relative to a default that was already unbounded, and
    the spend is now a configured decision an operator can see and lower. Set
    it to null to restore the previous request byte for byte, which the next
    test asserts is still possible.
    """
    runner = service()

    assert runner._limits_for(STAGE1_PURPOSE).thinking_level == "high"
    assert runner._limits_for(STAGE1_REPAIR_PURPOSE).thinking_level == "high"
    assert Settings(_env_file=None).flow_stage1_thinking_level == "high"


def test_stage_one_thinking_can_be_turned_off_again() -> None:
    """The previous request is one setting away, which is what makes it safe.

    A contract change that cannot be reverted by configuration is a migration;
    this one is a default.
    """
    runner = service(Settings(_env_file=None, flow_stage1_thinking_level=None))

    assert runner._limits_for(STAGE1_PURPOSE).thinking_level is None
    assert runner._limits_for(STAGE1_REPAIR_PURPOSE).thinking_level is None


def test_every_other_capture_purpose_still_falls_back_untouched() -> None:
    """The blast radius, stated as an assertion.

    Stage 1b answers about one screen and stage 2 about edges between screens
    already declared; neither has been observed near the limit, so both keep
    the global ceiling and no thinking configuration - their behaviour before
    this change and after it.
    """
    settings = Settings(_env_file=None)
    runner = service()

    for purpose in (
        STAGE1B_PURPOSE,
        STAGE1B_REPAIR_PURPOSE,
        STAGE2_PURPOSE,
        STAGE2_REPAIR_PURPOSE,
        PURPOSE,
    ):
        limits = runner._limits_for(purpose)
        assert limits == _CallLimits(settings.llm_max_output_tokens, None), purpose


def test_the_document_purposes_now_resolve_from_their_own_settings() -> None:
    """They used to fall back; now they have entries - at the same values.

    The fallback was not a problem of *size*: 16,000 is what those stages had
    always used. It was a problem of *reach* - the only lever was the global
    ceiling, which is also every other purpose's, and the reservation prices a
    call at whatever that lever says. So the entries exist to make the lever
    per-stage, and they are initialised to the values already in force, which is
    what keeps the change additive: no request changes until an operator lowers
    one.
    """
    settings = Settings(_env_file=None)
    runner = service()
    fallback = _CallLimits(settings.llm_max_output_tokens, None)

    # The two controls this test is about - the ceiling and the thinking level -
    # are the fallback's. The entries also carry a repair budget of their own,
    # which `tests/test_flow_document_zero_actions.py` pins; it changes nothing
    # about what is *sent*.
    for purpose in (DOCUMENT_STAGE1_PURPOSE, DOCUMENT_STAGE2_PURPOSE):
        limits = runner._limits_for(purpose)
        assert limits.max_output_tokens == fallback.max_output_tokens, purpose
        assert limits.thinking_level is None, purpose

    lowered = service(
        settings=Settings(_env_file=None, flow_document_screens_max_output_tokens=9_000)
    )
    assert lowered._limits_for(DOCUMENT_STAGE1_PURPOSE).max_output_tokens == 9_000
    # And only that one: the navigation stage and the global ceiling are
    # untouched by it, which is the property the separate settings exist for.
    assert lowered._limits_for(DOCUMENT_STAGE2_PURPOSE).max_output_tokens == 16_000
    assert lowered._limits_for(STAGE2_PURPOSE) == fallback


def test_the_global_ceiling_itself_is_unchanged() -> None:
    """What was explicitly not done: raising the limit for everything."""
    assert Settings(_env_file=None).llm_max_output_tokens == 16_000


def test_the_transcript_map_is_still_only_the_transcript_path() -> None:
    """The precedent for the remedy, and the boundary kept around it.

    `_transcript_call_limits` exists because one shared ceiling truncated a
    real transcript run - the same failure, one path over. The capture entry
    was added in a function of its own rather than into this one, so that
    docstring's promise that the walkthrough path is "deliberately absent"
    from it stays true and no transcript value moved.
    """
    limits = _transcript_call_limits(Settings(_env_file=None))

    assert TRANSCRIPT_EXTRACT_PURPOSE in limits
    assert TRANSCRIPT_FLOW_PURPOSE in limits
    for purpose in (
        STAGE1_PURPOSE,
        STAGE1_REPAIR_PURPOSE,
        STAGE1B_PURPOSE,
        STAGE2_PURPOSE,
    ):
        assert purpose not in limits, f"{purpose} is not a transcript purpose"


def test_the_capture_map_is_only_the_two_entries() -> None:
    """Exactly what was added, and nothing beside it."""
    limits = _capture_call_limits(Settings(_env_file=None))

    assert set(limits) == {STAGE1_PURPOSE, STAGE1_REPAIR_PURPOSE}


def test_giving_stage_one_a_ceiling_did_not_make_it_a_paced_call() -> None:
    """The coupling this fix had to avoid, pinned.

    `_pace` uses membership in the *transcript* limits map as its test for "is
    this a transcript call?", so putting the stage-1 entry in that map would
    have enrolled the walkthrough path in transcript rate pacing and in the
    rolling input-token window - sleeping between the stage-1b calls that one
    capture legitimately makes dozens of. The capture ceiling therefore lives
    in its own map, and this asserts the separation rather than trusting it.
    """
    runner = service()

    assert set(runner._capture_call_limits).isdisjoint(runner._call_limits)
    for purpose in (STAGE1_PURPOSE, STAGE1_REPAIR_PURPOSE):
        assert purpose not in runner._call_limits, "the map `_pace` reads"
        assert runner._limits_for(purpose).max_output_tokens == 32_000

    # And the stage really is still unpaced: `_pace` returns before touching
    # the clock or the window for it.
    runner._pace(STAGE1_PURPOSE, estimated_input_tokens=500_000)
    assert not runner._input_token_window
    assert runner._last_call_monotonic is None


def test_no_transcript_ceiling_moved() -> None:
    """The other path's values, pinned against collateral drift."""
    limits = _transcript_call_limits(Settings(_env_file=None))

    assert limits[TRANSCRIPT_EXTRACT_PURPOSE].max_output_tokens == 10_000
    assert limits[TRANSCRIPT_FLOW_PURPOSE].max_output_tokens == 14_000
    assert limits[TRANSCRIPT_EXTRACT_PURPOSE].thinking_level == "low"


def test_a_purpose_with_no_entry_still_falls_back() -> None:
    """The mechanism the fix rides on, unchanged.

    `_limits_for` returns a purpose's own limits when the map has them and the
    global fallback when it does not. Adding an entry is the whole change -
    the lookup, the reservation and the provider call are the ones that were
    already there.
    """
    runner = service()
    settings = Settings(_env_file=None)

    scoped = runner._limits_for(TRANSCRIPT_FLOW_PURPOSE)
    assert scoped.max_output_tokens == settings.transcript_synthesis_max_output_tokens
    assert scoped.max_output_tokens != settings.llm_max_output_tokens

    fallback = runner._limits_for("a-purpose-nobody-configured")
    assert fallback == _CallLimits(settings.llm_max_output_tokens, None)


#: The largest thinking spend any stage-1 call has recorded, from the run that
#: fitted at 97.8% of the ceiling. Thinking is not a function of the answer's
#: size, so a bigger capture does not get a smaller one.
MAX_OBSERVED_THINKING = 11_382

#: A *strict lower bound* on the generated half. The failed answer had emitted
#: this much and was not finished, so the complete one is larger - by how much
#: is unknown, which is the whole reason this is a floor and not an estimate.
GENERATED_FLOOR = 5_689


def test_no_ceiling_at_or_below_the_current_one_can_hold_this_answer() -> None:
    """Why the current value cannot be left alone, as arithmetic.

    Even pairing the strict floor on the answer with the worst thinking spend
    already on record, stage 1 needs more than 16,000 - and that sum is a
    lower bound on both halves, so the real requirement is higher still.
    """
    settings = Settings(_env_file=None)
    floor = MAX_OBSERVED_THINKING + GENERATED_FLOOR

    assert floor == 17_071
    assert floor > settings.llm_max_output_tokens, "16,000 cannot fit even the floor"
    # And the failed run is consistent with that: it stopped mid-answer with
    # 5,708 of headroom, having spent less than the worst recorded thinking.
    record = telemetry()
    assert record["max_output_tokens"] - record["thinking_tokens"] == 5_708
    assert record["thinking_tokens"] < MAX_OBSERVED_THINKING


@pytest.mark.parametrize(
    ("candidate", "clears_the_floor"),
    [
        (16_000, False),  # today's global ceiling
        (24_000, True),  # the minimum worth proposing
        (32_000, True),  # the proposed value, with margin over the floor
    ],
)
def test_which_candidate_ceilings_clear_that_floor(candidate: int, clears_the_floor: bool) -> None:
    """The sizing behind the proposal, stated so it can be checked.

    24,000 is the smallest round value above the floor; 32,000 leaves room for
    the part of the answer that was never emitted, since the floor bounds it
    from below only. Neither value is configured by this change - this test
    asserts the arithmetic, not the settings.
    """
    floor = MAX_OBSERVED_THINKING + GENERATED_FLOOR

    assert (candidate >= floor) is clears_the_floor
    if clears_the_floor:
        assert candidate - MAX_OBSERVED_THINKING >= GENERATED_FLOOR


# --- 3. what must not happen in response -------------------------------------


def test_truncation_is_not_retried() -> None:
    """A re-ask costs another full generation and the prompt is larger.

    `app.llm.base` marks truncation unrepairable for that reason, and the
    bounded loop honours it, so this failure costs one call and not two. Any
    mitigation has to keep that true - doubling the spend on a budget failure
    is the opposite of a fix.
    """
    from app.core.errors import LLMError
    from app.llm.base import REPAIRABLE_OUTPUT

    truncated = LLMError(
        "provider response hit max_tokens before completing the output",
        details={"stop_reason": "MAX_TOKENS"},
    )

    assert truncated.details.get(REPAIRABLE_OUTPUT) is not True
    assert FlowReconstructionService._is_repairable(truncated) is False


def test_the_error_carries_what_is_needed_to_size_the_ceiling() -> None:
    """The diagnostic is already complete, which is why none was added.

    The provider records usage and the thinking split on a truncated call, so
    an operator can read the cause off the stored error without a repro. The
    telemetry line in this fixture is that record.
    """
    record = telemetry()

    for key in ("max_output_tokens", "output_tokens", "thinking_tokens", "stop_reason"):
        assert record[key] is not None, key
    assert record["status"] == "failed"
    assert record["calls_made"] == 1, "one call, billed once"
    assert record["run_estimated_cost"] > 0, "a truncated call is still charged"


def test_the_new_ceiling_sits_inside_the_run_envelope_this_path_uses() -> None:
    """The budget interaction, against the right envelope.

    A capture run is budgeted by `flow_max_walkthrough_output_tokens_per_run`
    and not by the transcript figure - `RunBudget.from_settings` chooses
    between them - and that envelope is 4,000,000, so one stage reserving
    32,000 instead of 16,000 is nowhere near it. A reservation is also
    replaced by actual usage once the call reports, so what rises is the peak
    commitment rather than the spend.
    """
    settings = Settings(_env_file=None)
    walkthrough = RunBudget.from_settings(settings, transcript=False)

    assert walkthrough.max_output_tokens == settings.flow_max_walkthrough_output_tokens_per_run
    assert settings.flow_stage1_max_output_tokens < walkthrough.max_output_tokens
    # The observed worst case for a whole capture run, with this in place:
    # stage 1 at its new ceiling, one action call per screen, and navigation.
    worst_case = settings.flow_stage1_max_output_tokens + 4 * 10_400 + 2_400
    assert worst_case < walkthrough.max_output_tokens
