"""The output ceiling each test-generation call is actually sent with.

**The failure this module exists for.** A live run on 2026-10-23 06:07-06:08
UTC, recorded in `flow-telemetry/run_b8d1a47a-ac82-434d-9f68-667ff2211dd3.jsonl`:

    test_generation         max_output_tokens=40000  STOP        373 out
    test_generation_repair  max_output_tokens=16000  MAX_TOKENS  15,983 out

`.env` carried `TESTGEN_MAX_OUTPUT_TOKENS=40000`, and `get_settings()` returned
it. The generation went out at 40,000 — so the provider accepts that ceiling —
and the repair went out at 16,000 and truncated. Truncation is not repairable,
so the call was unrecoverable the moment it was sent, and both calls were
billed.

The cause was not a lookup bug. `testgen_repair_max_output_tokens` was an
**independent setting with its own literal default of 16,000**, whose own
description read "Equal to the initial ceiling: a repair returns the whole
corrected suite, not a patch." Two numbers documented as being one, with
nothing making them one. Raising the generation ceiling desynchronised them
silently.

**Why the old guard did not catch it.** A test asserting the two were equal
already existed — and passed, because it only ever read the defaults, where both
were 16,000 by coincidence. Equality held for the one configuration that could
not reveal the defect. So the tests here assert the pair at a *raised* ceiling,
and assert it on the value the **provider receives** rather than on the setting,
because the setting was never the thing that was wrong.

**No provider is called anywhere in this file.** `FakeProvider` only, which
records the `max_output_tokens` of every call it is handed.
"""

import pydantic
import pytest
from sqlalchemy.orm import Session

from app.config import Settings
from app.core.errors import BudgetExceededError, TraceabilityError
from app.testgen.service import PURPOSE, REPAIR_PURPOSE, TestGenerationService
from tests.fakes import FakeProvider
from tests.testgen_fixtures import (
    Seeded,
    seed_approved,
    suite_with_an_unsourced_case,
    valid_suite_payload,
)

pytestmark = pytest.mark.usefixtures("db_session")

#: The configuration the live failure ran under: the generation ceiling raised
#: and the repair ceiling left alone. Before the fix this produced 40,000 and
#: 16,000; it must now produce 40,000 for both.
RAISED = {
    "testgen_max_output_tokens": 40_000,
    "testgen_max_provider_calls_per_run": 2,
    "testgen_max_output_tokens_per_run": 80_000,
}

#: Every per-purpose output ceiling, with the value each must keep. The point of
#: listing them is requirement 4's second half: fixing test generation must not
#: move any other stage, and a table is the only way to assert that it did not.
OTHER_PURPOSE_CEILINGS = {
    "llm_max_output_tokens": 16_000,
    "flow_stage1_max_output_tokens": 32_000,
    "flow_document_screens_max_output_tokens": 16_000,
    "flow_document_navigation_max_output_tokens": 16_000,
    "transcript_extraction_max_output_tokens": 10_000,
}


def settings(**overrides: object) -> Settings:
    return Settings(_env_file=None, testgen_max_gap_fill_passes=0, **overrides)


def service(provider: FakeProvider, **overrides: object) -> TestGenerationService:
    return TestGenerationService(provider=provider, settings=settings(**overrides))


@pytest.fixture
def seeded(db_session: Session) -> Seeded:
    return seed_approved(db_session)


def ceilings_by_purpose(provider: FakeProvider) -> dict[str, int | None]:
    """What the provider was actually asked for, per purpose."""
    return {call.purpose: call.max_output_tokens for call in provider.calls}


# --- the settings resolution ---------------------------------------------------


def test_the_repair_ceiling_follows_a_raised_generation_ceiling() -> None:
    """The exact configuration that truncated, now resolved.

    Asserted at 40,000 rather than at the defaults, because the defaults are
    the one configuration in which the old independent literals agreed.
    """
    configured = settings(testgen_max_output_tokens=40_000)

    assert configured.testgen_max_output_tokens == 40_000
    assert configured.testgen_repair_output_ceiling == 40_000


@pytest.mark.parametrize("ceiling", [16_000, 20_000, 32_000, 40_000])
def test_the_two_ceilings_agree_at_every_configured_value(ceiling: int) -> None:
    """Not a coincidence at one value: a derivation at all of them."""
    configured = settings(testgen_max_output_tokens=ceiling)
    assert configured.testgen_repair_output_ceiling == ceiling


def test_the_defaults_are_unchanged() -> None:
    """The fix is a derivation, not a raise. An unconfigured deployment is as it was."""
    configured = settings()
    assert configured.testgen_max_output_tokens == 16_000
    assert configured.testgen_repair_output_ceiling == 16_000


def test_an_explicit_repair_ceiling_still_wins() -> None:
    """A derived default is not an override.

    An operator who deliberately sets a different repair ceiling keeps it —
    `model_fields_set` is what distinguishes "not configured" from "configured
    to this", so an explicit choice is never second-guessed.
    """
    configured = settings(testgen_max_output_tokens=40_000, testgen_repair_max_output_tokens=24_000)
    assert configured.testgen_repair_output_ceiling == 24_000


@pytest.mark.parametrize("repair_env", [None, "20000"])
def test_the_derivation_holds_on_the_environment_variable_path(
    monkeypatch: pytest.MonkeyPatch, repair_env: str | None
) -> None:
    """**The path that caught a defect in the first attempt at this fix.**

    The resolution was originally keyed off `model_fields_set`, which looked
    like the precise test for "did an operator configure this?" and is not:
    pydantic-settings reports the field as *set* even when nothing supplied it,
    so the branch resolved when settings came from `_env_file` and silently
    skipped when they came from environment variables — leaving the raw field
    `None`. It happened to produce the right ceiling through a fallback, which
    is exactly how the original bug survived too: right answer, wrong reason,
    one source path away from being wrong.

    Keying off `None` cannot drift that way, because a configured ceiling is
    never `None`. Both cases are asserted on the raw field as well as the
    accessor, so a future change cannot leave the field unresolved and pass.
    """
    monkeypatch.setenv("TESTGEN_MAX_OUTPUT_TOKENS", "32000")
    if repair_env is None:
        monkeypatch.delenv("TESTGEN_REPAIR_MAX_OUTPUT_TOKENS", raising=False)
    else:
        monkeypatch.setenv("TESTGEN_REPAIR_MAX_OUTPUT_TOKENS", repair_env)

    configured = Settings(_env_file=None, testgen_max_gap_fill_passes=0)
    expected = 32_000 if repair_env is None else int(repair_env)

    assert configured.testgen_max_output_tokens == 32_000
    assert configured.testgen_repair_output_ceiling == expected
    # The field itself, not just the accessor: resolved once, at construction.
    assert configured.testgen_repair_max_output_tokens == expected


def test_the_resolved_field_is_never_left_unset() -> None:
    """Whatever the source, `Settings` hands out two integers.

    `None` on the field would reach `/llm/configuration` as a null ceiling and
    the provider as "no limit", both of which read as a working configuration.
    """
    for configured in (
        settings(),
        settings(testgen_max_output_tokens=40_000),
        settings(testgen_max_output_tokens=40_000, testgen_repair_max_output_tokens=20_000),
    ):
        assert isinstance(configured.testgen_repair_max_output_tokens, int)


def test_other_purposes_keep_their_own_ceilings() -> None:
    """**The fix is purpose-specific.** Nothing else moved.

    Raising the test-generation ceiling to 40,000 must leave the flow stages
    and transcription exactly where they were; a global raise would multiply
    the truncation risk and the cost of every other pipeline stage at once.
    """
    raised = settings(testgen_max_output_tokens=40_000)
    for name, expected in OTHER_PURPOSE_CEILINGS.items():
        assert getattr(raised, name) == expected, name


def test_the_derivation_does_not_leak_into_the_global_default() -> None:
    """The generic ceiling is what every *other* call falls back to."""
    assert settings(testgen_max_output_tokens=40_000).llm_max_output_tokens == 16_000


# --- the supported-maximum guard -----------------------------------------------


def test_the_supported_maximum_is_the_models_own_documented_ceiling() -> None:
    """Capability-derived, with the observed success reported beside it.

    The deployment-wide scalar became a per-model limit: a ceiling is a
    property of the model, so one number for the whole deployment raised the
    permitted maximum for every other model at once. 65,536 is
    `gemini-3-flash-preview`'s documented ceiling; 40,000 is the largest this
    deployment has a recorded success at, kept as evidence and reported rather
    than enforced.
    """
    from app.llm.capabilities import capability_for, effective_output_ceiling_limit

    configured = settings(gemini_model_flow="gemini-3-flash-preview", **RAISED)
    capability = capability_for("gemini-3-flash-preview")

    assert capability.max_output_tokens == 65_536
    assert capability.observed_max_output_tokens == 40_000
    assert effective_output_ceiling_limit(configured) == 65_536
    # Unset by default: the limit comes from the model, not from a scalar.
    assert settings().llm_max_output_tokens_supported is None
    # And the live configuration sits inside it, for both calls.
    assert configured.testgen_max_output_tokens <= 65_536
    assert configured.testgen_repair_output_ceiling <= 65_536


@pytest.mark.parametrize(
    "overrides,offending",
    [
        ({"testgen_max_output_tokens": 120_000}, "TESTGEN_MAX_OUTPUT_TOKENS"),
        (
            {"testgen_repair_max_output_tokens": 90_000},
            "TESTGEN_REPAIR_MAX_OUTPUT_TOKENS",
        ),
        ({"flow_stage1_max_output_tokens": 64_000}, "FLOW_STAGE1_MAX_OUTPUT_TOKENS"),
    ],
)
def test_a_ceiling_above_the_supported_maximum_fails_clearly(
    overrides: dict[str, object], offending: str
) -> None:
    """**Fails before the first paid call, naming the setting.**

    This project has evidence that the provider refuses a large constraint
    value with a bare `400 INVALID_ARGUMENT` and no explanation, which is the
    worst way to discover a ceiling: the request has already been priced,
    reserved and sent.

    The explicit scalar is still checked by `Settings` itself. The *model*
    ceiling moved to `app.llm.capabilities.validate_model_limits`, called from
    `get_provider`, because `app.config` may not import `app.llm` - so the
    explicit bound is set here to keep this test about the setting rather than
    about the model table.
    """
    with pytest.raises(pydantic.ValidationError) as exc_info:
        settings(llm_max_output_tokens_supported=40_000, **overrides)

    message = str(exc_info.value)
    assert offending in message
    assert "LLM_MAX_OUTPUT_TOKENS_SUPPORTED=40000" in message


def test_the_guard_is_not_silent_clamping() -> None:
    """A refused ceiling is refused, never quietly lowered.

    Clamping would make `GET /api/v1/llm/configuration` and preflight report a
    number the provider was never asked for, which is the class of mismatch
    this whole module is about.

    Asserted at both layers, because the guard now lives at both: the explicit
    scalar in `Settings`, and the model ceiling at the provider boundary.
    """
    from app.core.errors import LLMError
    from app.llm.capabilities import validate_model_limits

    with pytest.raises(pydantic.ValidationError):
        settings(
            llm_max_output_tokens_supported=40_000,
            testgen_max_output_tokens=41_000,
        )

    over = settings(
        gemini_model_flow="gemini-3-flash-preview",
        testgen_max_output_tokens=65_537,
    )
    # Not lowered on the way through: the configuration still reads back as the
    # value that was set, and it is the call that is refused.
    assert over.testgen_max_output_tokens == 65_537
    with pytest.raises(LLMError):
        validate_model_limits(over)


def test_the_model_ceiling_is_enforced_at_the_provider_boundary() -> None:
    """Where the model limit actually binds, and that it binds before a call.

    `get_provider` is the first point the model and the configuration are both
    known, and it runs before any request, so a ceiling the model cannot honour
    costs nothing to discover.
    """
    from app.core.errors import LLMError
    from app.llm.capabilities import validate_model_limits

    over = settings(
        gemini_model_flow="gemini-3-flash-preview",
        flow_stage1_max_output_tokens=70_000,
    )
    with pytest.raises(LLMError) as exc_info:
        validate_model_limits(over)
    assert exc_info.value.details["setting"] == "FLOW_STAGE1_MAX_OUTPUT_TOKENS"
    assert exc_info.value.details["supported_max_output_tokens"] == 65_536

    # At the documented ceiling exactly, it passes.
    validate_model_limits(
        settings(
            gemini_model_flow="gemini-3-flash-preview",
            flow_stage1_max_output_tokens=65_536,
        )
    )


def test_an_unknown_model_is_not_given_an_invented_limit() -> None:
    """**Unknown is unknown.** A guessed ceiling broke a working configuration.

    The capability table does not know this repository's code-default model, and
    an earlier version of this work assumed a cautious 16,000 for anything
    unlisted - which refused the existing, working 32,000 stage-1 ceiling at
    startup. Nothing unknown is enforced.
    """
    from app.llm.capabilities import effective_output_ceiling_limit, validate_model_limits

    unknown = settings(gemini_model_flow="some-unlisted-model", **RAISED)
    assert effective_output_ceiling_limit(unknown) is None
    validate_model_limits(unknown)


def test_raising_the_supported_maximum_admits_a_higher_ceiling() -> None:
    """The guard is a declared bound, not a hard-coded limit.

    An operator with a recorded success at a higher value raises one setting
    and the ceiling becomes available — which is the difference between a guard
    and a ceiling nobody can move.
    """
    configured = settings(
        llm_max_output_tokens_supported=120_000, testgen_max_output_tokens=120_000
    )
    assert configured.testgen_max_output_tokens == 120_000
    assert configured.testgen_repair_output_ceiling == 120_000


# --- what the provider is actually sent ----------------------------------------


def test_both_calls_are_sent_the_configured_ceiling(db_session: Session, seeded: Seeded) -> None:
    """**The assertion the old test should have made.**

    Not "the settings agree" but "the provider was asked for the same ceiling
    twice". The first response is rejected for an unsourced claim, which is
    repairable, so a real repair call happens and is recorded.
    """
    bad = suite_with_an_unsourced_case(seeded)
    good = valid_suite_payload(seeded)
    provider = FakeProvider(bad, good)

    service(provider, **RAISED).generate(db_session, project_id=seeded.project_id)

    assert ceilings_by_purpose(provider) == {PURPOSE: 40_000, REPAIR_PURPOSE: 40_000}


def test_the_repair_is_never_sent_less_than_the_generation(
    db_session: Session, seeded: Seeded
) -> None:
    """A repair returns the whole corrected suite, so it needs the same room.

    Stated as an inequality rather than an equality, because that is the
    property that actually matters: the live failure was a repair with 24,000
    fewer tokens than the artifact it was asked to reproduce.
    """
    bad = suite_with_an_unsourced_case(seeded)
    good = valid_suite_payload(seeded)
    provider = FakeProvider(bad, good)

    service(provider, **RAISED).generate(db_session, project_id=seeded.project_id)

    by_purpose = ceilings_by_purpose(provider)
    assert by_purpose[REPAIR_PURPOSE] >= by_purpose[PURPOSE]


def test_the_initial_call_alone_also_carries_it(db_session: Session, seeded: Seeded) -> None:
    """A run that needs no repair is sent the configured ceiling too."""
    provider = FakeProvider(valid_suite_payload(seeded))

    service(provider, **RAISED).generate(db_session, project_id=seeded.project_id)

    assert ceilings_by_purpose(provider) == {PURPOSE: 40_000}


def test_the_recorded_live_mismatch_can_no_longer_occur(
    db_session: Session, seeded: Seeded
) -> None:
    """The regression, named: 40,000 then 16,000 is now unreachable by default.

    Reproduced from the telemetry rather than invented — the configuration is
    the one `.env` held, and the only thing that changes is that the repair is
    no longer short.
    """
    bad = suite_with_an_unsourced_case(seeded)
    good = valid_suite_payload(seeded)
    provider = FakeProvider(bad, good)

    service(provider, **RAISED).generate(db_session, project_id=seeded.project_id)

    sent = [call.max_output_tokens for call in provider.calls]
    assert sent == [40_000, 40_000]
    assert 16_000 not in sent


def test_an_explicit_lower_repair_ceiling_is_honoured_and_visible(
    db_session: Session, seeded: Seeded
) -> None:
    """Deliberate deviation stays possible, and stays reportable.

    It is not refused — a smaller suite can be repaired in a smaller bucket —
    but it is never implicit: the value the provider receives is the value
    configured, and preflight reports it, so a short repair ceiling can only
    ever be a choice someone made and can see.
    """
    bad = suite_with_an_unsourced_case(seeded)
    good = valid_suite_payload(seeded)
    provider = FakeProvider(bad, good)

    built = service(provider, **RAISED, testgen_repair_max_output_tokens=20_000)
    built.generate(db_session, project_id=seeded.project_id)

    assert ceilings_by_purpose(provider) == {PURPOSE: 40_000, REPAIR_PURPOSE: 20_000}


# --- preflight reflects the real limits ----------------------------------------


def test_preflight_reports_the_ceiling_each_call_will_use(
    db_session: Session, seeded: Seeded
) -> None:
    """Free, and now able to show a mismatch instead of only pricing one.

    Preflight priced the failed plan correctly and still could not reveal that
    it could not succeed, because it never said what the repair would be sent
    with.
    """
    preflight = service(FakeProvider(valid_suite_payload(seeded)), **RAISED).preflight(
        db_session, project_id=seeded.project_id
    )

    assert preflight.output_token_ceilings == {
        PURPOSE: 40_000,
        REPAIR_PURPOSE: 40_000,
    }


def test_preflight_omits_the_repair_when_no_repair_is_planned(
    db_session: Session, seeded: Seeded
) -> None:
    """One call configured, one ceiling reported — matching `planned_calls`."""
    preflight = service(
        FakeProvider(valid_suite_payload(seeded)),
        testgen_max_output_tokens=40_000,
        testgen_max_provider_calls_per_run=1,
    ).preflight(db_session, project_id=seeded.project_id)

    assert preflight.output_token_ceilings == {PURPOSE: 40_000}
    assert preflight.planned_calls == 1


def test_preflight_prices_the_repair_at_the_ceiling_it_will_use(
    db_session: Session, seeded: Seeded
) -> None:
    """The estimate follows the ceiling, so a raised repair costs more to plan.

    Before the fix the repair was priced at 16,000 while the generation was
    priced at 40,000: an estimate that was accurate about a plan that could not
    work.
    """
    short = service(
        FakeProvider(valid_suite_payload(seeded)),
        **RAISED,
        testgen_repair_max_output_tokens=16_000,
    ).preflight(db_session, project_id=seeded.project_id)
    matched = service(FakeProvider(valid_suite_payload(seeded)), **RAISED).preflight(
        db_session, project_id=seeded.project_id
    )

    assert short.output_token_ceilings[REPAIR_PURPOSE] == 16_000
    assert matched.output_token_ceilings[REPAIR_PURPOSE] == 40_000
    assert matched.estimated_cost > short.estimated_cost


def test_the_per_run_envelope_can_hold_both_calls(db_session: Session, seeded: Seeded) -> None:
    """A run allowed two calls must be able to afford two full-ceiling calls.

    The envelope is a separate setting from the per-call ceiling, so raising
    the ceiling without raising it would move the failure from truncation to a
    refusal on the second call — with the first already paid for.
    """
    configured = settings(**RAISED)
    assert configured.testgen_max_output_tokens_per_run >= (
        configured.testgen_max_output_tokens + configured.testgen_repair_output_ceiling
    )

    bad = suite_with_an_unsourced_case(seeded)
    good = valid_suite_payload(seeded)
    provider = FakeProvider(bad, good)
    # Proves the arithmetic is not merely true but sufficient: the repair is
    # reached rather than refused by the run's own envelope.
    service(provider, **RAISED).generate(db_session, project_id=seeded.project_id)
    assert len(provider.calls) == 2


def test_a_short_per_run_envelope_is_the_setting_that_binds(
    db_session: Session, seeded: Seeded
) -> None:
    """The envelope is not silently widened by the ceiling derivation.

    One full-ceiling call fits and the second does not, so the repair is
    refused rather than truncated — a different failure, correctly attributed,
    and the one the envelope exists to produce.
    """
    bad = suite_with_an_unsourced_case(seeded)
    good = valid_suite_payload(seeded)
    provider = FakeProvider(bad, good)

    with pytest.raises(BudgetExceededError):
        service(
            provider,
            testgen_max_output_tokens=40_000,
            testgen_max_provider_calls_per_run=2,
            testgen_max_output_tokens_per_run=40_000,
            # The envelope under test is a usage ceiling, so it refuses only
            # where the deployment says ceilings may refuse. With enforcement
            # off the same run reaches its repair instead, which is the point
            # of that setting.
            llm_budget_enforced=True,
        ).generate(db_session, project_id=seeded.project_id)

    assert len(provider.calls) == 1


# --- the reporting endpoint's view ---------------------------------------------


def test_the_configuration_report_shows_the_resolved_repair_ceiling(db_session: Session) -> None:
    """`GET /api/v1/llm/configuration` is how the mismatch was first visible.

    It must report the number a call will be sent with, not the raw optional —
    an unset repair ceiling reporting as `null` or `16000` is exactly the
    reading that made the live failure look like a working configuration.
    """
    from app.api.v1.budget import get_llm_configuration

    report = get_llm_configuration(settings=settings(**RAISED))

    assert report.output_token_ceilings["test_generation"] == 40_000
    assert report.output_token_ceilings["test_generation_repair"] == 40_000
    # And the other stages are reported unchanged.
    assert report.output_token_ceilings["default"] == 16_000
    assert report.output_token_ceilings["flow_stage1"] == 32_000


def test_nothing_is_persisted_when_the_repair_still_fails(
    db_session: Session, seeded: Seeded
) -> None:
    """A correct ceiling is not a guarantee of a valid suite.

    Raising the repair ceiling removes one failure mode; it does not weaken any
    gate. Two bad suites still store nothing.
    """
    import sqlalchemy as sa

    from app.models.artifact import TestCaseVersion as SuiteVersionRow

    bad = suite_with_an_unsourced_case(seeded)
    provider = FakeProvider(bad, bad)

    with pytest.raises(TraceabilityError):
        service(provider, **RAISED).generate(db_session, project_id=seeded.project_id)

    rows = list(
        db_session.execute(
            sa.select(SuiteVersionRow).where(SuiteVersionRow.project_id == seeded.project_id)
        ).scalars()
    )
    assert rows == []
    assert [call.max_output_tokens for call in provider.calls] == [40_000, 40_000]
