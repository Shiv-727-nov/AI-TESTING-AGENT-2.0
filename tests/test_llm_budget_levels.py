"""Three levels of LLM budget: deployment, project, run.

A forensic audit of this deployment found the three being read as one. The single
`llm_budget_ledger` row named "project" is deployment-wide, so a new project
began with whatever thirty earlier ones had left; and nothing bounded a *run*'s
money at all, because the per-run guard counts calls and output tokens, which is
a different promise. These tests pin all three, and pin that they are enforced
*together*: a reservation claims from every level or from none.

Every ledger here is built against the **test** database with a unique scope, for
the reason `tests/test_llm_project_budget.py` sets out: the application ledger
writes on its own engine and committed rows survive the session rollback.

No provider is called and no key is read.
"""

import threading
import uuid
from decimal import Decimal
from typing import Any

import pytest
import sqlalchemy as sa
from pydantic import BaseModel

from app.config import Settings
from app.core.errors import BudgetExceededError, LLMError
from app.llm.budgeted import BudgetedProvider
from app.llm.context import RunCostEnvelope, budget_context, current_budget_context
from app.llm.ledger import (
    DEPLOYMENT_LEVEL,
    PROJECT_LEVEL,
    RUN_LEVEL,
    PlannedCall,
    ProjectBudgetLedger,
    project_scope_for,
)
from app.models.budget import LLMBudgetLedger
from tests.fakes import FakeProvider

pytestmark = pytest.mark.usefixtures("ledger_scopes_cleaned")


def settings_for(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "llm_project_budget_enabled": True,
        # **Enforcement is off by default now**, a deliberate development
        # decision (see `Settings.llm_budget_enforced`). Almost every test here
        # is about what happens when a ceiling *refuses*, so the default for
        # this helper turns it on and the handful of tests about the off state
        # override it. Keeping that explicit is the point: a reader should never
        # have to guess which mode a budget test is in.
        "llm_budget_enforced": True,
        "llm_project_max_cost_inr": 100.0,
        "llm_project_max_calls": 500,
        "llm_project_max_output_tokens": 5_000_000,
        "llm_max_output_tokens": 10_000,
        "llm_per_project_budget_enabled": True,
    }
    return Settings(_env_file=None, **(base | overrides))  # type: ignore[arg-type]


def ledger_with(engine: sa.Engine, **overrides: Any) -> ProjectBudgetLedger:
    return ProjectBudgetLedger(
        settings=settings_for(**overrides),
        engine=engine,
        scope=f"test-{uuid.uuid4().hex[:12]}",
    )


def row(engine: sa.Engine, scope: str) -> Any:
    table = LLMBudgetLedger.__table__
    with engine.begin() as connection:
        return (
            connection.execute(sa.select(table).where(table.c.scope == scope))
            .mappings()
            .one_or_none()
        )


class Answer(BaseModel):
    """The smallest schema a scripted provider call can satisfy."""

    ok: bool = True


# --- the project level: its own row, its own total --------------------------------


def test_a_project_accumulates_its_own_total_beside_the_deployment_s(
    db_engine: sa.Engine,
) -> None:
    """The question the audit could not answer from the ledger.

    "What did this project cost?" had to be reconstructed from telemetry files
    because every call landed in one row. Now the project has a row of its own,
    keyed off the deployment scope, and both are charged by the same call.
    """
    ledger = ledger_with(db_engine)
    project = uuid.uuid4()

    with budget_context(settings=ledger._settings, project_id=project):
        reservation = ledger.reserve(purpose="flow", max_output_tokens=1_000)
        ledger.record(reservation, input_tokens=400, output_tokens=600)

    deployment = row(db_engine, ledger.scope)
    per_project = row(db_engine, project_scope_for(ledger.scope, project))
    assert deployment is not None and per_project is not None
    assert deployment["calls_made"] == per_project["calls_made"] == 1
    assert deployment["input_tokens"] == per_project["input_tokens"] == 400
    assert deployment["cost_inr"] == per_project["cost_inr"]
    # And the reservation was released on both, not just on the one the
    # deployment ceiling is read from.
    assert deployment["cost_inr_reserved"] == per_project["cost_inr_reserved"] == 0


def test_one_project_s_spend_does_not_appear_in_another_s(db_engine: sa.Engine) -> None:
    """Two projects, two rows. The deployment row holds the sum of both."""
    ledger = ledger_with(db_engine)
    first, second = uuid.uuid4(), uuid.uuid4()

    for project, output in ((first, 400), (second, 900)):
        with budget_context(settings=ledger._settings, project_id=project):
            reservation = ledger.reserve(purpose="flow", max_output_tokens=1_000)
            ledger.record(reservation, input_tokens=100, output_tokens=output)

    assert row(db_engine, project_scope_for(ledger.scope, first))["output_tokens"] == 400
    assert row(db_engine, project_scope_for(ledger.scope, second))["output_tokens"] == 900
    assert row(db_engine, ledger.scope)["output_tokens"] == 1_300


def test_a_project_ceiling_refuses_without_the_deployment_being_spent(
    db_engine: sa.Engine,
) -> None:
    """The level that did not exist, doing the thing it exists for.

    The deployment has 100 left and this project has spent its 5, so the refusal
    must name the *project* - the remedy is to widen this project's share or stop
    working on it, not to top up the deployment.
    """
    ledger = ledger_with(db_engine, llm_per_project_max_cost_inr=5.0)
    project = uuid.uuid4()

    with budget_context(settings=ledger._settings, project_id=project):
        # Three calls at 1.55 each is 4.65 of the 5.00; the fourth would need
        # another 1.50 at its ceiling, so it is the one refused.
        for _ in range(3):
            reservation = ledger.reserve(purpose="flow", max_output_tokens=5_000)
            ledger.record(reservation, input_tokens=1_000, output_tokens=5_000)

        with pytest.raises(BudgetExceededError) as exc:
            ledger.reserve(purpose="flow", max_output_tokens=5_000)

    assert exc.value.details["level"] == PROJECT_LEVEL
    assert exc.value.details["limit"] == "cost_inr"
    assert exc.value.details["cost_allowed"] == 5.0
    # The deployment still has budget: this is not a deployment refusal.
    assert ledger.totals().cost_remaining > Decimal(50)


def test_nothing_is_claimed_on_either_row_when_one_level_refuses(
    db_engine: sa.Engine,
) -> None:
    """All of them or none of them.

    A claim that stuck on the deployment row for a call the project row refused
    would overstate deployment spend permanently, and no reconcile would ever
    release it - the call was never made.
    """
    ledger = ledger_with(db_engine, llm_per_project_max_cost_inr=1.0)
    project = uuid.uuid4()
    scope = project_scope_for(ledger.scope, project)

    with (
        budget_context(settings=ledger._settings, project_id=project),
        pytest.raises(BudgetExceededError),
    ):
        ledger.reserve(purpose="flow", max_output_tokens=10_000)

    deployment, per_project = row(db_engine, ledger.scope), row(db_engine, scope)
    for record in (deployment, per_project):
        assert record["calls_made"] == 0
        assert record["cost_inr_reserved"] == 0
        assert record["output_tokens_reserved"] == 0


def test_per_project_accounting_can_be_turned_off(db_engine: sa.Engine) -> None:
    """Off means the previous behaviour exactly: one row, no project row."""
    ledger = ledger_with(db_engine, llm_per_project_budget_enabled=False)
    project = uuid.uuid4()

    with budget_context(settings=ledger._settings, project_id=project):
        reservation = ledger.reserve(purpose="flow", max_output_tokens=1_000)
        ledger.record(reservation, input_tokens=10, output_tokens=20)

    assert row(db_engine, project_scope_for(ledger.scope, project)) is None
    assert row(db_engine, ledger.scope)["calls_made"] == 1


# --- the run level: in memory, per run --------------------------------------------


def test_a_run_cannot_spend_more_than_its_own_ceiling(db_engine: sa.Engine) -> None:
    """A runaway workflow stops at its own ceiling, not at the deployment's.

    Thirty admitted calls inside the call ceiling can cost more than the whole
    deployment has; the call and token ceilings cannot see that, because neither
    is denominated in money.
    """
    ledger = ledger_with(db_engine, llm_max_cost_inr_per_run=4.0)
    project = uuid.uuid4()

    with budget_context(settings=ledger._settings, project_id=project) as context:
        admitted = 0
        with pytest.raises(BudgetExceededError) as exc:
            for _ in range(20):
                reservation = ledger.reserve(purpose="flow", max_output_tokens=5_000)
                ledger.record(reservation, input_tokens=100, output_tokens=5_000)
                admitted += 1

    assert exc.value.details["level"] == RUN_LEVEL
    assert exc.value.details["cost_allowed"] == 4.0
    assert 0 < admitted < 20, "the run stopped itself part way"
    assert context.run is not None
    assert context.run.spent_inr <= Decimal("4.0")
    # The deployment is untouched by the run ceiling - it still has its own.
    assert ledger.totals().cost_remaining > Decimal(50)


def test_a_second_run_starts_with_a_fresh_ceiling(db_engine: sa.Engine) -> None:
    """Per run by design, which is why the cumulative levels exist beside it."""
    ledger = ledger_with(db_engine, llm_max_cost_inr_per_run=4.0)

    for _ in range(2):
        with budget_context(settings=ledger._settings) as context:
            reservation = ledger.reserve(purpose="flow", max_output_tokens=5_000)
            ledger.record(reservation, input_tokens=100, output_tokens=5_000)
            assert context.run is not None
            assert context.run.calls_admitted == 1

    assert ledger.totals().calls_made == 2


def test_the_run_reservation_is_released_when_the_durable_rows_refuse(
    db_engine: sa.Engine,
) -> None:
    """A call the ledger refused must not consume the run's allowance.

    Otherwise a run refused by the deployment ceiling would also exhaust its own,
    and the diagnosis would name the wrong level.
    """
    ledger = ledger_with(db_engine, llm_project_max_cost_inr=1.0)

    with (
        budget_context(settings=ledger._settings) as context,
        pytest.raises(BudgetExceededError) as exc,
    ):
        ledger.reserve(purpose="flow", max_output_tokens=10_000)

    assert exc.value.details["level"] == DEPLOYMENT_LEVEL
    assert context.run is not None
    assert context.run.reserved_inr == Decimal(0)
    assert context.run.committed_inr == Decimal(0)


def test_the_context_does_not_outlive_its_run(db_engine: sa.Engine) -> None:
    """A ceiling left behind would silently starve the next run."""
    with budget_context(settings=settings_for()) as context:
        assert current_budget_context() is context
    assert current_budget_context() is None


# --- reconciliation, including the outcomes nobody knows about --------------------


def test_the_run_envelope_is_reconciled_to_real_usage(db_engine: sa.Engine) -> None:
    """Reserve the ceiling, charge what it cost: a cheap call is not punished."""
    ledger = ledger_with(db_engine, llm_max_cost_inr_per_run=50.0)

    with budget_context(settings=ledger._settings) as context:
        reservation = ledger.reserve(purpose="flow", max_output_tokens=10_000)
        assert context.run is not None
        reserved = context.run.reserved_inr
        assert reserved > 0
        ledger.record(reservation, input_tokens=10, output_tokens=10)

    assert context.run.reserved_inr == Decimal(0)
    assert 0 < context.run.spent_inr < reserved


def test_an_unknown_outcome_keeps_its_reservation_at_every_level(
    db_engine: sa.Engine,
) -> None:
    """Failing closed about money, consistently.

    A timeout leaves no usage and no status. Nothing says the call was not served
    and billed, so neither the rows nor the run envelope may reclaim it - and
    they must agree, or a run's own figure would drift from the ledger's.
    """
    ledger = ledger_with(db_engine)
    project = uuid.uuid4()

    with budget_context(settings=ledger._settings, project_id=project) as context:
        reservation = ledger.reserve(purpose="flow", max_output_tokens=4_000)
        ledger.record(reservation, usage_known=False)

    assert context.run is not None
    assert context.run.reserved_inr > 0
    for scope in (ledger.scope, project_scope_for(ledger.scope, project)):
        assert row(db_engine, scope)["cost_inr_reserved"] > 0


def test_a_provider_rejection_with_no_usage_releases_everywhere(
    db_engine: sa.Engine,
) -> None:
    """A 4xx produced nothing and is charged nothing, on every level."""
    ledger = ledger_with(db_engine)
    project = uuid.uuid4()

    with budget_context(settings=ledger._settings, project_id=project) as context:
        reservation = ledger.reserve(purpose="flow", max_output_tokens=4_000)
        ledger.record(reservation, usage_known=False, billable=False)

    assert context.run is not None
    assert context.run.reserved_inr == Decimal(0)
    for scope in (ledger.scope, project_scope_for(ledger.scope, project)):
        record = row(db_engine, scope)
        assert record["cost_inr_reserved"] == 0
        assert record["cost_inr"] == 0
        # The call still happened as far as the counter is concerned: it was
        # admitted, and `calls_made` counts admissions.
        assert record["calls_made"] == 1


def test_a_failure_that_reported_usage_is_charged_to_the_project_too(
    db_engine: sa.Engine,
) -> None:
    """A response that arrived and was rejected was generated and billed."""
    ledger = ledger_with(db_engine)
    project = uuid.uuid4()
    provider = BudgetedProvider(
        FakeProvider(
            LLMError("truncated", details={"usage": {"input_tokens": 700, "output_tokens": 900}})
        ),
        ledger,
    )

    with budget_context(settings=ledger._settings, project_id=project), pytest.raises(LLMError):
        provider.generate_structured(schema=Answer, prompt="x" * 300, purpose="flow")

    record = row(db_engine, project_scope_for(ledger.scope, project))
    assert record["input_tokens"] == 700
    assert record["output_tokens"] == 900
    assert record["cost_inr"] > 0


# --- atomicity under contention ----------------------------------------------------


def test_concurrent_reservations_cannot_overspend_two_levels_at_once(
    db_engine: sa.Engine,
) -> None:
    """Both rows are locked in one transaction, so there is no race window.

    Eight threads, a project ceiling that affords three calls. Exactly three may
    be admitted, and the project row's committed cost may never exceed its
    ceiling - which is the invariant a read-then-write guard would break.
    """
    ledger = ledger_with(db_engine, llm_per_project_max_cost_inr=3.0)
    project = uuid.uuid4()
    envelope = RunCostEnvelope(max_cost_inr=Decimal(1_000))
    admitted: list[Any] = []
    refused: list[BudgetExceededError] = []
    barrier = threading.Barrier(8)

    def attempt() -> None:
        barrier.wait()
        try:
            reservation = ledger.reserve(
                purpose="flow",
                max_output_tokens=3_000,
                project_id=project,
                run=envelope,
            )
        except BudgetExceededError as exc:
            refused.append(exc)
        else:
            admitted.append(reservation)

    threads = [threading.Thread(target=attempt) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(admitted) + len(refused) == 8
    record = row(db_engine, project_scope_for(ledger.scope, project))
    assert record["calls_made"] == len(admitted)
    assert Decimal(record["cost_inr"]) + Decimal(record["cost_inr_reserved"]) <= Decimal("3.0")
    assert refused, "the ceiling has to have refused somebody"
    assert all(exc.details["level"] == PROJECT_LEVEL for exc in refused)


# --- the seam: no caller has to remember any of this ------------------------------


def test_the_seam_applies_every_level_without_being_told(db_engine: sa.Engine) -> None:
    """`BudgetedProvider` passes no project and no run, and still meters both.

    This is the design: the guard wraps the provider so a caller cannot forget
    it, which means it cannot take the project as an argument either. A new call
    path inherits all three levels by opening a context, and a path that opens
    none is bounded by the deployment ceiling exactly as before.
    """
    ledger = ledger_with(db_engine)
    project = uuid.uuid4()
    provider = BudgetedProvider(FakeProvider(Answer()), ledger)

    with budget_context(settings=ledger._settings, project_id=project) as context:
        provider.generate_structured(schema=Answer, prompt="x" * 600, purpose="flow")

    assert row(db_engine, project_scope_for(ledger.scope, project))["calls_made"] == 1
    assert context.run is not None and context.run.calls_admitted == 1


def test_every_metered_call_path_goes_through_the_factory(db_engine: sa.Engine) -> None:
    """The bypass audit, as a test rather than as a one-off grep.

    Two call paths reach a paid provider: `app.llm.factory.get_provider`, which
    returns a `BudgetedProvider`, and `app.transcription.gemini`, which reserves
    around its own direct SDK call. Any third one is a bypass, and the cheapest
    way to notice it is to fail here when a new module starts calling the SDK.
    """
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[1] / "app"
    offenders = []
    allowed = {"llm/gemini.py", "transcription/gemini.py"}
    for path in root.rglob("*.py"):
        relative = path.relative_to(root).as_posix()
        if relative in allowed:
            continue
        text = path.read_text(encoding="utf-8")
        if "generate_content(" in text or "from google import genai" in text:
            offenders.append(relative)
    assert not offenders, (
        f"these modules call a provider SDK directly and so bypass the budget seam: {offenders}"
    )


# --- what the refusal says ---------------------------------------------------------


def test_a_refusal_says_which_level_refused_and_what_is_safely_left(
    db_engine: sa.Engine,
) -> None:
    """A refusal that does not name its level sends someone to the wrong place.

    "The project LLM budget is exhausted" was reported identically whether one
    project had spent its share or the whole deployment had - and the second
    sends an operator to the Google console to debug a number that lives in this
    repository.
    """
    ledger = ledger_with(db_engine, llm_project_max_cost_inr=1.0, llm_budget_safety_reserve_inr=0.2)

    with pytest.raises(BudgetExceededError) as exc:
        ledger.reserve(purpose="flow_reconstruction_document_screens", max_output_tokens=10_000)

    details = exc.value.details
    assert details["level"] == DEPLOYMENT_LEVEL
    assert details["refused_purpose"] == "flow_reconstruction_document_screens"
    assert details["cost_remaining"] == 1.0
    assert details["cost_remaining_safe"] == pytest.approx(0.8)
    assert details["cost_basis"] == "application_estimated_not_provider_billed"


def test_the_safe_remaining_withholds_the_reserve_without_moving_the_ceiling(
    db_engine: sa.Engine,
) -> None:
    """The reserve is a statement about trust in the estimate, not a ceiling.

    The ledger is this application's arithmetic over recorded tokens, and the
    audit found 67 real calls that predate it entirely - so what is reported as
    safely available is deliberately less than what is enforced. Conflating them
    would quietly change the number an operator configured.
    """
    ledger = ledger_with(
        db_engine, llm_project_max_cost_inr=10.0, llm_budget_safety_reserve_inr=4.0
    )

    assert ledger.totals().cost_remaining == Decimal("10.0")
    assert ledger.safe_remaining_inr() == Decimal("6.0")
    # And enforcement still uses the full ceiling: a call costing 7 is admitted.
    reservation = ledger.reserve(purpose="flow", max_output_tokens=20_000)
    assert reservation is not None


def test_the_deployment_ceiling_can_be_named_accurately(db_engine: sa.Engine) -> None:
    """`LLM_DEPLOYMENT_MAX_COST_INR` is the same ceiling under the right name.

    The old key keeps its meaning so an existing `.env` is untouched; the new one
    wins when set. They are never two allowances.
    """
    ledger = ledger_with(db_engine, llm_deployment_max_cost_inr=7.0)
    assert ledger.max_cost_inr == Decimal("7.0")

    unset = ledger_with(db_engine, llm_project_max_cost_inr=55.0)
    assert unset.max_cost_inr == Decimal("55.0")


# --- the plan, priced before the first call ---------------------------------------


def test_a_plan_that_does_not_fit_is_refused_before_anything_is_spent(
    db_engine: sa.Engine,
) -> None:
    """The exact failure this was built for.

    A six-batch document reconstruction paid for batch 1, was refused at batch 2
    for 5.22 against 3.80 remaining, and left a third of a flow with no budget to
    finish it. Call-by-call admission cannot see that coming; pricing the whole
    plan can.
    """
    ledger = ledger_with(db_engine, llm_project_max_cost_inr=6.0)
    plan = [
        PlannedCall(
            purpose="screens", estimated_input_tokens=8_000, max_output_tokens=16_000, count=6
        )
    ]

    with pytest.raises(BudgetExceededError) as exc:
        ledger.check_plan(plan, purpose="screens")

    details = exc.value.details
    assert details["stage"] == "budget_preflight"
    assert details["nothing_was_spent"] is True
    assert details["planned_calls"] == 6
    assert details["planned_worst_case_cost"] > details["budget_remaining"]
    # Nothing was claimed: the row is still untouched.
    assert row(db_engine, ledger.scope) is None or row(db_engine, ledger.scope)["calls_made"] == 0


def test_a_plan_that_fits_is_admitted_and_reports_its_arithmetic(
    db_engine: sa.Engine,
) -> None:
    """A caller gets the numbers, not just a verdict."""
    ledger = ledger_with(db_engine, llm_project_max_cost_inr=100.0)
    plan = [
        PlannedCall(
            purpose="screens", estimated_input_tokens=8_000, max_output_tokens=16_000, count=5
        ),
        PlannedCall(purpose="navigation", estimated_input_tokens=25_000, max_output_tokens=16_000),
    ]

    estimate = ledger.check_plan(plan, purpose="document")

    assert estimate.fits is True
    assert estimate.calls == 6
    by_purpose = {name: calls for name, calls, _ in estimate.per_purpose}
    assert by_purpose == {"navigation": 1, "screens": 5}


def test_preflight_can_be_turned_off_without_losing_the_estimate(
    db_engine: sa.Engine,
) -> None:
    """Off restores call-by-call admission only - but still reports the figure.

    The estimate is useful whether or not it is allowed to refuse: it is what an
    operator reads to decide how far a budget will go.
    """
    ledger = ledger_with(db_engine, llm_project_max_cost_inr=1.0, llm_preflight_enabled=False)
    plan = [
        PlannedCall(
            purpose="screens", estimated_input_tokens=8_000, max_output_tokens=16_000, count=6
        )
    ]

    estimate = ledger.check_plan(plan, purpose="screens")

    assert estimate.fits is False, "it still says the truth"
    assert estimate.calls == 6


def test_a_run_s_remaining_allowance_can_be_what_binds_a_plan(
    db_engine: sa.Engine,
) -> None:
    """The plan is judged against the tightest level, not only the deployment."""
    ledger = ledger_with(db_engine, llm_project_max_cost_inr=1_000.0)
    plan = [
        PlannedCall(
            purpose="screens", estimated_input_tokens=8_000, max_output_tokens=16_000, count=4
        )
    ]

    with (
        budget_context(settings=ledger._settings, max_cost_inr=5.0),
        pytest.raises(BudgetExceededError) as exc,
    ):
        ledger.check_plan(plan, purpose="screens")

    assert exc.value.details["level"] == RUN_LEVEL


# --- enforcement off: measured, reported, never blocking --------------------------


def test_nothing_refuses_when_enforcement_is_off(db_engine: sa.Engine) -> None:
    """The development decision, as an invariant rather than a hope.

    Every ceiling is set *hostilely* small here - one rupee at the deployment
    level, one at the project level, one per run - and 20 calls each far
    exceeding all three are admitted anyway. If any level could still refuse,
    this is where it shows.
    """
    ledger = ledger_with(
        db_engine,
        llm_budget_enforced=False,
        llm_project_max_cost_inr=1.0,
        llm_project_max_calls=1,
        llm_project_max_output_tokens=1,
        llm_per_project_max_cost_inr=1.0,
        llm_per_project_max_calls=1,
        llm_max_cost_inr_per_run=1.0,
        llm_budget_safety_reserve_inr=1_000.0,
    )
    project = uuid.uuid4()

    with budget_context(settings=ledger._settings, project_id=project):
        for _ in range(20):
            reservation = ledger.reserve(purpose="flow", max_output_tokens=16_000)
            assert reservation is not None
            ledger.record(reservation, input_tokens=5_000, output_tokens=12_000)

    # ...and it was all still measured, on both levels. Accounting is the half
    # that must survive: turning the measurement off to stop being blocked would
    # be the worst of both.
    deployment = row(db_engine, ledger.scope)
    per_project = row(db_engine, project_scope_for(ledger.scope, project))
    assert deployment["calls_made"] == per_project["calls_made"] == 20
    assert deployment["output_tokens"] == per_project["output_tokens"] == 240_000
    assert Decimal(deployment["cost_inr"]) > Decimal(70), "real cost, far over the ceiling"
    assert deployment["cost_inr_reserved"] == 0, "and every reservation reconciled"


def test_a_stale_ceiling_cannot_re_enable_a_block(db_engine: sa.Engine) -> None:
    """The master switch wins over every other budget setting.

    This is the property the switch exists for: an `.env` left holding
    LLM_PROJECT_MAX_COST_INR=430, LLM_PER_PROJECT_MAX_COST_INR=50,
    LLM_MAX_COST_INR_PER_RUN=25 and LLM_PREFLIGHT_ENABLED=true must not be able
    to block a development run by surprise. The values are read and reported;
    they simply cannot refuse.
    """
    ledger = ledger_with(
        db_engine,
        llm_budget_enforced=False,
        llm_deployment_max_cost_inr=1.0,
        llm_preflight_enabled=True,
    )
    plan = [
        PlannedCall(
            purpose="screens", estimated_input_tokens=20_000, max_output_tokens=16_000, count=12
        )
    ]

    estimate = ledger.check_plan(plan, purpose="document")

    assert estimate.calls == 12
    assert estimate.worst_case_cost_inr > Decimal(50), "the plan is priced honestly"
    assert ledger.enforced is False
    # Priced, reported, and admitted: a preflight that cannot refuse still tells
    # the truth about what the run will cost.


def test_the_safety_reserve_is_inert_when_nothing_is_enforced(
    db_engine: sa.Engine,
) -> None:
    """A reserve withholds availability from a ceiling that can refuse.

    With nothing refusing there is nothing to withhold from, so reporting less
    than is there would be misleading rather than cautious.
    """
    ledger = ledger_with(
        db_engine,
        llm_budget_enforced=False,
        llm_project_max_cost_inr=100.0,
        llm_budget_safety_reserve_inr=40.0,
    )

    assert ledger.safety_reserve_inr == Decimal(0)
    assert ledger.safe_remaining_inr() == Decimal("100.0")


def test_turning_enforcement_on_restores_protection_unchanged(
    db_engine: sa.Engine,
) -> None:
    """One line brings it back, at whatever ceilings are configured.

    Nothing was deleted to disable enforcement, which is what makes restoring it
    a setting rather than a re-implementation.
    """
    scope = f"test-{uuid.uuid4().hex[:12]}"
    off = ProjectBudgetLedger(
        settings=settings_for(llm_budget_enforced=False, llm_project_max_cost_inr=1.0),
        engine=db_engine,
        scope=scope,
    )
    on = ProjectBudgetLedger(
        settings=settings_for(llm_budget_enforced=True, llm_project_max_cost_inr=1.0),
        engine=db_engine,
        scope=scope,
    )

    assert off.reserve(purpose="flow", max_output_tokens=16_000) is not None
    with pytest.raises(BudgetExceededError) as exc:
        on.reserve(purpose="flow", max_output_tokens=16_000)
    assert exc.value.details["level"] == DEPLOYMENT_LEVEL


# --- unenforced means measured, never refused, at EVERY level ------------------
#
# `Settings.llm_budget_enforced` says "every ceiling is reported but none
# blocks". The run envelope honoured it; the persisted project and deployment
# scopes did not, so a deployment that had switched enforcement off still had
# generation refused at the provider seam once a project passed its ceiling —
# while `/budget` reported `"enforced": false` and the preflight reported a
# refusal that was never going to come from the code it named.


def spent_to(engine: sa.Engine, ledger: ProjectBudgetLedger, calls: int) -> None:
    """Burn `calls` worth of reservations so the next one is over the ceiling."""
    for _ in range(calls):
        reservation = ledger.reserve(purpose="test_generation", max_output_tokens=40_000)
        ledger.record(reservation, input_tokens=30_000, output_tokens=40_000)


def test_an_unenforced_project_ceiling_admits_the_call(db_engine: sa.Engine) -> None:
    """The headline: a project over its cost ceiling still generates."""
    ledger = ledger_with(db_engine, llm_budget_enforced=False, llm_project_max_cost_inr=1.0)

    # Way past a 1.00 ceiling, and every one of them is admitted.
    for _ in range(3):
        reservation = ledger.reserve(purpose="test_generation", max_output_tokens=40_000)
        ledger.record(reservation, input_tokens=30_000, output_tokens=40_000)

    totals = ledger.totals().to_metrics()
    assert totals["cost"] > 1.0, "the spend is past the ceiling and was not refused"


def test_an_enforced_project_ceiling_still_refuses(db_engine: sa.Engine) -> None:
    """The guard is intact where a deployment asks for it."""
    ledger = ledger_with(db_engine, llm_budget_enforced=True, llm_project_max_cost_inr=1.0)

    with pytest.raises(BudgetExceededError):
        for _ in range(3):
            reservation = ledger.reserve(purpose="test_generation", max_output_tokens=40_000)
            ledger.record(reservation, input_tokens=30_000, output_tokens=40_000)


def test_an_unenforced_deployment_token_envelope_admits_the_call(
    db_engine: sa.Engine,
) -> None:
    """The level that was silently exhausted in the live deployment."""
    ledger = ledger_with(
        db_engine,
        llm_budget_enforced=False,
        llm_project_max_output_tokens=1_000,
        llm_project_max_calls=1,
    )

    for _ in range(3):
        reservation = ledger.reserve(purpose="test_generation", max_output_tokens=40_000)
        ledger.record(reservation, input_tokens=100, output_tokens=40_000)

    totals = ledger.totals().to_metrics()
    assert totals["output_tokens"] >= 120_000
    assert totals["calls_made"] == 3


def test_unenforced_spending_is_still_fully_measured(db_engine: sa.Engine) -> None:
    """Telemetry is the point of an unenforced ledger, so it must stay exact."""
    ledger = ledger_with(db_engine, llm_budget_enforced=False, llm_project_max_cost_inr=1.0)

    reservation = ledger.reserve(purpose="test_generation", max_output_tokens=40_000)
    ledger.record(reservation, input_tokens=1_234, output_tokens=5_678, thinking_tokens=90)

    totals = ledger.totals().to_metrics()
    assert totals["calls_made"] == 1
    assert totals["input_tokens"] == 1_234
    assert totals["output_tokens"] == 5_678
    assert totals["thinking_tokens"] == 90
    assert totals["cost"] > 0, "cost is still priced, it simply does not refuse"


def test_an_unenforced_preflight_estimate_never_raises(db_engine: sa.Engine) -> None:
    """`check_plan` agrees with the seam: it reports, it does not refuse."""
    ledger = ledger_with(db_engine, llm_budget_enforced=False, llm_project_max_cost_inr=1.0)

    estimate = ledger.check_plan(
        [PlannedCall(purpose="test_generation", max_output_tokens=40_000, count=2)],
        purpose="test_generation",
    )

    assert estimate.fits is False, "the arithmetic is reported honestly"
    assert estimate.worst_case_cost_inr > 0
