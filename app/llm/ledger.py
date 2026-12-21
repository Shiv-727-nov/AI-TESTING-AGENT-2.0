"""The LLM spend ledger: three levels of budget, enforced in one reservation.

**The three are different promises, and conflating them has already cost us a
run.** A forensic audit found the single `llm_budget_ledger` row named "project"
being read as a per-project allowance when it is deployment-wide, so a new
project began with whatever the previous thirty had left; and found that no level
bounded a *run*'s money at all, because `app.flow.budget.RunBudget` bounds calls
and output tokens, which is not the same statement. So they are now named for
what they bound:

    deployment  cumulative, every project, every modality, forever
                row `scope` (LLM_BUDGET_SCOPE, "project" by default - the name
                is historical; the row is not per project)
                ceiling LLM_PROJECT_MAX_COST_INR / LLM_DEPLOYMENT_MAX_COST_INR
    project     cumulative for one project id, row `scope:<project uuid>`
                ceiling LLM_PER_PROJECT_MAX_COST_INR (optional; accounting-only
                when unset)
    run         one reconstruction or one generation, in memory
                ceiling LLM_MAX_COST_INR_PER_RUN, see `app.llm.context`

`reserve` checks all three together and claims from all of them or from none, so
a call is refused by whichever binds first and no level can hold a claim for a
call another level refused.

This module is the cumulative ceiling every LLM call draws against, whatever the
modality:

    transcript reconstruction ─┐
    audio transcription       ─┼─> LLMBudgetLedger rows ─> refuse or admit
    test generation           ─┘

**Which project and which run come from `app.llm.context`**, not from arguments:
the guard lives at the provider seam precisely so no caller has to remember it,
which means no caller can be asked to pass them. A path that opens no context is
bounded by the deployment ceiling exactly as it was before the other two levels
existed - they tighten, never loosen.

**It is enforced at the seam, not at the call sites.** `app.llm.factory` wraps
every provider in `BudgetedProvider`, and `app.transcription.gemini` reserves
around its own direct call, so a new caller inherits the guard by using the
provider rather than by remembering to ask. That is deliberate: a guard that
each caller must opt into is a guard that the next milestone forgets.

**Reservation is atomic, and survives the rollback of the run that spent the
money.** Two properties, both of which a naive counter gets wrong:

* *Atomic* — the decision and the claim happen in one transaction, with every
  row it touches locked `FOR UPDATE` in a deterministic order. Two concurrent
  callers cannot both pass the last slot: the second blocks on the lock, then
  re-reads the committed row and re-checks. There is no read-then-write window
  to race in, and a refusal raised inside that transaction rolls back, so
  nothing is claimed anywhere - not even on a row that would have admitted it.
* *Durable* — every write happens on this module's **own** connection and is
  committed immediately, never through the caller's session. A reservation
  written in the caller's transaction would be erased by the rollback of the
  failed run that incurred it, which is precisely the spend that most needs
  recording.

**Money is what is enforced.** The ceiling is `LLM_PROJECT_MAX_COST_INR`,
priced from the provider's verified published rates via `app.llm.pricing`. Token
and call envelopes are kept as *secondary* controls: once a price is configured
money binds first - ₹400 buys 1,333,333 output tokens, so a 3,000,000-token
envelope could never be reached - but if every rate were misconfigured to zero,
cost could not bind and those envelopes would be the only thing left. Defence in
depth, in that order.
"""

import logging
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import timedelta
from decimal import Decimal
from typing import Any

import sqlalchemy as sa

from app.config import Settings, get_settings
from app.core.errors import BudgetExceededError
from app.llm.context import RunCostEnvelope, current_budget_context
from app.llm.pricing import InputModality, Pricing
from app.models.budget import RESERVATION_KEPT, LLMBudgetLedger, LLMBudgetReservation

logger = logging.getLogger(__name__)


#: How often the call path runs the stale-reservation sweeper, per process.
_SWEEP_INTERVAL_SECONDS = 300.0


@dataclass(frozen=True)
class SweepResult:
    """What one `BudgetLedger.sweep_stale` pass settled."""

    settled: int
    cost_inr: Decimal
    action: str


#: `details["stage"]` on the error, so an aborted call is distinguishable from a
#: model-output failure at a glance.
BUDGET_STAGE = "project_budget"

#: `details["stage"]` when a whole *plan* was priced and refused before its first
#: call, rather than one call being refused mid-run. The distinction matters to
#: an operator: a preflight refusal means nothing has been spent and nothing is
#: half-done, which is the opposite of what a mid-run refusal means.
PREFLIGHT_STAGE = "budget_preflight"

#: Which of the three levels refused a call, in `details["level"]`.
DEPLOYMENT_LEVEL = "deployment"
PROJECT_LEVEL = "project"
RUN_LEVEL = "run"

#: Separator between the deployment scope and a project id in a per-project
#: ledger row's key. A colon cannot occur in a UUID, so the two parts of the key
#: are always recoverable, and an existing deployment row (no colon) can never be
#: mistaken for a project row.
SCOPE_SEPARATOR = ":"

#: Said in every budget payload, because the distinction has already caused one
#: wrong conclusion. Every figure this ledger holds is computed by
#: `app.llm.pricing` from token counts the provider reported, against a rate card
#: in configuration. It is not the provider's invoice: it cannot see cache
#: discounts, preview-model pricing, exchange-rate movement, or any call made
#: before this ledger existed.
ESTIMATED_COST_BASIS = "application_estimated_not_provider_billed"


def project_scope_for(deployment_scope: str, project_id: uuid.UUID | str) -> str:
    """The ledger row key for one project's cumulative spend.

    `"project"` + `"9597eb00-..."` -> `"project:9597eb00-..."`, 44 characters,
    inside the column's 64. Deriving the key rather than adding a column is what
    makes per-project accounting additive: no migration, no foreign key - which
    this ledger deliberately does not have, because it outlives both the project
    and the run - and every existing row keeps its meaning.
    """
    return f"{deployment_scope}{SCOPE_SEPARATOR}{project_id}"


class _FromContext:
    """Sentinel: take this argument from the ambient budget context.

    The default for `project_id` and `run` so that a caller which knows nothing
    about either still gets both levels enforced. Passing `None` explicitly is
    different, and means *no* project row and *no* run ceiling - which is what
    the ledger's own tests want.
    """

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return "<from budget context>"


FROM_CONTEXT = _FromContext()


@dataclass(frozen=True)
class _ScopeLimits:
    """One ledger row and the ceilings that apply to it."""

    scope: str
    level: str
    max_cost_inr: Decimal | None
    max_calls: int | None
    max_output_tokens: int | None

    def refusal(
        self, row: Any, *, wanted_cost: Decimal, wanted_tokens: int
    ) -> tuple[str, Any, Any] | None:
        """Which ceiling this row cannot admit the call under, if any.

        Returns `(limit, allowed, would_reach)` or `None`. Money is checked
        first because money is the real budget; the call and token envelopes
        answer only when one of them binds, which in a correctly priced
        configuration means the price list is wrong rather than the budget
        spent.

        **Asked only when ceilings may refuse.** `LLMBudgetLedger.reserve`
        calls this when `enforced` is true and skips it otherwise; the answer
        is the same arithmetic either way, which is what keeps
        `estimate_plan`'s report honest while nothing blocks.
        """
        committed_cost = Decimal(row.cost_inr) + Decimal(row.cost_inr_reserved)
        if self.max_cost_inr is not None and committed_cost + wanted_cost > self.max_cost_inr:
            return "cost_inr", float(self.max_cost_inr), float(committed_cost + wanted_cost)
        if self.max_calls is not None and row.calls_made + 1 > self.max_calls:
            return "calls", self.max_calls, row.calls_made + 1
        committed_tokens = row.output_tokens + row.output_tokens_reserved
        if (
            self.max_output_tokens is not None
            and committed_tokens + wanted_tokens > self.max_output_tokens
        ):
            return "output_tokens", self.max_output_tokens, committed_tokens + wanted_tokens
        return None


@dataclass(frozen=True)
class PlannedCall:
    """One call a run intends to make, priced before any of them is made.

    `max_output_tokens` is the ceiling that call will be *allowed* to reach, not
    a guess at what it will use, because that is what the reservation will claim
    and therefore what admission will be decided on.
    """

    purpose: str
    estimated_input_tokens: int = 0
    max_output_tokens: int = 0
    modality: InputModality = InputModality.TEXT
    count: int = 1


@dataclass(frozen=True)
class PlanEstimate:
    """What a whole plan would cost at its ceilings, and whether it fits.

    Reported whether or not it fits, so an operator can see the arithmetic
    rather than only the verdict - and so the same numbers can answer "what
    would this cost?" with no call made at all.
    """

    purpose: str
    calls: int
    worst_case_cost_inr: Decimal
    remaining_inr: Decimal
    binding_level: str | None
    fits: bool
    per_purpose: tuple[tuple[str, int, float], ...] = ()
    currency: str = "INR"

    def to_metrics(self) -> dict[str, Any]:
        return {
            "purpose": self.purpose,
            "planned_calls": self.calls,
            "planned_worst_case_cost": float(self.worst_case_cost_inr),
            "budget_remaining": float(self.remaining_inr),
            "binding_level": self.binding_level,
            "fits": self.fits,
            "currency": self.currency,
            # Said here too, not only on a refusal: an estimate recorded on a
            # run is read later, by someone who did not see the refusal path.
            "cost_basis": ESTIMATED_COST_BASIS,
            "by_purpose": [
                {"purpose": purpose, "calls": calls, "worst_case_cost": cost}
                for purpose, calls, cost in self.per_purpose
            ],
        }


@dataclass(frozen=True)
class Reservation:
    """One admitted call's claim on the project budget.

    Returned by `reserve` and handed back to `record`, so releasing a
    reservation cannot release a different amount than was taken. `scope` and
    `reserved` together are all `record` needs; nothing about the call's content
    is carried.
    """

    scope: str
    reserved: int
    #: The worst-case cost this call claimed, released by `record`. Money is the
    #: budget's actual unit; the token figure above is the secondary envelope.
    reserved_inr: Decimal = Decimal(0)
    #: Which input rate applies, so reconciliation prices real usage the same way
    #: the reservation priced the estimate.
    modality: InputModality = InputModality.TEXT
    purpose: str | None = None
    #: **Every** ledger row this call claimed against, deployment row first.
    #: Empty means `scope` alone, which is what a hand-built reservation in a
    #: test means. `record` releases from all of them or from none: a reservation
    #: that was taken atomically has to be returned the same way, or a project
    #: row would hold a claim the deployment row had already released.
    scopes: tuple[str, ...] = ()
    #: The in-memory run ceiling this call was also admitted by, reconciled
    #: alongside the rows so a run's own figure cannot drift from the ledger's.
    run: RunCostEnvelope | None = field(default=None, repr=False)
    #: The `llm_budget_reservations` row holding this claim (R-08). `None` for
    #: a hand-built reservation in a test, which settles the totals only.
    id: uuid.UUID | None = None
    #: The rates the claim was priced at, so reconciliation uses the same ones.
    pricing: Pricing | None = field(default=None, repr=False)

    @property
    def claimed_scopes(self) -> tuple[str, ...]:
        return self.scopes or (self.scope,)


@dataclass(frozen=True)
class LedgerTotals:
    """A snapshot of one scope's cumulative spend."""

    scope: str
    calls_made: int
    input_tokens: int
    output_tokens: int
    thinking_tokens: int
    output_tokens_reserved: int
    cost_inr: Decimal
    cost_inr_reserved: Decimal
    #: `None` means this level has no ceiling of that kind configured, which is
    #: the normal state of a per-project row: it accounts, and the deployment
    #: ceiling is what refuses. Reported as `None` rather than borrowing the
    #: deployment's number, which would read as a per-project allowance.
    max_calls: int | None
    max_output_tokens: int | None
    max_cost_inr: Decimal | None
    currency: str
    priced: bool
    #: Which level this row is, so a payload carrying two of them is readable.
    level: str = DEPLOYMENT_LEVEL

    @property
    def bounded(self) -> bool:
        """Whether a money ceiling applies to this level at all."""
        return self.max_cost_inr is not None

    @property
    def calls_remaining(self) -> int | None:
        return None if self.max_calls is None else max(self.max_calls - self.calls_made, 0)

    @property
    def output_committed(self) -> int:
        return self.output_tokens + self.output_tokens_reserved

    @property
    def output_tokens_remaining(self) -> int | None:
        if self.max_output_tokens is None:
            return None
        return max(self.max_output_tokens - self.output_committed, 0)

    @property
    def cost_committed(self) -> Decimal:
        """Spend plus the worst case held by calls in flight."""
        return self.cost_inr + self.cost_inr_reserved

    @property
    def cost_remaining(self) -> Decimal:
        """What this level has left, or everything when it has no ceiling.

        An unbounded level must not report `0` remaining - that would read as
        exhausted to every caller that compares it - so it reports its committed
        spend's own magnitude as irrelevant and yields the largest value a
        comparison can take: there is nothing here to bind.
        """
        if self.max_cost_inr is None:
            return Decimal("Infinity")
        return max(self.max_cost_inr - self.cost_committed, Decimal(0))

    def to_metrics(self) -> dict[str, Any]:
        """Telemetry for `processing_runs.input_summary` and for an operator.

        Deliberately the same vocabulary as `RunBudget.to_metrics`, prefixed by
        the caller, so a run's own spend and the project total read side by side.
        """
        return {
            "scope": self.scope,
            "level": self.level,
            "bounded": self.bounded,
            "calls_made": self.calls_made,
            "calls_allowed": self.max_calls,
            "calls_remaining": self.calls_remaining,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "thinking_tokens": self.thinking_tokens,
            "thinking_share_of_output": (
                round(self.thinking_tokens / self.output_tokens, 4) if self.output_tokens else 0.0
            ),
            "output_tokens_reserved": self.output_tokens_reserved,
            "output_tokens_allowed": self.max_output_tokens,
            "output_tokens_remaining": self.output_tokens_remaining,
            # Money: what the budget is actually denominated in. Floats only
            # here, at the JSON boundary, never in the arithmetic or the column.
            "cost": float(self.cost_inr),
            "cost_reserved": float(self.cost_inr_reserved),
            "cost_allowed": (float(self.max_cost_inr) if self.max_cost_inr is not None else None),
            # `None`, never `inf`: an unbounded level has no number to report and
            # JSON has no infinity, so saying "not applicable" is both the honest
            # answer and the serialisable one.
            "cost_remaining": (
                float(self.cost_remaining) if self.max_cost_inr is not None else None
            ),
            "currency": self.currency,
            "pricing_configured": self.priced,
            "cost_basis": ESTIMATED_COST_BASIS,
        }


class ProjectBudgetLedger:
    """The project's cumulative LLM budget, enforced before every call.

    `engine` is injectable so tests can point the ledger at a throwaway
    database; left unset it uses the application engine. Every statement runs in
    its own short transaction on its own connection — see the module docstring
    for why that is not an oversight.
    """

    #: When this process last ran the stale-reservation sweeper (R-08).
    _last_sweep: float = float("-inf")

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        engine: sa.Engine | None = None,
        scope: str | None = None,
    ) -> None:
        self._settings = settings if settings is not None else get_settings()
        self._engine = engine
        # Configuration owns the scope; an explicit argument still wins, which is
        # what lets a test meter against an isolated row.
        self.scope = scope if scope is not None else self._settings.llm_budget_scope

    @property
    def engine(self) -> sa.Engine:
        if self._engine is None:
            # Imported lazily so constructing a ledger does not open a
            # connection, matching `app.db`'s own promise.
            from app.db import engine

            self._engine = engine
        return self._engine

    @property
    def enabled(self) -> bool:
        """Whether a project-wide ceiling is configured at all.

        Off means *unbounded*, which is a deliberate and loud choice: the
        setting defaults to on, and a run with it off is reported as such in
        telemetry rather than looking guarded.
        """
        return self._settings.llm_project_budget_enabled

    @property
    def max_calls(self) -> int:
        """The secondary call envelope, via the typed accessor.

        `llm_project_max_calls` is `int | None` so that "unset" can mean
        "derived from the money ceiling"; the accessor has already resolved it.
        Read through the accessor rather than the field so this layer never
        re-applies the fallback - two copies of a derivation is how the envelope
        and the ceiling it is sized against came apart.
        """
        return self._settings.llm_project_calls_envelope

    @property
    def max_output_tokens(self) -> int:
        """The secondary output-token envelope. See `max_calls`."""
        return self._settings.llm_project_output_token_envelope

    @property
    def max_cost_inr(self) -> Decimal:
        """The real budget: admitted estimated spend, in the price currency.

        **This is the DEPLOYMENT-wide ceiling**, whatever the historical name of
        the setting says. Which setting name wins is resolved once, in
        `Settings.deployment_max_cost_inr`, because the derived secondary
        envelopes are sized against the same number and a second copy of the
        precedence rule is how two numbers that must agree stop agreeing.
        """
        return Decimal(str(self._settings.deployment_max_cost_inr))

    @property
    def enforced(self) -> bool:
        """Whether any ceiling may REFUSE a call.

        Separate from `enabled`, which is whether the ledger participates at
        all. Off means every level is measured and reported and none blocks -
        see `Settings.llm_budget_enforced` for why the two had to be split, and
        for the one line that restores protection.
        """
        return self._settings.llm_budget_enforced

    @property
    def safety_reserve_inr(self) -> Decimal:
        """Headroom withheld from what is *reported* as safely available.

        Not enforced, and deliberately so. The enforced ceiling is a statement
        about this application's own estimate; this is a statement about how far
        that estimate can be trusted, and conflating them would quietly change
        the ceiling an operator configured.
        """
        if not self.enforced:
            # A reserve exists only to withhold availability from a ceiling that
            # can refuse. With nothing refusing there is nothing to withhold
            # from, and reporting less than is there would be misleading rather
            # than cautious.
            return Decimal(0)
        return Decimal(str(self._settings.llm_budget_safety_reserve_inr))

    @property
    def pricing(self) -> Pricing:
        return Pricing.from_settings(self._settings)

    def pricing_for(self, model: str | None) -> Pricing:
        """The rates for `model`, or the default model's when none is named (R-10)."""
        return Pricing.from_settings(self._settings, model or self._settings.default_model())

    @property
    def estimated_chars_per_token(self) -> float:
        """Divisor for estimating a prompt's input exposure before a call."""
        return self._settings.llm_estimated_chars_per_token

    @property
    def audio_estimated_input_tokens(self) -> int:
        """Worst-case audio input tokens assumed for one transcription call."""
        return self._settings.llm_audio_estimated_input_tokens

    @property
    def default_max_output_tokens(self) -> int:
        """What to reserve for a call that named no ceiling of its own.

        The configured global default, which is what such a call will actually be
        allowed by the provider — so the reservation matches the exposure rather
        than guessing at it.
        """
        return self._settings.llm_max_output_tokens

    # --- the guard -----------------------------------------------------------------

    def reserve(
        self,
        *,
        purpose: str | None,
        max_output_tokens: int,
        estimated_input_tokens: int = 0,
        modality: InputModality = InputModality.TEXT,
        project_id: uuid.UUID | None | _FromContext = FROM_CONTEXT,
        run: RunCostEnvelope | None | _FromContext = FROM_CONTEXT,
        model: str | None = None,
    ) -> Reservation | None:
        """Admit one provider call against the project budget, or refuse it.

        Called immediately before the provider, so a refusal costs nothing. Three
        ceilings are checked together, and **money is the one that matters**:

        * `cost_inr + cost_inr_reserved + worst-case cost <= max_cost_inr`
        * `calls_made + 1 <= max_calls`                              (secondary)
        * `output committed + max_output_tokens <= max_output_tokens` (secondary)

        The worst case is `estimated_input_tokens x input rate + max_output_tokens
        x output rate`, with the audio rate applied when `modality` says so and the
        output rate covering thinking tokens, because Google prices output
        including reasoning. Reserving the ceiling rather than a guess is what
        makes admission preventive: a call is refused when it *could* exceed the
        budget, not once it has.

        One `UPDATE` does all three checks and the claim together, under the row's
        lock, so the decision cannot be raced and no partial claim is possible.
        Returns the `Reservation` to hand to `record`, or `None` when no project
        ceiling is configured.

        Raises `BudgetExceededError`, which is never repairable: re-asking is
        another call, and another call is the thing being refused.
        """
        if not self.enabled:
            return None
        self._maybe_sweep()

        # R-10: priced at the rates of the model actually called; reconciled
        # at the same rates by `record`.
        pricing = self.pricing_for(model)
        cost = pricing.worst_case_cost(
            estimated_input_tokens=estimated_input_tokens,
            max_output_tokens=max_output_tokens,
            modality=modality,
        )
        resolved_project, envelope = self._resolve(project_id, run)
        claims = self._claims(resolved_project)

        # **The run ceiling is checked first, because checking it costs nothing.**
        # It is in memory, so a refusal here needs no transaction and no lock;
        # and it is the level most likely to bind on a runaway workflow, which is
        # the case worth failing fast.
        if envelope is not None and not envelope.claim(cost, enforce=self.enforced):
            raise self._exceeded_run(
                envelope, purpose=purpose, wanted_cost=cost, wanted_tokens=max_output_tokens
            )

        table = LLMBudgetLedger.__table__
        names = [claim.scope for claim in claims]
        try:
            # Inside the `try`: it writes too, and a failure here must also give
            # the run envelope its claim back.
            self._ensure_rows(names)
            with self.engine.begin() as connection:
                # **One transaction, both rows, locked in a deterministic order.**
                # `FOR UPDATE` with `ORDER BY scope` means two concurrent
                # reservations take the rows in the same sequence, so they
                # serialise instead of deadlocking, and the second re-reads what
                # the first committed rather than deciding on a stale snapshot.
                # The decision and the claim then happen under the same locks, so
                # there is no read-then-write window to race in - the property
                # the single conditional UPDATE had, extended to more than one
                # row.
                rows = {
                    row.scope: row
                    for row in connection.execute(
                        sa.select(
                            table.c.scope,
                            table.c.calls_made,
                            table.c.input_tokens,
                            table.c.output_tokens,
                            table.c.thinking_tokens,
                            table.c.output_tokens_reserved,
                            table.c.cost_inr,
                            table.c.cost_inr_reserved,
                        )
                        .where(table.c.scope.in_(names))
                        .order_by(table.c.scope)
                        .with_for_update()
                    ).all()
                }
                for claim in claims:
                    row = rows.get(claim.scope)
                    if row is None:  # pragma: no cover - `_ensure_rows` just ran
                        continue
                    # **Only where a ceiling may refuse.** The run envelope
                    # above has honoured `enforced` since it was added; these
                    # persisted scopes did not, so a deployment configured with
                    # `LLM_BUDGET_ENFORCED=false` still had its project and
                    # deployment ceilings refuse calls at this seam - the exact
                    # opposite of what that setting says, and of what the
                    # preflight then reported. A project at 73.43 of a 100.00
                    # ceiling could not generate, while `/budget` said
                    # `"enforced": false`.
                    #
                    # Unenforced now means measured and never refused, at every
                    # level. The claim below is still written either way, so
                    # usage, cost and the reservation accounting continue
                    # unchanged and a later run can still see what was spent.
                    refused = (
                        claim.refusal(row, wanted_cost=cost, wanted_tokens=max_output_tokens)
                        if self.enforced
                        else None
                    )
                    if refused is not None:
                        # Raised *inside* the transaction, so the rollback is
                        # what guarantees nothing was claimed anywhere - not even
                        # on a row that would have admitted the call.
                        limit, allowed, would_reach = refused
                        raise self._exceeded(
                            claim,
                            row,
                            purpose=purpose,
                            limit=limit,
                            allowed=allowed,
                            would_reach=would_reach,
                            wanted_cost=cost,
                        )
                connection.execute(
                    sa.update(table)
                    .where(table.c.scope.in_(names))
                    .values(
                        calls_made=table.c.calls_made + 1,
                        output_tokens_reserved=(table.c.output_tokens_reserved + max_output_tokens),
                        cost_inr_reserved=table.c.cost_inr_reserved + cost,
                    )
                )
                # R-08: the claim as a row of its own, in the same transaction,
                # so one left behind can be found and settled by `sweep_stale`.
                reservation_id = uuid.uuid4()
                connection.execute(
                    sa.insert(LLMBudgetReservation.__table__).values(
                        id=reservation_id,
                        scopes=sorted(names),
                        output_tokens=max_output_tokens,
                        cost_inr=cost,
                        purpose=(purpose or None) and str(purpose)[:120],
                    )
                )
        except BaseException:
            # The durable rows refused - or the database failed (review item
            # R-11: only a refusal used to release) - so the run envelope must
            # not keep the claim it took above. It would starve the rest of a
            # run that never made this call.
            if envelope is not None:
                envelope.release(cost)
            raise

        return Reservation(
            scope=self.scope,
            reserved=max_output_tokens,
            reserved_inr=cost,
            modality=modality,
            purpose=purpose,
            scopes=tuple(names),
            run=envelope,
            id=reservation_id,
            pricing=pricing,
        )

    def _resolve(
        self,
        project_id: uuid.UUID | None | _FromContext,
        run: RunCostEnvelope | None | _FromContext,
    ) -> tuple[uuid.UUID | None, RunCostEnvelope | None]:
        """Fill in whatever the caller left to the ambient context.

        The default, so that a call path which knows nothing about projects or
        runs - everything reaching the provider through `app.llm.factory` - is
        still metered at all three levels. An explicit `None` opts out and is
        respected, which is how the ledger's own tests meter one row.
        """
        context = current_budget_context()
        resolved_project = (
            (context.project_id if context is not None else None)
            if isinstance(project_id, _FromContext)
            else project_id
        )
        envelope = (
            (context.run if context is not None else None) if isinstance(run, _FromContext) else run
        )
        return resolved_project, envelope

    def _claims(self, project_id: uuid.UUID | None) -> tuple[_ScopeLimits, ...]:
        """The rows this call draws on, and each one's ceilings.

        The deployment row always; the project row as well when per-project
        accounting is on and a project is known. A project row with no
        configured ceiling is still claimed against - that is what makes "what
        did this project cost?" answerable from the ledger - but it can only
        *account*, never refuse, because all three of its limits are `None`.
        """
        # **One place decides whether anything can refuse.** When enforcement is
        # off every ceiling is passed as `None`, so `_ScopeLimits.refusal` cannot
        # return a refusal for any level - and the rest of `reserve` is
        # unchanged, which means the rows are still claimed, charged and
        # reconciled exactly as before. No second code path, and no way for a
        # stale ceiling left in an `.env` to re-enable a block.
        enforced = self.enforced
        claims = [
            _ScopeLimits(
                scope=self.scope,
                level=DEPLOYMENT_LEVEL,
                max_cost_inr=self.max_cost_inr if enforced else None,
                max_calls=self.max_calls if enforced else None,
                max_output_tokens=self.max_output_tokens if enforced else None,
            )
        ]
        if project_id is not None and self._settings.llm_per_project_budget_enabled:
            ceiling = self._settings.llm_per_project_max_cost_inr
            calls = self._settings.llm_per_project_max_calls
            claims.append(
                _ScopeLimits(
                    scope=project_scope_for(self.scope, project_id),
                    level=PROJECT_LEVEL,
                    max_cost_inr=(
                        Decimal(str(ceiling)) if enforced and ceiling is not None else None
                    ),
                    max_calls=calls if enforced else None,
                    max_output_tokens=None,
                )
            )
        return tuple(claims)

    def record(
        self,
        reservation: Reservation | None,
        *,
        input_tokens: int = 0,
        output_tokens: int = 0,
        thinking_tokens: int = 0,
        usage_known: bool = True,
        billable: bool = True,
        sent: bool = True,
    ) -> None:
        """Reconcile one call's reservation with what it actually cost.

        `sent=False` says the request never left this process; the call is then
        also taken off `calls_made`, which counts calls made, not attempts
        refused locally (review item R-11).

        Three outcomes, and the difference between them is what keeps the ledger
        honest about money rather than merely cautious:

        * **usage reported** (`usage_known=True`) - the reservation is released and
          the real cost charged, priced from the same rates and the same modality
          the reservation used. This is the path a *successful* call takes, and
          also the path a 200 response the application later rejects takes: a
          truncation or a schema violation was generated and billed, so it is
          charged.
        * **a provider rejection with no usage** (`usage_known=False`,
          `billable=False`) - a 4xx or 5xx, which the provider does not charge
          for. The reservation is released and nothing is charged.
        * **an unknown outcome** (`usage_known=False`, `billable=True`) - a
          timeout, a dropped connection, a cancellation. The reservation is
          deliberately **kept**: nothing says the call was not billed, and
          releasing it would let a run of timeouts reclaim budget it cannot prove
          it did not spend. Failing closed.

        `output_tokens` must already include thinking tokens, because that is how
        the output rate is priced.

        Never raises. A ledger write that fails must not turn a successful call
        into an error, so the failure is logged; the reservation then stands,
        which errs toward refusing later calls rather than permitting them.
        """
        if reservation is None:
            return

        table = LLMBudgetLedger.__table__
        values: dict[str, Any] = {}
        cost: Decimal | None = None

        if usage_known:
            cost = (reservation.pricing or self.pricing).actual_cost(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                modality=reservation.modality,
            )
            values |= {
                "input_tokens": table.c.input_tokens + max(input_tokens, 0),
                "output_tokens": table.c.output_tokens + max(output_tokens, 0),
                "thinking_tokens": table.c.thinking_tokens + max(thinking_tokens, 0),
                "cost_inr": table.c.cost_inr + cost,
            }
        if usage_known or not billable:
            # `GREATEST` keeps the counters at or above zero even if a release
            # arrives twice, which the CHECK constraints would otherwise reject.
            values |= {
                "output_tokens_reserved": sa.func.greatest(
                    table.c.output_tokens_reserved - reservation.reserved, 0
                ),
                "cost_inr_reserved": sa.func.greatest(
                    table.c.cost_inr_reserved - reservation.reserved_inr, 0
                ),
            }
            if not sent:
                values["calls_made"] = sa.func.greatest(table.c.calls_made - 1, 0)
        # The in-memory run envelope is reconciled on exactly the same terms as
        # the rows, including the unknown-outcome case: `reconcile` with `None`
        # keeps the reservation. Done before the rows so a database failure
        # cannot leave the run's own figure overstating what it released.
        if reservation.run is not None:
            if usage_known:
                reservation.run.reconcile(reserved=reservation.reserved_inr, actual=cost)
            elif not billable:
                reservation.run.release(reservation.reserved_inr)

        reservations = LLMBudgetReservation.__table__
        if not values:
            # An unknown outcome: the reservation stands, marked so the sweeper
            # knows the call is over and only its bill is in doubt.
            if reservation.id is not None:
                try:
                    with self.engine.begin() as connection:
                        connection.execute(
                            sa.update(reservations)
                            .where(reservations.c.id == reservation.id)
                            .values(state=RESERVATION_KEPT)
                        )
                except sa.exc.SQLAlchemyError:
                    logger.warning("could not mark a kept reservation", exc_info=True)
            return

        try:
            with self.engine.begin() as connection:
                # Every row the reservation claimed, in one transaction. A
                # reservation taken atomically has to be returned atomically, or
                # the project row would hold a claim the deployment row had
                # already released and the two would drift apart permanently.
                #
                # Lock order is reservation row, then ledger rows in `scope`
                # order - the order the sweeper takes them in. Taking the
                # ledger rows first let a record and a sweep each hold one and
                # wait for the other. `reserve` holds no existing reservation
                # row, so it cannot join that cycle (review item R-11).
                if reservation.id is not None:
                    settled = connection.execute(
                        sa.delete(reservations)
                        .where(reservations.c.id == reservation.id)
                        .returning(reservations.c.id)
                    ).first()
                    if settled is None:
                        # Already settled - recorded twice, or the sweeper got
                        # there first. Releasing again would return budget
                        # that is no longer held.
                        return
                connection.execute(
                    sa.select(table.c.scope)
                    .where(table.c.scope.in_(reservation.claimed_scopes))
                    .order_by(table.c.scope)
                    .with_for_update()
                )
                connection.execute(
                    sa.update(table)
                    .where(table.c.scope.in_(reservation.claimed_scopes))
                    .values(**values)
                )
        except sa.exc.SQLAlchemyError:
            logger.warning(
                "could not reconcile the project budget for purpose %s",
                reservation.purpose,
                exc_info=True,
            )

    # --- the sweeper (R-08) ---------------------------------------------------------

    def sweep_stale(
        self,
        *,
        older_than: timedelta | None = None,
        action: str | None = None,
        limit: int = 500,
    ) -> SweepResult:
        """Settle reservations nobody will reconcile.

        A `kept` reservation older than `older_than` belongs to a call that
        ended with an unknown outcome: no `record` is coming. An `open` one may
        still be in flight, so it is swept only once it is older than the
        longest a provider call can take (`in_flight_ceiling`) as well - by
        then its process has died mid-call. Settling a live call's reservation
        would lose its real usage when its `record` later finds the row gone.

        `action="charge"` (the default) moves the worst case from reserved to
        spent: the call may have been billed, so the ledger fails closed and the
        nightly billing reconciliation corrects it. `action="release"` returns
        it, for an operator who has checked the provider console.

        Rows are taken with `SKIP LOCKED`, so two sweepers never settle the same
        reservation, and each is settled in the transaction that deletes it, so
        a concurrent `record` either settles it first (and the sweeper skips it)
        or finds it gone (and does nothing).
        """
        older_than = (
            older_than
            if older_than is not None
            else timedelta(minutes=self._settings.llm_stale_reservation_minutes)
        )
        action = action or self._settings.llm_stale_reservation_action
        if action not in ("charge", "release"):
            raise ValueError(f"unknown sweep action {action!r}")

        reservations = LLMBudgetReservation.__table__
        table = LLMBudgetLedger.__table__
        settled = 0
        amount = Decimal(0)
        open_older_than = max(older_than, self.in_flight_ceiling())
        # One short transaction per reservation: the sweep runs on the call
        # path, and a batch held in one transaction kept the deployment row
        # locked - blocking every reserve - for the whole batch.
        while settled < limit:
            with self.engine.begin() as connection:
                now = connection.execute(sa.select(sa.func.now())).scalar_one()
                row = connection.execute(
                    sa.select(
                        reservations.c.id,
                        reservations.c.scopes,
                        reservations.c.output_tokens,
                        reservations.c.cost_inr,
                    )
                    .where(
                        sa.or_(
                            sa.and_(
                                reservations.c.state == RESERVATION_KEPT,
                                reservations.c.created_at < now - older_than,
                            ),
                            reservations.c.created_at < now - open_older_than,
                        )
                    )
                    .order_by(reservations.c.created_at)
                    .limit(1)
                    .with_for_update(skip_locked=True)
                ).first()
                if row is None:
                    break
                scopes = sorted(str(scope) for scope in row.scopes)
                connection.execute(
                    sa.select(table.c.scope)
                    .where(table.c.scope.in_(scopes))
                    .order_by(table.c.scope)
                    .with_for_update()
                )
                values: dict[str, Any] = {
                    "output_tokens_reserved": sa.func.greatest(
                        table.c.output_tokens_reserved - row.output_tokens, 0
                    ),
                    "cost_inr_reserved": sa.func.greatest(
                        table.c.cost_inr_reserved - row.cost_inr, 0
                    ),
                }
                if action == "charge":
                    values["cost_inr"] = table.c.cost_inr + row.cost_inr
                    values["output_tokens"] = table.c.output_tokens + row.output_tokens
                connection.execute(
                    sa.update(table).where(table.c.scope.in_(scopes)).values(**values)
                )
                connection.execute(sa.delete(reservations).where(reservations.c.id == row.id))
            settled += 1
            amount += Decimal(row.cost_inr)
        if settled:
            logger.warning(
                "settled %d stale LLM budget reservation(s) by %s (%s)",
                settled,
                action,
                amount,
            )
        return SweepResult(settled=settled, cost_inr=amount, action=action)

    def in_flight_ceiling(self) -> timedelta:
        """The longest a provider call can still be running: every attempt
        timing out, plus a minute for backoff between them."""
        attempts = self._settings.llm_max_retries + 1
        return timedelta(seconds=self._settings.llm_timeout_seconds * attempts + 60)

    def recompute_reserved(self) -> int:
        """Set every ledger row's reserved totals from the reservation rows.

        For the one-off upgrade to the per-reservation table, whose claims taken
        earlier exist only as a total, and for an operator repairing drift. Run
        it with no calls in flight: a claim taken between the read and the write
        would be counted twice or not at all. Returns the rows changed.
        """
        reservations = LLMBudgetReservation.__table__
        table = LLMBudgetLedger.__table__
        held_tokens: dict[str, int] = {}
        held_cost: dict[str, Decimal] = {}
        changed = 0
        with self.engine.begin() as connection:
            scopes = [
                row.scope
                for row in connection.execute(
                    sa.select(table.c.scope).order_by(table.c.scope).with_for_update()
                )
            ]
            for row in connection.execute(
                sa.select(
                    reservations.c.scopes, reservations.c.output_tokens, reservations.c.cost_inr
                )
            ):
                for scope in row.scopes:
                    held_tokens[scope] = held_tokens.get(scope, 0) + row.output_tokens
                    held_cost[scope] = held_cost.get(scope, Decimal(0)) + Decimal(row.cost_inr)
            for scope in scopes:
                result = connection.execute(
                    sa.update(table)
                    .where(table.c.scope == scope)
                    .where(
                        sa.or_(
                            table.c.output_tokens_reserved != held_tokens.get(scope, 0),
                            table.c.cost_inr_reserved != held_cost.get(scope, Decimal(0)),
                        )
                    )
                    .values(
                        output_tokens_reserved=held_tokens.get(scope, 0),
                        cost_inr_reserved=held_cost.get(scope, Decimal(0)),
                    )
                )
                changed += result.rowcount or 0
        return changed

    def _maybe_sweep(self) -> None:
        """Run the sweeper from the call path, at most once per interval per process.

        So a deployment needs no scheduler for it; `python -m app.llm.sweep`
        does the same on demand. A failure here never blocks the call.
        """
        now = time.monotonic()
        if now - ProjectBudgetLedger._last_sweep < _SWEEP_INTERVAL_SECONDS:
            return
        ProjectBudgetLedger._last_sweep = now
        try:
            self.sweep_stale()
        except Exception:
            logger.warning("the stale-reservation sweep failed", exc_info=True)

    # --- reporting -----------------------------------------------------------------

    def totals(
        self,
        *,
        scope: str | None = None,
        max_cost_inr: Decimal | None | _FromContext = FROM_CONTEXT,
        max_calls: int | None | _FromContext = FROM_CONTEXT,
        level: str = DEPLOYMENT_LEVEL,
    ) -> LedgerTotals:
        """One scope's cumulative spend, for telemetry and for an operator.

        Defaults to the deployment scope and its ceilings, which is what every
        existing caller means. `scope` reads another row - a project's - and the
        ceiling arguments say which limits apply to it, because a project row's
        limits are different settings and may legitimately be absent.
        """
        scope = scope if scope is not None else self.scope
        ceiling = self.max_cost_inr if isinstance(max_cost_inr, _FromContext) else max_cost_inr
        call_ceiling = self.max_calls if isinstance(max_calls, _FromContext) else max_calls
        table = LLMBudgetLedger.__table__
        with self.engine.begin() as connection:
            row = connection.execute(
                sa.select(
                    table.c.calls_made,
                    table.c.input_tokens,
                    table.c.output_tokens,
                    table.c.thinking_tokens,
                    table.c.output_tokens_reserved,
                    table.c.cost_inr,
                    table.c.cost_inr_reserved,
                ).where(table.c.scope == scope)
            ).one_or_none()

        if row is None:
            calls = inputs = outputs = thinking = reserved = 0
            cost = cost_reserved = Decimal(0)
        else:
            calls, inputs, outputs, thinking, reserved, cost, cost_reserved = row

        pricing = self.pricing
        return LedgerTotals(
            scope=scope,
            calls_made=calls,
            input_tokens=inputs,
            output_tokens=outputs,
            thinking_tokens=thinking,
            output_tokens_reserved=reserved,
            cost_inr=Decimal(cost),
            cost_inr_reserved=Decimal(cost_reserved),
            max_calls=call_ceiling,
            # The token envelope is a deployment-level backstop only; a project
            # row has no equivalent setting, so it is reported as unbounded
            # rather than being given the deployment's number, which would read
            # as a per-project allowance it is not.
            max_output_tokens=(self.max_output_tokens if scope == self.scope else None),
            max_cost_inr=ceiling,
            currency=pricing.currency,
            priced=pricing.priced,
            level=level,
        )

    # --- internals -----------------------------------------------------------------

    def _ensure_row(self) -> None:
        """Create this scope's row if it does not exist, racing safely."""
        self._ensure_rows((self.scope,))

    def _ensure_rows(self, scopes: "Sequence[str] | Any") -> None:
        """Create each scope's row if it does not exist, racing safely.

        `ON CONFLICT DO NOTHING` so two workers starting at once cannot both
        insert, and neither fails. A project's row is created the first time that
        project makes a call, which is why per-project accounting needs no
        migration and no backfill: a project that never called has no row, and
        reads of a missing row are zero.
        """
        from sqlalchemy.dialects.postgresql import insert as pg_insert

        names = [str(scope) for scope in scopes]
        if not names:
            return
        table = LLMBudgetLedger.__table__
        with self.engine.begin() as connection:
            connection.execute(
                pg_insert(table)
                .values([{"scope": name} for name in names])
                .on_conflict_do_nothing(index_elements=[table.c.scope])
            )

    def _exceeded(
        self,
        claim: _ScopeLimits,
        row: Any,
        *,
        purpose: str | None,
        limit: str,
        allowed: Any,
        would_reach: Any,
        wanted_cost: Decimal,
    ) -> BudgetExceededError:
        """Say which level refused the call, under which ceiling, and by how much.

        Built from the row already read under the lock rather than from a second
        query, so the figures in the message are exactly the figures the decision
        was made on.

        `level` is the field that was missing: "the project LLM budget is
        exhausted" was reported identically whether one project had spent its
        share or the whole deployment had, and those call for opposite responses.
        """
        # The same vocabulary `totals().to_metrics()` reports, built from the row
        # that was read under the lock rather than from a second query - so the
        # figures in the refusal are exactly the figures it was decided on, and a
        # caller reading a refusal and a status payload sees one set of names.
        totals = LedgerTotals(
            scope=claim.scope,
            calls_made=row.calls_made,
            input_tokens=row.input_tokens,
            output_tokens=row.output_tokens,
            thinking_tokens=row.thinking_tokens,
            output_tokens_reserved=row.output_tokens_reserved,
            cost_inr=Decimal(row.cost_inr),
            cost_inr_reserved=Decimal(row.cost_inr_reserved),
            max_calls=claim.max_calls,
            max_output_tokens=claim.max_output_tokens,
            max_cost_inr=claim.max_cost_inr,
            currency=self.pricing.currency,
            priced=self.pricing.priced,
            level=claim.level,
        )
        remaining = totals.cost_remaining if claim.max_cost_inr is not None else Decimal(0)
        details = {
            **totals.to_metrics(),
            "stage": BUDGET_STAGE,
            "level": claim.level,
            "limit": limit,
            "limit_allowed": allowed,
            "limit_would_reach": would_reach,
            "refused_purpose": purpose,
            "refused_estimated_cost": float(wanted_cost),
            # What may safely be committed next, which is not the same number as
            # `cost_remaining`: it withholds the configured reserve, because the
            # ledger is this application's estimate and not the invoice.
            "cost_remaining_safe": float(
                max(remaining - self.safety_reserve_inr, Decimal(0))
                if claim.level == DEPLOYMENT_LEVEL
                else remaining
            ),
        }
        return BudgetExceededError(
            f"the {claim.level} LLM budget is exhausted ({limit})", details=details
        )

    def _exceeded_run(
        self,
        envelope: RunCostEnvelope,
        *,
        purpose: str | None,
        wanted_cost: Decimal,
        wanted_tokens: int,
    ) -> BudgetExceededError:
        """Refuse one call because *this run* has spent its own ceiling.

        A distinct level, and the one whose remedy is different from the others':
        the deployment still has budget, so the answer is to narrow the work or
        raise `LLM_MAX_COST_INR_PER_RUN` for it, not to top up the deployment.
        """
        details = {
            "stage": BUDGET_STAGE,
            "level": RUN_LEVEL,
            "limit": "cost_inr",
            "limit_allowed": float(envelope.max_cost_inr),
            "limit_would_reach": float(envelope.would_reach(wanted_cost)),
            "refused_purpose": purpose,
            "refused_estimated_cost": float(wanted_cost),
            "refused_max_output_tokens": wanted_tokens,
            **envelope.to_metrics(),
            "currency": self.pricing.currency,
            "cost_basis": ESTIMATED_COST_BASIS,
        }
        return BudgetExceededError(
            "this run reached its own LLM spend ceiling (cost_inr)", details=details
        )

    # --- what a plan would cost, before any of it is paid for -----------------------

    def totals_for(self, scope: str) -> LedgerTotals:
        """One named scope's totals, for a project row or another deployment."""
        return self.totals(scope=scope)

    def project_totals(self, project_id: uuid.UUID) -> LedgerTotals:
        """One project's cumulative spend, from its own ledger row."""
        return self.totals(
            scope=project_scope_for(self.scope, project_id),
            max_cost_inr=(
                Decimal(str(self._settings.llm_per_project_max_cost_inr))
                if self._settings.llm_per_project_max_cost_inr is not None
                else None
            ),
            max_calls=self._settings.llm_per_project_max_calls,
            level=PROJECT_LEVEL,
        )

    def safe_remaining_inr(self, *, project_id: uuid.UUID | None = None) -> Decimal:
        """The allowance that may safely be committed next, across all levels.

        The *smallest* of what each configured level has left, minus the reported
        safety reserve. "Safely" is doing real work in that sentence: the ledger
        is an estimate built from recorded tokens, a forensic audit of this
        deployment found calls that predate the ledger entirely, and the
        provider's invoice is the only authority - so this is a ceiling on what
        is known to be available, not a promise about the bill.
        """
        remaining = max(self.totals().cost_remaining - self.safety_reserve_inr, Decimal(0))
        if (
            project_id is not None
            and self._settings.llm_per_project_budget_enabled
            and self._settings.llm_per_project_max_cost_inr is not None
        ):
            remaining = min(remaining, self.project_totals(project_id).cost_remaining)
        return remaining

    def estimate_plan(
        self,
        planned: Sequence[PlannedCall],
        *,
        purpose: str,
        project_id: uuid.UUID | None | _FromContext = FROM_CONTEXT,
        run: RunCostEnvelope | None | _FromContext = FROM_CONTEXT,
    ) -> PlanEstimate:
        """Price a whole plan at its ceilings and say whether it fits.

        Read-only: nothing is claimed and nothing is written, so this is also the
        honest answer to "what would this cost?" with no call made.

        Priced at each call's *ceiling*, the same figure admission will use, so a
        plan this says fits cannot then be refused half way through for money -
        which is the failure it exists to prevent: a six-batch reconstruction
        paid for batch 1 and was refused at batch 2, leaving a half-built flow
        and no budget to finish it.
        """
        pricing = self.pricing
        by_purpose: dict[str, tuple[int, Decimal]] = {}
        total = Decimal(0)
        calls = 0
        for call in planned:
            each = pricing.worst_case_cost(
                estimated_input_tokens=call.estimated_input_tokens,
                max_output_tokens=call.max_output_tokens,
                modality=call.modality,
            )
            total += each * call.count
            calls += call.count
            seen_calls, seen_cost = by_purpose.get(call.purpose, (0, Decimal(0)))
            by_purpose[call.purpose] = (
                seen_calls + call.count,
                seen_cost + each * call.count,
            )

        resolved_project, envelope = self._resolve(project_id, run)
        remaining = (
            self.safe_remaining_inr(project_id=resolved_project) if self.enabled else Decimal(total)
        )
        binding = DEPLOYMENT_LEVEL if self.enabled else None
        if (
            resolved_project is not None
            and self._settings.llm_per_project_budget_enabled
            and self._settings.llm_per_project_max_cost_inr is not None
            and self.enabled
        ):
            project_remaining = self.project_totals(resolved_project).cost_remaining
            if project_remaining <= remaining:
                remaining, binding = project_remaining, PROJECT_LEVEL
        if envelope is not None and envelope.remaining_inr < remaining:
            remaining, binding = envelope.remaining_inr, RUN_LEVEL

        return PlanEstimate(
            purpose=purpose,
            calls=calls,
            worst_case_cost_inr=total,
            remaining_inr=remaining,
            binding_level=binding,
            fits=not self.enabled or total <= remaining,
            per_purpose=tuple(
                (name, count, float(cost)) for name, (count, cost) in sorted(by_purpose.items())
            ),
            currency=pricing.currency,
        )

    def check_plan(
        self,
        planned: Sequence[PlannedCall],
        *,
        purpose: str,
        project_id: uuid.UUID | None | _FromContext = FROM_CONTEXT,
        run: RunCostEnvelope | None | _FromContext = FROM_CONTEXT,
    ) -> PlanEstimate:
        """`estimate_plan`, raising when the plan does not fit.

        Off by `llm_preflight_enabled`, in which case the estimate is still
        computed and returned for the record but never refuses - call-by-call
        admission is then the only guard, exactly as before this existed.
        """
        estimate = self.estimate_plan(planned, purpose=purpose, project_id=project_id, run=run)
        if estimate.fits or not self.enforced or not self._settings.llm_preflight_enabled:
            return estimate
        raise BudgetExceededError(
            "the remaining LLM budget cannot cover this run's whole plan",
            details={
                **estimate.to_metrics(),
                "stage": PREFLIGHT_STAGE,
                "level": estimate.binding_level,
                "cost_basis": ESTIMATED_COST_BASIS,
                "nothing_was_spent": True,
            },
        )


def get_project_ledger(settings: Settings | None = None) -> ProjectBudgetLedger:
    """The ledger every caller should use.

    A plain constructor call rather than a cached singleton: the object holds no
    state of its own — the state is the row — so a fresh instance is correct and
    makes the engine injectable in tests.
    """
    return ProjectBudgetLedger(settings=settings)
