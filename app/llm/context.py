"""Which project and which run the call being made belongs to.

The budget has three levels - deployment, project, run - but the place it is
enforced is the provider seam, and the seam knows none of them. `app.llm.factory`
wraps every provider in `BudgetedProvider` precisely so a caller cannot forget
the guard, which means the guard cannot take the project id as an argument: there
is no argument to take it on, and adding one to `generate_structured` would make
every caller responsible for passing it - the opt-in design the seam exists to
replace.

So the two facts travel out of band, set once per run by the service that opened
it and read at the seam:

    FlowReconstructionService.reconstruct ─┐
    TestGenerationService.generate        ─┼─> budget_context(...) ─> ContextVar
    GeminiTranscriber.transcribe          ─┘                              │
                                                                          v
                                            BudgetedProvider / the ledger reserve

**A `ContextVar`, not a module global.** FastAPI runs sync endpoints in a
threadpool and anyio copies the context into the worker, so each request sees its
own value and two concurrent reconstructions cannot read each other's run
envelope. A module global would leak one run's ceiling into the next.

**Absent context is not an error.** A direct `ledger.reserve` in a test, or a
caller added before it learned to open a context, gets `None` and is bounded by
the deployment ceiling exactly as it is today. The per-project and per-run levels
are additive: they tighten, never loosen.

Pure: no database, no provider, no network.
"""

import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from app.config import Settings

__all__ = [
    "BudgetContext",
    "RunCostEnvelope",
    "budget_context",
    "current_budget_context",
    "current_run_envelope",
]


@dataclass
class RunCostEnvelope:
    """One run's money ceiling, held in memory for the life of the run.

    The level that did not exist. `app.flow.budget.RunBudget` bounds a run's
    *calls* and *output tokens*, which is not the same promise as bounding its
    money: thirty admitted calls inside the call ceiling can still cost more than
    the whole deployment has left. This holds the rupee figure, reserved before
    each call at the ceiling that call may reach and reconciled against real
    usage afterwards - the same discipline the durable ledger uses, for the same
    reason.

    Deliberately **not** persisted. A run is one request; a row per run would
    grow without bound and tell us nothing the processing run does not already
    record. What stops many cheap runs from adding up is the cumulative ledger,
    not this.

    Thread-safe, because a single reconstruction may fan out and because the cost
    of a lock here is nothing next to a provider call.
    """

    max_cost_inr: Decimal
    run_id: str | None = None
    project_id: uuid.UUID | None = None
    spent_inr: Decimal = Decimal(0)
    reserved_inr: Decimal = Decimal(0)
    calls_admitted: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def committed_inr(self) -> Decimal:
        """Spend plus the worst case held by calls still in flight."""
        return self.spent_inr + self.reserved_inr

    @property
    def remaining_inr(self) -> Decimal:
        return max(self.max_cost_inr - self.committed_inr, Decimal(0))

    def would_reach(self, cost: Decimal) -> Decimal:
        return self.committed_inr + cost

    def claim(self, cost: Decimal, *, enforce: bool = True) -> bool:
        """Hold `cost` against this run, or report that it does not fit.

        Returns False without claiming anything when admitting the call would
        cross the ceiling, so the caller can refuse before the provider is
        touched. Checked under the lock together with the claim, so two threads
        cannot both take the last of the allowance.

        `enforce=False` is the un-enforced mode (`LLM_BUDGET_ENFORCED` off): the
        claim is still recorded, so this run's spend is still measured and
        reported, but the ceiling cannot refuse. Accounting without enforcement
        is the whole distinction - turning the measurement off to stop being
        blocked would be the worst of both.
        """
        with self._lock:
            if enforce and self.spent_inr + self.reserved_inr + cost > self.max_cost_inr:
                return False
            self.reserved_inr += cost
            self.calls_admitted += 1
            return True

    def reconcile(self, *, reserved: Decimal, actual: Decimal | None) -> None:
        """Replace one call's reservation with what it actually cost.

        `actual` of `None` is an unknown outcome - a timeout, a dropped
        connection - and keeps the reservation, which is the same conservative
        reading the durable ledger applies: nothing says the call was not billed.
        """
        with self._lock:
            if actual is None:
                return
            self.reserved_inr = max(self.reserved_inr - reserved, Decimal(0))
            self.spent_inr += actual

    def release(self, reserved: Decimal) -> None:
        """Give back a reservation for a call the provider did not bill."""
        with self._lock:
            self.reserved_inr = max(self.reserved_inr - reserved, Decimal(0))

    def to_metrics(self) -> dict[str, Any]:
        """This run's money, in the same vocabulary as the ledger's totals."""
        return {
            "run_id": self.run_id,
            "calls_admitted": self.calls_admitted,
            "cost": float(self.spent_inr),
            "cost_reserved": float(self.reserved_inr),
            "cost_allowed": float(self.max_cost_inr),
            "cost_remaining": float(self.remaining_inr),
        }


@dataclass(frozen=True)
class BudgetContext:
    """What the seam needs to know about the work in progress."""

    #: Whose cumulative project ledger this call draws on. `None` means the
    #: deployment ledger only, which is the pre-existing behaviour.
    project_id: uuid.UUID | None = None
    #: This run's money ceiling, or `None` for no per-run ceiling.
    run: RunCostEnvelope | None = None
    #: What opened the context - "flow_reconstruction", "test_generation",
    #: "audio_transcription" - for the refusal message and the logs.
    stage: str | None = None


_CURRENT: ContextVar[BudgetContext | None] = ContextVar("llm_budget_context", default=None)


def current_budget_context() -> BudgetContext | None:
    """The context the call being made belongs to, or `None` outside a run."""
    return _CURRENT.get()


def current_run_envelope() -> RunCostEnvelope | None:
    context = _CURRENT.get()
    return context.run if context is not None else None


@contextmanager
def budget_context(
    *,
    settings: Settings,
    project_id: uuid.UUID | None = None,
    run_id: Any = None,
    stage: str | None = None,
    max_cost_inr: Decimal | float | None = None,
) -> Iterator[BudgetContext]:
    """Attribute every provider call made inside the block to one run.

    The run envelope is built from `llm_max_cost_inr_per_run` unless the caller
    names its own ceiling, and the token is reset on the way out even when the
    body raises - a run that failed must not leave its ceiling behind for the
    next one.

    Nesting is allowed and the inner context wins, which is what makes a
    transcription performed inside a reconstruction draw on the reconstruction's
    run envelope if it opens none of its own.
    """
    ceiling = (
        Decimal(str(max_cost_inr))
        if max_cost_inr is not None
        else Decimal(str(settings.llm_max_cost_inr_per_run))
    )
    context = BudgetContext(
        project_id=project_id,
        run=RunCostEnvelope(
            max_cost_inr=ceiling,
            run_id=str(run_id) if run_id is not None else None,
            project_id=project_id,
        ),
        stage=stage,
    )
    token = _CURRENT.set(context)
    try:
        yield context
    finally:
        _CURRENT.reset(token)
