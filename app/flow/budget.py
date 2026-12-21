"""The hard spend ceiling on one reconstruction (M3).

A single `POST /process` could previously make an unbounded number of provider
calls. The transcript path chunks its input, so the call count grows with the
transcript — six chunks for 150 segments, and nothing in the code caps the
number of chunks — and each chunk may add a second look and a repair, with a
synthesis and a coverage repair on top. `flow_max_segments` is enforced on the
staged and single-pass paths only, so the transcript path had no limit at all.
A long upload therefore turned one request into as much spend as it liked.

This module is that limit, and it is deliberately *pre-flight*: `reserve` is
called immediately **before** each provider call and raises instead of
permitting it. Checking afterwards would report the overspend once the money
was already gone, which is exactly the property a provider-side billing alert
has and the reason it cannot be the only safeguard.

Two ceilings, both counting every call the run makes — first attempts, repairs,
second looks, synthesis and coverage repair alike:

* **calls** — `flow_max_provider_calls_per_run`, *plus* whatever the run has
  declared through `RunBudget.admit_plan`. The setting bounds the calls a run
  makes beyond its plan; the plan itself is derived from the input before any
  call and is never refused. Conflating the two is what stopped a fifteen-chunk
  transcript at its synthesis call with thirty successful calls behind it.
* **output-token exposure** — `flow_max_output_tokens_per_run`, charged at the
  *ceiling* a call is allowed to reach rather than what it turns out to use.
  Reserving the worst case is what makes the guard preventive: a call is
  refused when it *could* exceed the budget, not when it has.

Spend is then reconciled against reality: `record` replaces a call's reserved
worst case with its actual usage, so the remaining budget reflects what was
really consumed and a run of cheap calls is not punished for a pessimistic
reservation.

**This layer reports cost; it does not enforce it.** The money ceiling is the
project's, in `app.llm.ledger`, because ₹500 is a project total and not a
per-run allowance. `estimated_cost` here prices *this run* through the same
`app.llm.pricing` rates, so a run's own spend and the project total are quoted
in the same units and cannot drift apart.

Pure: no database, no provider, no network, no clock.
"""

from dataclasses import dataclass, field
from typing import Any

from app.config import Settings
from app.core.errors import BudgetExceededError
from app.llm.pricing import Pricing

#: `details["stage"]` on the error, so an aborted run is distinguishable from a
#: model-output failure at a glance in `processing_runs.error_details`.
BUDGET_STAGE = "run_budget"


@dataclass
class _Spent:
    """What one run has actually consumed, as reported by completed calls."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0


@dataclass
class RunBudget:
    """The per-run ceiling, consulted before every provider call.

    One instance per reconstruction, created by the service. Not thread-safe
    and not shared between runs: a budget that outlived its run would silently
    starve the next one.
    """

    max_calls: int
    max_output_tokens: int
    #: Whether the **output-token** ceiling may refuse a call.
    #:
    #: A *usage* ceiling, and a deployment that has turned enforcement off
    #: means it when it says so - a half-generated suite refused at its second
    #: call is the failure that costs the most, because the first call is
    #: already paid for.
    #:
    #: Defaults to true so a hand-built budget behaves exactly as it did;
    #: `from_settings` and the test-generation service pass
    #: `llm_budget_enforced`, which is the one place the deployment states its
    #: policy.
    enforce_output_tokens: bool = True
    #: Whether the **total call count** may refuse a call.
    #:
    #: **This was documented as a loop guard and it is not one.** A 15-chunk
    #: transcript made 15 extractions and 15 second looks, every one of them
    #: succeeding, and was then refused at its synthesis call by a ceiling of
    #: 30. Nothing had looped and nothing had failed: the run was stopped in
    #: the middle of the work it had correctly planned, one call short of the
    #: stage that would have produced the flow, with all thirty calls paid for.
    #:
    #: The two things that ceiling was conflating are counted in different
    #: places, and only one of them is a loop:
    #:
    #: * **planned units** - chunks, batches, screens, stages. A finite list
    #:   built before any call, from the source. Growing it is how a longer
    #:   input is processed, not a symptom.
    #: * **retries of one failed request** - bounded where they are issued, by
    #:   a `range` with no break-out: `flow_repair_attempts` per stage,
    #:   `MAX_REPAIR_ATTEMPTS` in test generation,
    #:   `testgen_max_gap_fill_passes` for a coverage pass. Those are the loop
    #:   guards, they are unaffected by this flag, and
    #:   `tests/test_config.py` pins that no `while True` exists in the
    #:   repair path.
    #:
    #: So this follows the deployment's stated spending policy like every other
    #: ceiling. Unenforced means the count is still taken and still reported -
    #: `calls_made` and `to_metrics` are unchanged - and no call is refused for
    #: being the thirty-first.
    enforce_calls: bool = True
    #: Set from configuration so this run's spend is priced by the same rates the
    #: project ledger enforces against. `None` only in a hand-built instance.
    pricing: Pricing | None = None

    #: Calls each stage has declared as work it has already planned, keyed by
    #: stage so a re-declaration (a resumed run re-planning the same chunks)
    #: replaces rather than accumulates. See `admit_plan`.
    _planned: dict[str, int] = field(default_factory=dict, init=False)

    _spent: _Spent = field(default_factory=_Spent, init=False)
    #: Output tokens reserved by calls that have not reported usage yet. A call
    #: that fails before any usage is known keeps its reservation, which is the
    #: conservative reading: it may well have been billed.
    _reserved_output: int = 0

    @classmethod
    def from_settings(cls, settings: Settings, *, transcript: bool = False) -> "RunBudget":
        """The ceiling pair for the strategy this run will use.

        Two pairs, because the two pipelines have genuinely different shapes.
        The transcript path's call count grows with the transcript's length and
        is the one this guard exists to bound. The walkthrough/staged path makes
        one stage-1b call *per screen* by design, so a large capture
        legitimately makes dozens of calls; applying the transcript ceiling to
        it would reject work that already succeeds. Its pair is therefore a
        runaway stop set above its observed worst case, not a tuned budget —
        that pipeline is working and is deliberately left alone.
        """
        if transcript:
            max_calls = settings.flow_max_provider_calls_per_run
            max_output = settings.flow_max_output_tokens_per_run
        else:
            max_calls = settings.flow_max_walkthrough_provider_calls_per_run
            max_output = settings.flow_max_walkthrough_output_tokens_per_run
        return cls(
            max_calls=max_calls,
            max_output_tokens=max_output,
            pricing=Pricing.from_settings(settings),
            enforce_output_tokens=settings.llm_budget_enforced,
            enforce_calls=settings.llm_budget_enforced,
        )

    # --- the guard ---------------------------------------------------------------

    @property
    def calls_made(self) -> int:
        return self._spent.calls

    @property
    def output_committed(self) -> int:
        """Output tokens either already spent or reserved for a call in flight."""
        return self._spent.output_tokens + self._reserved_output

    @property
    def planned_calls(self) -> int:
        """Calls covered by a plan computed from the source before any call."""
        return sum(self._planned.values())

    @property
    def call_ceiling(self) -> int:
        """The count this run may actually reach: the setting plus its plan.

        `max_calls` keeps its original meaning - the allowance for calls a run
        makes *beyond* what it planned - and the declared plan is added on top,
        because planning fifteen chunks is how a fifteen-chunk transcript is
        processed, not a symptom of anything. Nothing here is invented: every
        term comes from `admit_plan`, which is handed a count derived from the
        input.

        With no plan declared this is `max_calls` exactly, so a hand-built
        budget and every path that has not been taught to declare behave as
        they always did.
        """
        return self.max_calls + self.planned_calls

    def admit_plan(self, calls: int, *, stage: str) -> None:
        """Declare work this run has planned, so the ceiling cannot refuse it.

        Called after a stage has planned its units and **before** its first
        call, with a count derived from the source: one call per chunk, per
        batch, per screen. The ceiling widens by that much, which is what
        separates the two things it was conflating - a long input legitimately
        makes many calls, while a failed request still gets only the retries
        its own bounded loop allows.

        Idempotent per stage: re-declaring the same stage replaces its figure
        instead of adding to it, so a resumed run that re-plans the chunks it
        already finished does not inflate its own ceiling on every attempt.
        """
        if calls <= 0:
            return
        self._planned[stage] = max(self._planned.get(stage, 0), calls)

    @property
    def calls_remaining(self) -> int:
        return max(self.call_ceiling - self._spent.calls, 0)

    @property
    def output_tokens_remaining(self) -> int:
        return max(self.max_output_tokens - self.output_committed, 0)

    def reserve(self, *, purpose: str, max_output_tokens: int) -> None:
        """Admit one provider call, or refuse the run.

        Called before the provider, so a refusal costs nothing. `max_output_tokens`
        is the ceiling that call would be allowed to reach; it is charged against
        the budget up front and reconciled by `record`.

        Raises `BudgetExceededError`, which is deliberately **not** repairable:
        re-asking is another call, and another call is the thing being refused.
        """
        if self.enforce_calls and self._spent.calls >= self.call_ceiling:
            raise self._exceeded(
                "the run reached its provider-call budget",
                purpose=purpose,
                limit="calls",
                allowed=self.call_ceiling,
                would_reach=self._spent.calls + 1,
            )

        would_reach = self.output_committed + max_output_tokens
        if self.enforce_output_tokens and would_reach > self.max_output_tokens:
            raise self._exceeded(
                "the run reached its output-token budget",
                purpose=purpose,
                limit="output_tokens",
                allowed=self.max_output_tokens,
                would_reach=would_reach,
            )

        self._spent.calls += 1
        self._reserved_output += max_output_tokens

    def record(
        self,
        *,
        reserved: int,
        input_tokens: int = 0,
        output_tokens: int = 0,
        thinking_tokens: int = 0,
    ) -> None:
        """Replace one call's reservation with what it actually used.

        `reserved` is the value passed to `reserve` for the same call, released
        here so the worst case does not accumulate. Called for a *failed* call
        too whenever the provider reported usage: a response that arrived and
        was then rejected was still generated and still billed.
        """
        self._reserved_output = max(self._reserved_output - reserved, 0)
        self._spent.input_tokens += input_tokens
        self._spent.output_tokens += output_tokens
        self._spent.thinking_tokens += thinking_tokens

    # --- reporting ---------------------------------------------------------------

    @property
    def currency(self) -> str:
        return self.pricing.currency if self.pricing else "INR"

    @property
    def estimated_cost(self) -> float | None:
        """What this run has spent, priced by the project's own rates.

        `None` only when no pricing was supplied at all, which a hand-built
        instance can do; `from_settings` always supplies it. Output includes
        thinking tokens, because that is how the output rate is charged.
        """
        if self.pricing is None:
            return None
        return float(
            self.pricing.actual_cost(
                input_tokens=self._spent.input_tokens,
                output_tokens=self._spent.output_tokens,
            )
        )

    def to_metrics(self) -> dict[str, Any]:
        """Telemetry for `processing_runs.input_summary`.

        Everything needed to answer "what did this run cost and how much budget
        is left?" without a provider console: calls made and allowed, input,
        output and thinking tokens, the estimated cost when prices are known,
        and both remaining headrooms.
        """
        return {
            "calls_made": self._spent.calls,
            "calls_allowed": self.call_ceiling,
            "calls_remaining": self.calls_remaining,
            # Both terms of `call_ceiling`, so a reader can tell a run that was
            # given room for its plan from one that simply has a high setting.
            "calls_configured": self.max_calls,
            "calls_planned": self.planned_calls,
            "calls_enforced": self.enforce_calls,
            "input_tokens": self._spent.input_tokens,
            "output_tokens": self._spent.output_tokens,
            "thinking_tokens": self._spent.thinking_tokens,
            "thinking_share_of_output": (
                round(self._spent.thinking_tokens / self._spent.output_tokens, 4)
                if self._spent.output_tokens
                else 0.0
            ),
            "output_tokens_allowed": self.max_output_tokens,
            "output_tokens_remaining": self.output_tokens_remaining,
            "estimated_cost": self.estimated_cost,
            "estimated_cost_currency": self.currency,
            "pricing_configured": self.estimated_cost is not None,
        }

    def _exceeded(
        self,
        message: str,
        *,
        purpose: str,
        limit: str,
        allowed: int,
        would_reach: int,
    ) -> BudgetExceededError:
        details = {
            **self.to_metrics(),
            "stage": BUDGET_STAGE,
            "limit": limit,
            "limit_allowed": allowed,
            "limit_would_reach": would_reach,
            "refused_purpose": purpose,
        }
        return BudgetExceededError(message, details=details)
