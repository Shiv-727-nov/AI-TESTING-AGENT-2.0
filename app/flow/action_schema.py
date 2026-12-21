"""Choosing a stage-1b action response schema the provider will accept.

**The problem, measured.** `app.flow.staged.build_screen_actions_model`
enumerates one screen's declared element ids so that an action cannot name a
control the screen does not have. That is correct, it is free, and it is the
only thing in the stage that scales with the *application*: the enum is as long
as the screen is wide.

On 2026-10-30 a YouTube Music capture (project `a2a51f36`, processing run
`e9a9ca5d`) reconstructed seven stage-1 batches and two stage-1b screens, then
stopped. The third stage-1b request was for the `watch` screen, which stage 1
declared 222 elements on, and Vertex refused it with HTTP 400
`INVALID_ARGUMENT` — "Request contains an invalid argument". The run had no
terminal state to record and the project never got a flow, which is the whole
of the reported `502` and the `404` after it.

What makes this a *measurable* fault rather than a mystery is that the same run
contains the control: three requests to one model, on one endpoint, at one
ceiling, with one thinking setting, carrying one schema shape, differing in
nothing but that number.

| screen   | element ids | schema bytes | fingerprint    | provider |
|----------|-------------|--------------|----------------|----------|
| `search` | 73          | 2,682        | `e652a99aea2a` | accepted |
| `home`   | 125         | 3,684        | `8a00111d4baf` | accepted |
| `watch`  | 222         | 5,225        | `0c4db506083e` | refused (400) |

At 5,225 bytes, 3 `anyOf`, 2 `enum` keywords and depth 8, the refused request
was inside every aggregate bound `app.llm.request_guard.SchemaBudget` carried.
The one extreme dimension was the size of a single enumeration, which
`profile_response_schema` has always measured and `check_request` did not
check. It does now, against `SchemaBudget.max_enum_values`.

**What this module does.** Exactly what `app.flow.navigation_schema` does one
stage later, for the same class of fault: it builds both candidate schemas,
profiles the reduced form each would post, prefers the enumerated one whenever
it measures inside what the provider has been observed to accept, and keeps the
other built so a refusal costs no extra measurement. The default is unchanged
and the preference is unchanged — a screen narrow enough to enumerate is
enumerated, exactly as before.

**No output is reduced to fit.** Every element stays in the prompt and every
element stays legal; the compact schema drops the *enum*, not the elements.
Narrowing a wide screen's element list to fit a request would make that screen
unreconstructable, which is the failure this exists to prevent rather than to
reproduce. The closed set is still closed — see
`build_compact_screen_actions_model`, which enforces it on the parsed response
and hands a violation to the stage's own bounded repair.

**Deliberate duplication, recorded as debt.** The plan/measure/fallback shape
here is `app.flow.navigation_schema`'s, written out a second time rather than
extracted into a shared generic. Extracting it would mean editing the
navigation path while fixing the action path, and the two pipelines are
required to be independently safe. Generalizing both onto one
`SchemaStrategyPlan` is worth doing on its own, separately, with the navigation
tests as the guard.

Pure. No database, no provider call, no network.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, TypeVar

from pydantic import BaseModel

from app.core.errors import LLMError
from app.flow.staged import (
    build_compact_screen_actions_model,
    build_screen_actions_model,
)
from app.llm.gemini import gemini_response_schema
from app.llm.request_guard import (
    Finding,
    SchemaBudget,
    SchemaProfile,
    profile_response_schema,
    schema_budget_for,
)

__all__ = [
    "PROFILE_DETAIL_KEY",
    "STRATEGY_DETAIL_KEY",
    "ActionSchemaChoice",
    "ActionSchemaPlan",
    "ActionStrategy",
    "plan_screen_actions_schema",
    "run_with_action_schema_fallback",
]

T = TypeVar("T")

#: Stamped onto a failing stage-1b call's `details` so the strategy that was
#: actually sent survives into the sanitized diagnostic and the capture file.
#: Distinct keys from the navigation pair, so a run that fell back at both
#: stages reports both rather than one overwriting the other.
STRATEGY_DETAIL_KEY = "action_schema_strategy"
PROFILE_DETAIL_KEY = "action_schema_profile"


class ActionStrategy(StrEnum):
    """Which stage-1b response schema was selected.

    Reported rather than inferred: both produce the same output contract, so
    nothing downstream can tell them apart from the response alone, and "which
    schema did that run send?" is the first question a 400 raises.
    """

    #: `build_screen_actions_model` — `element_id` is an enumeration of this
    #: screen's declared elements. The default, and the only one that refuses an
    #: undeclared element at decode time.
    ENUMERATED = "enumerated"

    #: `build_compact_screen_actions_model` — `element_id` is an `Identifier`
    #: and membership is validated after parsing. Request size is constant in
    #: the screen's width.
    COMPACT = "compact"


@dataclass(frozen=True)
class ActionSchemaChoice:
    """One candidate schema, built and measured."""

    strategy: ActionStrategy
    model: type[BaseModel]
    profile: SchemaProfile
    findings: tuple[Finding, ...] = ()

    @property
    def within_budget(self) -> bool:
        """Whether nothing about this schema measures past an observed bound."""
        return not self.findings

    def to_metrics(self) -> dict[str, Any]:
        """Flat and JSON-safe, for telemetry and sanitized diagnostics."""
        return {
            "strategy": str(self.strategy),
            "within_observed_budget": self.within_budget,
            "exceeded": [finding.code for finding in self.findings],
            **self.profile.to_metrics(),
        }


@dataclass(frozen=True)
class ActionSchemaPlan:
    """The schema to send for one screen, and the one to fall back to.

    Two candidates rather than one, because the selection is made from
    *observations* and an observation can be wrong in either direction. A
    measured-safe enumerated schema that is refused anyway — a different model,
    a tighter limit than this deployment has seen — has its alternative already
    built.
    """

    primary: ActionSchemaChoice
    fallback: ActionSchemaChoice | None
    reason: str
    element_count: int = 0
    model_name: str | None = None
    budget_notes: tuple[str, ...] = ()
    #: Set once a fallback has been used, so recovery cannot loop.
    attempts: int = field(default=1)

    def to_metrics(self) -> dict[str, Any]:
        return {
            "selected": str(self.primary.strategy),
            "reason": self.reason,
            "model": self.model_name,
            "element_count": self.element_count,
            "primary": self.primary.to_metrics(),
            "fallback": self.fallback.to_metrics() if self.fallback else None,
            "budget_basis": list(self.budget_notes),
        }

    def fallback_for(self, exc: BaseException) -> ActionSchemaChoice | None:
        """The alternative worth sending after `exc`, or `None`.

        The same four conditions `app.flow.navigation_schema` applies, for the
        same reasons — a fallback that differs from what was sent, a provider
        *request* rejection as `app.diagnostics.diagnose` classifies it, one
        that is neither retryable nor repairable, and no named request field
        other than the response schema.
        """
        from app.diagnostics import FailureKind, diagnose

        if self.fallback is None or self.fallback.strategy is self.primary.strategy:
            return None

        diagnostic = diagnose(exc)
        if diagnostic.kind is not FailureKind.INVALID_REQUEST:
            return None
        if diagnostic.retryable or diagnostic.repairable:
            return None

        violations = diagnostic.evidence.get("field_violations") or []
        named_fields = [str(item.get("field", "")) for item in violations if isinstance(item, dict)]
        if named_fields and not any("schema" in name for name in named_fields):
            # The provider was specific and it was not about the schema.
            return None
        return self.fallback


def _measure(
    model: type[BaseModel],
    strategy: ActionStrategy,
    *,
    budget: SchemaBudget,
    model_name: str | None,
) -> ActionSchemaChoice:
    """Build the reduced schema, measure it, and collect any budget findings.

    Measured through `gemini_response_schema` — the reduction that is actually
    posted — so the numbers describe the request rather than the Pydantic model.
    """
    from app.llm.request_guard import check_request

    reduced = gemini_response_schema(model)
    check = check_request(model=model_name, response_schema=reduced, budget=budget)
    profile = check.schema_profile or profile_response_schema(reduced)
    schema_findings = tuple(
        finding for finding in check.findings if finding.code.startswith("schema_")
    )
    return ActionSchemaChoice(
        strategy=strategy, model=model, profile=profile, findings=schema_findings
    )


def plan_screen_actions_schema(
    element_ids: Sequence[str] = (),
    *,
    model_name: str | None = None,
    budget: SchemaBudget | None = None,
    force: ActionStrategy | None = None,
) -> ActionSchemaPlan:
    """Pick a stage-1b schema for one screen by measuring both candidates.

    **Measurement, not an element count.** A count is almost the right proxy
    here and still not it: what the provider sees is the serialized schema, and
    the element ids a capture produces vary in length, so 150 short ids and 150
    long ones are different requests. Both candidates are therefore built and
    profiled on every dimension `SchemaProfile` tracks, and the enumerated
    schema is preferred whenever it measures inside the observed-safe budget —
    which keeps the stronger decode-time guarantee for every screen that can
    afford it, and that is nearly all of them.

    `force` exists for an operator or a test that needs one strategy
    deliberately. It still measures and still reports, so forcing never hides
    what it costs.

    `budget` defaults to `schema_budget_for(model_name)`, so a model with its
    own recorded observations gets them and an unknown model gets the generic
    ones.
    """
    budget = budget or schema_budget_for(model_name)
    ids = tuple(element_ids)

    enumerated = _measure(
        build_screen_actions_model(ids),
        ActionStrategy.ENUMERATED,
        budget=budget,
        model_name=model_name,
    )
    compact = _measure(
        build_compact_screen_actions_model(ids),
        ActionStrategy.COMPACT,
        budget=budget,
        model_name=model_name,
    )

    def plan(
        primary: ActionSchemaChoice, fallback: ActionSchemaChoice | None, reason: str
    ) -> ActionSchemaPlan:
        return ActionSchemaPlan(
            primary=primary,
            fallback=fallback,
            reason=reason,
            element_count=len(ids),
            model_name=model_name,
            budget_notes=budget.notes,
        )

    if force is ActionStrategy.ENUMERATED:
        return plan(enumerated, compact, "enumerated was requested explicitly")
    if force is ActionStrategy.COMPACT:
        return plan(compact, None, "compact was requested explicitly")

    if enumerated.within_budget:
        return plan(
            enumerated,
            compact,
            f"the enumerated schema measures within the observed-safe budget "
            f"({len(ids)} element ids, {enumerated.profile.byte_size} bytes)",
        )

    exceeded = ", ".join(finding.code for finding in enumerated.findings)
    if compact.within_budget:
        return plan(
            compact,
            enumerated,
            f"the enumerated schema measures past an observed-safe bound "
            f"({exceeded}) at {len(ids)} element ids; the compact schema does not",
        )
    # Neither measures safe. The compact one is still the smaller request and
    # still carries the same guarantee, so it is what gets sent — but the
    # enumerated alternative is kept, because a budget past which *both*
    # candidates measure is a budget this screen has no safe option under and
    # the observation may simply not apply to this model.
    return plan(
        compact,
        enumerated,
        f"neither schema measures within the observed-safe budget at "
        f"{len(ids)} element ids ({exceeded}); the compact one is the smaller request",
    )


def run_with_action_schema_fallback(
    plan: ActionSchemaPlan,
    call: Callable[[type[BaseModel]], T],
    *,
    on_attempt: Callable[[ActionSchemaChoice, ActionSchemaPlan], None] | None = None,
) -> T:
    """Run `call` with the planned schema, falling back once if it is refused.

    The bound is structural, not a counter: `fallback_for` only ever returns a
    strategy different from the one already sent, and the second attempt is made
    with `fallback=None`, so there is no third. An unchanged rejected request is
    never resent.

    Anything that is not a schema-shaped provider rejection propagates
    untouched — a rate limit, a truncation, bad output, a budget refusal. Those
    have their own handling and swapping the schema would address none of them.
    """
    if on_attempt is not None:
        on_attempt(plan.primary, plan)
    try:
        return call(plan.primary.model)
    except LLMError as exc:
        alternative = plan.fallback_for(exc)
        if alternative is None:
            _stamp(exc, plan.primary, plan)
            raise
    # Outside the `except` block so the retry's own failure is not chained to
    # the first one: the second rejection is the one worth reading.
    retry = ActionSchemaPlan(
        primary=alternative,
        fallback=None,
        reason=(
            f"{plan.reason}; retried after the provider refused the {plan.primary.strategy} schema"
        ),
        element_count=plan.element_count,
        model_name=plan.model_name,
        budget_notes=plan.budget_notes,
        attempts=plan.attempts + 1,
    )
    if on_attempt is not None:
        on_attempt(alternative, retry)
    try:
        return call(alternative.model)
    except LLMError as exc:
        _stamp(exc, alternative, retry)
        raise


def _stamp(exc: LLMError, choice: ActionSchemaChoice, plan: ActionSchemaPlan) -> None:
    """Record which schema was sent, on the error that is about to propagate.

    Only ever adds; an existing key is left alone, because a caller that
    already said something about the strategy knows more than this does.
    """
    exc.details.setdefault(STRATEGY_DETAIL_KEY, str(choice.strategy))
    # The chosen candidate's own flat metrics, not `plan.to_metrics()`: the
    # sanitizer in `app.diagnostics` passes one level of scalars and stringifies
    # anything deeper, so a nested payload would arrive mangled.
    exc.details.setdefault(PROFILE_DETAIL_KEY, {**choice.to_metrics(), "reason": plan.reason})
