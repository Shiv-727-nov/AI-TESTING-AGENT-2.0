"""Choosing a navigation response schema the provider will accept.

**The problem.** `app.flow.staged.build_scoped_navigation_model` expresses a
real invariant — an edge may only cite an action its *own* from-screen declared
— as a JSON Schema `oneOf` with one variant per screen. That is correct and it
does not scale: structure grows with the flow's width, and on 2026-10-24 a
CampusOne document reconstruction with 21 declared screens produced a 28,594
byte / 44-branch schema that Vertex refused with HTTP 400. The same builder, the
same prompt version and the same ceiling had been accepted the day before at 9
screens (10,775 bytes / 20 branches).

**Why a compact schema loses nothing.** The scoped schema's guarantee is about
*when* a bad reference is caught, not *whether*:

* `Flow._check_references` already rejects an edge whose `from_screen_id` or
  `to_screen_id` names no declared screen, and an `action_id` that does not
  belong to its own from-screen. It runs on every path, after parsing, and it
  is the authoritative contract — `NavigationPlan` deliberately carries no
  validation of its own so a stage cannot reject what the single-pass path
  would accept.
* `FlowService._assembled` turns that rejection into an `LLMError` marked
  `repairable` with `output_problems`, so `_run_stage` re-asks within
  `flow_document_repair_attempts`.
* `source_refs` stay mandatory because the compact edge keeps
  `app.flow.references.SourcedNavigationEdge` as its base: no default puts the
  field in the request's `required` array, and `min_length=1` refuses `[]` when
  the response is parsed. `validate_traceability` is the third line.

So the scoped schema buys a *free* refusal at decode time, and the compact
schema pays for the same refusal with one bounded repair. That is a worthwhile
trade only when the scoped schema would otherwise be refused outright — which
is why the choice here is made by **measuring** both candidates rather than by a
screen-count rule.

**What this module does not do.** It does not replace, rewrite or wrap
`build_scoped_navigation_model`; that builder stays the default and stays
untouched. It performs no domain validation of its own — schema simplification
and domain correctness are deliberately separate concerns, so a future schema
change cannot weaken application correctness. And it asserts no provider limit:
`app.llm.request_guard.SchemaBudget` carries *observations* with their
provenance, and a schema past them is a reason to prefer the cheaper
alternative, never a claim that the provider would refuse it.

Pure. No database, no provider call, no network.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal, TypeVar

from pydantic import BaseModel, Field, create_model

from app.core.errors import LLMError
from app.flow.references import SourcedNavigationEdge
from app.flow.staged import NavigationPlan, build_scoped_navigation_model
from app.llm.gemini import gemini_response_schema
from app.llm.request_guard import (
    Finding,
    SchemaBudget,
    SchemaProfile,
    profile_response_schema,
    schema_budget_for,
)
from app.schemas.flow import NavigationEdge, Screen

__all__ = [
    "NavigationSchemaChoice",
    "NavigationSchemaPlan",
    "NavigationStrategy",
    "build_compact_navigation_model",
    "plan_navigation_schema",
    "run_with_schema_fallback",
]

T = TypeVar("T")

#: Stamped onto a failing navigation call's `details` so the strategy that was
#: actually sent survives into the sanitized diagnostic and the capture file.
#: Allowlisted in `app.diagnostics`; a strategy name and a flat measurement dict
#: carry no source text and no credential.
STRATEGY_DETAIL_KEY = "navigation_schema_strategy"
PROFILE_DETAIL_KEY = "navigation_schema_profile"


class NavigationStrategy(StrEnum):
    """Which navigation response schema was selected, and why it is named.

    Reported rather than inferred: the two produce the same output contract, so
    nothing downstream can tell them apart from the response alone, and "which
    schema did that run send?" is the first question a 400 raises.
    """

    #: `build_scoped_navigation_model` — one `oneOf` variant per screen. The
    #: default, and the only one that refuses a cross-screen action at decode
    #: time.
    SCOPED = "scoped"

    #: `build_compact_navigation_model` — flat shared enums. Structure is
    #: constant in the number of screens; a bad reference is caught after
    #: parsing instead of during decoding.
    COMPACT = "compact"


def build_compact_navigation_model(
    screens: Sequence[Screen], *, require_source_refs: bool = False
) -> type[BaseModel]:
    """A navigation plan whose IDs are flat enums rather than per-screen variants.

    One `enum` of screen IDs shared by `from_screen_id` and `to_screen_id`, and
    one `enum` of every declared action ID, nullable because the `Flow` contract
    permits an edge with no triggering action and a document often describes one
    (an automatic redirect). With no declared actions anywhere it is nullable
    *only*, which is the strictly honest constraint — there is nothing legal to
    cite — and matches what `build_navigation_model` does in the same situation.

    **The one thing this does not express** is which screen an action belongs
    to. `build_scoped_navigation_model` does, and that is its entire reason for
    existing. Under this schema a decoder may emit an action declared on another
    screen; `Flow._check_references` rejects it after parsing, `_assembled`
    marks the rejection repairable, and the bounded repair round carries the
    offending path. Nothing is silently accepted — the refusal simply costs a
    call instead of being free.

    A subclass of `NavigationPlan`, like the scoped builder's output, so
    `FlowService._validated_output`'s `isinstance` check and `assemble_flow`
    both continue to work with no knowledge of which builder ran.

    `require_source_refs` selects `SourcedNavigationEdge` as the base, which is
    what keeps evidence mandatory on the document path: no default puts
    `source_refs` in the request's `required` array and `min_length=1` refuses
    an empty list at parse time.

    Raises `ValueError` with no screens, for the same reason the scoped builder
    does: stage A cannot have validated in that state.
    """
    if not screens:
        raise ValueError("cannot build a navigation schema with no declared screens")

    edge_base: type[BaseModel] = SourcedNavigationEdge if require_source_refs else NavigationEdge

    # First occurrence wins, matching the scoped builder exactly, so the two
    # candidates are built from the same screen set and a measurement comparing
    # them is like for like. `Flow._check_references` is what reports a
    # duplicate, here as there.
    screen_ids = list(dict.fromkeys(screen.screen_id for screen in screens))
    action_ids = list(
        dict.fromkeys(action.action_id for screen in screens for action in screen.actions)
    )

    screen_ref = Literal[tuple(screen_ids)]  # type: ignore[valid-type]
    action_ref: Any = (
        Literal[tuple(action_ids)] | None  # type: ignore[valid-type]
        if action_ids
        else None
    )

    edge = create_model(
        "CompactNavigationEdge",
        __base__=edge_base,
        from_screen_id=(screen_ref, ...),
        to_screen_id=(screen_ref, ...),
        action_id=(action_ref, None),
    )
    return create_model(
        "CompactNavigationPlan",
        __base__=NavigationPlan,
        navigation=(list[edge], Field(default_factory=list)),  # type: ignore[valid-type]
    )


@dataclass(frozen=True)
class NavigationSchemaChoice:
    """One candidate schema, built and measured."""

    strategy: NavigationStrategy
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
class NavigationSchemaPlan:
    """The schema to send, and the one to fall back to if it is refused.

    Two candidates rather than one, because the selection is made from
    *observations* and an observation can be wrong in either direction. If the
    measured-safe scoped schema is refused anyway — a different model, a tighter
    limit than this deployment has seen — the compact alternative is already
    built and the recovery costs no extra measurement.
    """

    primary: NavigationSchemaChoice
    fallback: NavigationSchemaChoice | None
    reason: str
    model_name: str | None = None
    budget_notes: tuple[str, ...] = ()
    #: Set once a fallback has been used, so recovery cannot loop.
    attempts: int = field(default=1)

    def to_metrics(self) -> dict[str, Any]:
        return {
            "selected": str(self.primary.strategy),
            "reason": self.reason,
            "model": self.model_name,
            "primary": self.primary.to_metrics(),
            "fallback": self.fallback.to_metrics() if self.fallback else None,
            "budget_basis": list(self.budget_notes),
        }

    def fallback_for(self, exc: BaseException) -> NavigationSchemaChoice | None:
        """The alternative worth sending after `exc`, or `None`.

        Four conditions, all required:

        * a fallback exists and differs from what was already sent — resending
          an unchanged rejected request is the one thing recovery must never do;
        * the failure is a provider *request* rejection, decided by
          `app.diagnostics.diagnose` rather than by matching a status code here,
          so the classification stays in one place;
        * that classification is not retryable and not repairable, which is what
          separates "the request shape is wrong" from a rate limit or bad output
          — a repairable failure belongs to `_run_stage`'s own loop, not here;
        * the response schema is a plausible cause. **Not every 400 is a schema
          problem**, so a rejection that names a request field other than the
          response schema is left alone: swapping the schema would not address
          it and would spend a call proving that.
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
    strategy: NavigationStrategy,
    *,
    budget: SchemaBudget,
    model_name: str | None,
) -> NavigationSchemaChoice:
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
    return NavigationSchemaChoice(
        strategy=strategy, model=model, profile=profile, findings=schema_findings
    )


def plan_navigation_schema(
    screens: Sequence[Screen],
    *,
    require_source_refs: bool = False,
    model_name: str | None = None,
    budget: SchemaBudget | None = None,
    force: NavigationStrategy | None = None,
) -> NavigationSchemaPlan:
    """Pick a navigation schema by measuring both candidates.

    **Measurement, not a screen count.** Screen count is a poor proxy: the same
    21 screens produce different schemas depending on how many actions each
    declares, and a 12-screen flow with many actions per screen can out-measure
    a 20-screen flow without any. So both candidates are built and profiled on
    every dimension `SchemaProfile` tracks, and the scoped schema is preferred
    whenever it measures within the observed-safe budget — which keeps the
    stronger decode-time guarantee for every flow that can afford it.

    `force` exists for an operator or a test that needs one strategy
    deliberately. It still measures and still reports, so forcing a strategy
    never hides what it costs.

    `budget` defaults to `schema_budget_for(model_name)`, so a model with its own
    recorded observations gets them and an unknown model gets the generic ones.
    """
    budget = budget or schema_budget_for(model_name)
    scoped = _measure(
        build_scoped_navigation_model(screens, require_source_refs=require_source_refs),
        NavigationStrategy.SCOPED,
        budget=budget,
        model_name=model_name,
    )
    compact = _measure(
        build_compact_navigation_model(screens, require_source_refs=require_source_refs),
        NavigationStrategy.COMPACT,
        budget=budget,
        model_name=model_name,
    )

    if force is NavigationStrategy.SCOPED:
        return NavigationSchemaPlan(
            primary=scoped,
            fallback=compact,
            reason="scoped was requested explicitly",
            model_name=model_name,
            budget_notes=budget.notes,
        )
    if force is NavigationStrategy.COMPACT:
        return NavigationSchemaPlan(
            primary=compact,
            fallback=None,
            reason="compact was requested explicitly",
            model_name=model_name,
            budget_notes=budget.notes,
        )

    if scoped.within_budget:
        return NavigationSchemaPlan(
            primary=scoped,
            fallback=compact if compact.within_budget else None,
            reason=(
                "the scoped schema measures within every observed-safe bound, so the "
                "decode-time guarantee on per-screen action scoping is kept"
            ),
            model_name=model_name,
            budget_notes=budget.notes,
        )

    exceeded = ", ".join(finding.code for finding in scoped.findings)
    if compact.within_budget:
        reason = (
            f"the scoped schema measures past an observed-safe bound ({exceeded}), so "
            "the compact schema is sent instead; per-screen action scoping moves from "
            "decode time to Flow._check_references, which is repairable"
        )
    else:
        # Both are past the observed bounds. Compact is still the smaller of the
        # two on every structural dimension, so it is the better of two
        # uncertain options - and the reason says so rather than implying the
        # request is known to be acceptable.
        reason = (
            f"both schemas measure past an observed-safe bound (scoped: {exceeded}); "
            "the compact schema is sent as the smaller of the two, and may also be "
            "refused"
        )
    return NavigationSchemaPlan(
        primary=compact,
        fallback=None,
        reason=reason,
        model_name=model_name,
        budget_notes=budget.notes,
    )


def run_with_schema_fallback(
    plan: NavigationSchemaPlan,
    call: Callable[[type[BaseModel]], T],
    *,
    on_attempt: Callable[[NavigationSchemaChoice, NavigationSchemaPlan], None] | None = None,
) -> T:
    """Run `call` with the planned schema, falling back once if it is refused.

    The bound is structural, not a counter: `fallback_for` only ever returns a
    strategy different from the one already sent, and the second attempt is made
    with `fallback=None`, so there is no third. An unchanged rejected request is
    never resent.

    Anything that is not a schema-shaped provider rejection propagates
    untouched — a rate limit, a truncation, bad output, a budget refusal. Those
    have their own handling and swapping the schema would address none of them.

    Before re-raising, the strategy and measurement that were actually sent are
    stamped onto the error's `details`, which is how they reach the sanitized
    diagnostic and the capture file. Both keys are allowlisted in
    `app.diagnostics`.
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
    retry = NavigationSchemaPlan(
        primary=alternative,
        fallback=None,
        reason=f"{plan.reason}; retried after the provider refused the {plan.primary.strategy} schema",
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


def _stamp(exc: LLMError, choice: NavigationSchemaChoice, plan: NavigationSchemaPlan) -> None:
    """Record which schema was sent, on the error that is about to propagate.

    Only ever adds; an existing key is left alone, because a caller that already
    said something about the strategy knows more than this does.
    """
    exc.details.setdefault(STRATEGY_DETAIL_KEY, str(choice.strategy))
    # The chosen candidate's own flat metrics, not `plan.to_metrics()`: the
    # sanitizer in `app.diagnostics` passes one level of scalars and stringifies
    # anything deeper, so a nested payload would arrive mangled. What is lost -
    # the alternative's measurement - is not what a reader of the failure needs;
    # the schema that was actually sent is.
    exc.details.setdefault(PROFILE_DETAIL_KEY, {**choice.to_metrics(), "reason": plan.reason})
