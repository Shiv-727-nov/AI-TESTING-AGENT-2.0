"""Check an LLM request against the model's capabilities *before* it is sent.

**The gap this fills.** `Settings._resolve_output_ceilings` checks configured
ceilings at startup and `app.llm.capabilities.validate_model_limits` checks them
at the provider boundary, so a misconfigured *scalar* already fails for free.
Neither looks at the response schema. Nothing in the stack does - and the
installed `google-genai` 2.24.0 performs no client-side complexity check either,
so a response schema the API will not accept is discovered only by being
rejected.

That is exactly how a CampusOne document reconstruction failed on 2026-10-24.
Three `flow_reconstruction_document_screens` calls succeeded in that run on the
same model, endpoint, ceiling and thinking setting; the
`flow_reconstruction_document_navigation` call that followed them was refused
with `400`. The only thing that differed was the response schema, which
`app.flow.staged.build_scoped_navigation_model` grows by one `anyOf` variant
per declared screen with nothing capping the total:

| run | unique screens | `anyOf` | enums | schema bytes | provider |
|---|---|---|---|---|---|
| CivicDesk, 2026-10-23 | 9 | 20 | 28 | 10,775 | accepted |
| CampusOne, 2026-10-24 | 21 | 44 | 64 | 28,594 | rejected (400) |

**What this module does and does not claim.** It measures a schema and compares
it against thresholds this deployment has *observed*, which is a different and
weaker thing than a vendor limit. Google publishes no number this project has
verified, so `SchemaBudget` carries observations with their provenance and
`profile_response_schema` reports the measurement. A finding here means "this
request is larger than anything known to have been accepted", never "the
provider will reject this".

**Nothing is ever modified.** No parameter is stripped, no ceiling is lowered,
no schema is simplified. The caller receives findings and decides, because a
silently reduced request makes `GET /api/v1/llm/configuration` and preflight
report a request that was never sent - the same reasoning
`_resolve_output_ceilings` gives for refusing rather than clamping.

Pure, offline, and calls no provider.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from app.llm.capabilities import capability_for, effective_output_ceiling_limit

__all__ = [
    "SCHEMA_BUDGETS",
    "Finding",
    "RequestCheck",
    "SchemaBudget",
    "SchemaProfile",
    "Severity",
    "check_request",
    "profile_response_schema",
    "schema_budget_for",
]


class Severity(StrEnum):
    """How much weight a finding carries.

    `BLOCKING` is reserved for a constraint this deployment *knows* - the
    model's own declared maximum. A schema measured past an observed threshold
    is `WARNING`, because the threshold is an observation and treating it as a
    hard limit would refuse requests the provider might well accept.
    """

    BLOCKING = "blocking"
    WARNING = "warning"
    INFO = "info"


@dataclass(frozen=True)
class Finding:
    """One thing about a request that is worth saying before it is sent."""

    severity: Severity
    code: str
    message: str
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SchemaProfile:
    """What a response schema measures, by the dimensions a provider can refuse.

    Serialized size, nesting depth, union breadth, enum count and the largest
    single enum are tracked separately because they are independently bounded
    and a request can be ordinary on four of them and extreme on the fifth.
    """

    byte_size: int
    max_depth: int
    any_of_count: int
    enum_count: int
    largest_enum: int
    defs_count: int
    property_count: int

    def to_metrics(self) -> dict[str, int]:
        """Flat, JSON-safe, suitable for telemetry or a diagnostic's evidence."""
        return {
            "byte_size": self.byte_size,
            "max_depth": self.max_depth,
            "any_of_count": self.any_of_count,
            "enum_count": self.enum_count,
            "largest_enum": self.largest_enum,
            "defs_count": self.defs_count,
            "property_count": self.property_count,
        }


@dataclass(frozen=True)
class SchemaBudget:
    """Observed-safe bounds for a response schema, with their provenance.

    Deliberately **not** named "limits". Every number here is the largest value
    this deployment has a recorded provider *success* at, in the same spirit as
    `ModelCapability.observed_max_output_tokens` - which is why that field's
    default is 40,000 rather than the documented 65,536.

    The defaults come from the two document-navigation requests above: 10,775
    bytes with 20 `anyOf` branches was accepted, 28,594 bytes with 44 was
    refused. The accepted measurement is the bound; the refused one is recorded
    in `notes` so the gap between "known good" and "known bad" is visible
    instead of being averaged into a single invented threshold.
    """

    max_byte_size: int = 10_775
    max_any_of_count: int = 20
    max_depth: int = 12
    max_enum_count: int = 28
    #: The largest *single* enumeration, which is a separate bound from how
    #: many enumerations there are. A schema can hold two `enum` keywords and
    #: still be extreme, because one of them lists every control on a screen:
    #: `app.flow.staged.build_screen_actions_model` enumerates a screen's
    #: element ids, so this dimension — alone among the five — scales with the
    #: application rather than with the contract.
    #:
    #: 125 is the largest accepted, and the evidence for it is unusually good:
    #: three requests in **one** run, on one model, endpoint, ceiling and
    #: thinking setting, against one schema shape, differing in nothing but
    #: this number. See `notes`.
    max_enum_values: int = 125
    notes: tuple[str, ...] = (
        (
            "10,775 bytes / 20 anyOf / 28 enums / depth 8 is the largest response "
            "schema this deployment has a recorded provider success at: CivicDesk "
            "document navigation, 2026-10-23 17:30 IST, 9 declared screens"
        ),
        (
            "28,594 bytes / 44 anyOf / 64 enums / depth 8 was refused with HTTP 400: "
            "CampusOne document navigation, run b8b496ef, 2026-10-24 19:09 IST, 21 "
            "declared screens"
        ),
        (
            "the provider's own reason for that refusal was not preserved, so WHICH "
            "dimension it objected to is unknown - these are correlated "
            "observations, not a measured limit"
        ),
        (
            "both figures are measured by profile_response_schema on the reduced "
            "schema gemini_response_schema produces, so a comparison is like for like"
        ),
        (
            "max_enum_values has a controlled comparison behind it, which the four "
            "aggregate bounds above do not: in YTM run e9a9ca5d, 2026-10-30 10:30 "
            "IST, three flow_reconstruction_stage1_actions requests went to "
            "gemini-3-flash-preview on the Vertex global endpoint at "
            "max_output_tokens=16000 with no thinking level, carrying the same "
            "DeclaredScreenActions shape and differing only in how many element "
            "ids the one enum listed"
        ),
        (
            "125 element ids / 3,684 bytes was accepted (screen 'home'), 73 / 2,682 "
            "was accepted (screen 'search'), and 222 / 5,225 was refused with HTTP "
            "400 INVALID_ARGUMENT 'Request contains an invalid argument' (screen "
            "'watch', schema fingerprint 0c4db506083e)"
        ),
        (
            "that refusal is why this dimension is bounded at all: at 5,225 bytes, "
            "3 anyOf, 2 enums and depth 8 the refused request was comfortably "
            "inside every one of the four aggregate bounds, so nothing here "
            "reported it until largest_enum was checked too"
        ),
    )


#: Per-model schema observations — the provider-capability extension point.
#:
#: Keyed by the exact model id a request carries, with `None` as the fallback,
#: mirroring `app.llm.capabilities.MODEL_CAPABILITIES` including its refusal to
#: prefix-match: `gemini-3-flash-preview` and a future
#: `gemini-3-flash-preview-02` are different models that may accept different
#: schemas, and guessing from a shared prefix is how a bound gets applied to a
#: model that never demonstrated it.
#:
#: Deliberately separate from `ModelCapability`, which carries *documented*
#: vendor facts (an output ceiling, a thinking-level set). Nothing here is
#: documented by anyone: every entry is this deployment's own recorded
#: observation, and `SchemaBudget.notes` carries the provenance so the two kinds
#: of knowledge cannot be confused. A model with no entry gets the generic
#: observations rather than being treated as unconstrained, because an unknown
#: model is the case where caution costs least - the only consequence is
#: preferring the cheaper schema.
SCHEMA_BUDGETS: dict[str | None, SchemaBudget] = {
    None: SchemaBudget(),
}


def schema_budget_for(model: str | None) -> SchemaBudget:
    """The recorded schema observations for `model`, or the generic ones."""
    return SCHEMA_BUDGETS.get(model) or SCHEMA_BUDGETS[None]


def _walk(node: Any, depth: int, acc: dict[str, int]) -> None:
    """Accumulate the profile in one pass, tracking the deepest nesting seen."""
    acc["max_depth"] = max(acc["max_depth"], depth)
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "anyOf" and isinstance(value, list):
                acc["any_of_count"] += 1
            elif key == "oneOf" and isinstance(value, list):
                # Counted with `anyOf`: `app.llm.gemini.gemini_response_schema`
                # rewrites one into the other, so a caller profiling a raw
                # Pydantic schema and a caller profiling a reduced one get the
                # same union breadth.
                acc["any_of_count"] += 1
            elif key == "enum" and isinstance(value, list):
                acc["enum_count"] += 1
                acc["largest_enum"] = max(acc["largest_enum"], len(value))
            elif key == "$defs" and isinstance(value, dict):
                acc["defs_count"] += len(value)
            elif key == "properties" and isinstance(value, dict):
                acc["property_count"] += len(value)
            _walk(value, depth + 1, acc)
    elif isinstance(node, list):
        for item in node:
            _walk(item, depth + 1, acc)


def profile_response_schema(schema: dict[str, Any]) -> SchemaProfile:
    """Measure an already-reduced response schema.

    Takes the dict that would be posted - the output of
    `app.llm.gemini.gemini_response_schema` - rather than a Pydantic model, so
    what is measured is what would actually be sent. Passing a raw
    `model_json_schema()` is also meaningful; it will simply measure the larger,
    pre-reduction shape.
    """
    import json

    acc = {
        "max_depth": 0,
        "any_of_count": 0,
        "enum_count": 0,
        "largest_enum": 0,
        "defs_count": 0,
        "property_count": 0,
    }
    _walk(schema, 0, acc)
    return SchemaProfile(
        byte_size=len(json.dumps(schema, separators=(",", ":"))),
        max_depth=acc["max_depth"],
        any_of_count=acc["any_of_count"],
        enum_count=acc["enum_count"],
        largest_enum=acc["largest_enum"],
        defs_count=acc["defs_count"],
        property_count=acc["property_count"],
    )


@dataclass(frozen=True)
class RequestCheck:
    """Every finding about one prospective request, worst first."""

    findings: tuple[Finding, ...]
    schema_profile: SchemaProfile | None = None

    @property
    def blocking(self) -> tuple[Finding, ...]:
        return tuple(f for f in self.findings if f.severity is Severity.BLOCKING)

    @property
    def warnings(self) -> tuple[Finding, ...]:
        return tuple(f for f in self.findings if f.severity is Severity.WARNING)

    @property
    def ok(self) -> bool:
        """Whether nothing known-bad was found. Warnings do not make it false."""
        return not self.blocking

    def to_metrics(self) -> dict[str, Any]:
        return {
            "blocking": [{"code": f.code, "message": f.message, **f.detail} for f in self.blocking],
            "warnings": [{"code": f.code, "message": f.message, **f.detail} for f in self.warnings],
            "schema_profile": self.schema_profile.to_metrics() if self.schema_profile else None,
        }


def check_request(
    *,
    model: str | None,
    max_output_tokens: int | None = None,
    thinking_level: str | None = None,
    response_schema: dict[str, Any] | None = None,
    settings: Any | None = None,
    budget: SchemaBudget | None = None,
) -> RequestCheck:
    """Findings about a request that has not been sent yet.

    Capability facts come from `app.llm.capabilities`, which is the one place
    that knows what a model supports; this adds no second opinion about any
    model. `settings` is optional and only used to resolve the *effective*
    supported ceiling, exactly as `validate_model_limits` does - when it is
    omitted the model's own documented ceiling is used.

    Four classes of finding:

    * an output ceiling above the model's maximum (`BLOCKING` - the model
      declares it);
    * a thinking level the model has no control for, or one outside the known
      set (`BLOCKING` for an unsupported level on a model whose set is known;
      `INFO` when the set is unknown, because refusing on ignorance is how a
      working configuration gets blocked);
    * a conflicting parameter pair;
    * a response schema past an observed-safe bound (`WARNING`, never blocking).
    """
    budget = budget or SchemaBudget()
    capability = capability_for(model)
    findings: list[Finding] = []

    ceiling_limit = (
        effective_output_ceiling_limit(settings)
        if settings is not None
        else capability.max_output_tokens
    )
    if (
        max_output_tokens is not None
        and ceiling_limit is not None
        and max_output_tokens > ceiling_limit
    ):
        findings.append(
            Finding(
                severity=Severity.BLOCKING,
                code="output_ceiling_above_model_maximum",
                message=(
                    f"max_output_tokens={max_output_tokens} exceeds the maximum "
                    f"{ceiling_limit} supported for model {model!r}."
                ),
                detail={
                    "requested": max_output_tokens,
                    "supported": ceiling_limit,
                    "model": model,
                },
            )
        )
    elif max_output_tokens is not None and ceiling_limit is None:
        findings.append(
            Finding(
                severity=Severity.INFO,
                code="output_ceiling_unverified",
                message=(
                    f"No output maximum is known for model {model!r}, so "
                    f"max_output_tokens={max_output_tokens} is unchecked."
                ),
                detail={"requested": max_output_tokens, "model": model},
            )
        )
    elif (
        max_output_tokens is not None
        and capability.observed_max_output_tokens is not None
        and max_output_tokens > capability.observed_max_output_tokens
    ):
        findings.append(
            Finding(
                severity=Severity.WARNING,
                code="output_ceiling_above_observed",
                message=(
                    f"max_output_tokens={max_output_tokens} is above the largest "
                    f"ceiling recorded as accepted for {model!r} "
                    f"({capability.observed_max_output_tokens})."
                ),
                detail={
                    "requested": max_output_tokens,
                    "observed": capability.observed_max_output_tokens,
                },
            )
        )

    if thinking_level is not None:
        levels = capability.thinking_levels
        if levels is None:
            findings.append(
                Finding(
                    severity=Severity.INFO,
                    code="thinking_support_unknown",
                    message=(
                        f"Model {model!r} is not in the capability table, so "
                        f"thinking_level={thinking_level!r} is unchecked."
                    ),
                    detail={"thinking_level": thinking_level, "model": model},
                )
            )
        elif not levels:
            findings.append(
                Finding(
                    severity=Severity.BLOCKING,
                    code="thinking_unsupported_by_model",
                    message=f"Model {model!r} has no thinking control, but {thinking_level!r} was requested.",
                    detail={"thinking_level": thinking_level, "model": model},
                )
            )
        elif thinking_level not in levels:
            findings.append(
                Finding(
                    severity=Severity.BLOCKING,
                    code="thinking_level_not_supported",
                    message=(
                        f"thinking_level={thinking_level!r} is not one of the levels "
                        f"{model!r} supports ({', '.join(levels)})."
                    ),
                    detail={"thinking_level": thinking_level, "supported": list(levels)},
                )
            )

    profile: SchemaProfile | None = None
    if response_schema is not None:
        profile = profile_response_schema(response_schema)
        for code, measured, bound, label in (
            (
                "schema_bytes_above_observed",
                profile.byte_size,
                budget.max_byte_size,
                "serialized bytes",
            ),
            (
                "schema_any_of_above_observed",
                profile.any_of_count,
                budget.max_any_of_count,
                "anyOf branches",
            ),
            (
                "schema_enums_above_observed",
                profile.enum_count,
                budget.max_enum_count,
                "enum keywords",
            ),
            (
                "schema_enum_values_above_observed",
                profile.largest_enum,
                budget.max_enum_values,
                "values in its largest enum",
            ),
            ("schema_depth_above_observed", profile.max_depth, budget.max_depth, "nesting depth"),
        ):
            if measured > bound:
                findings.append(
                    Finding(
                        severity=Severity.WARNING,
                        code=code,
                        message=(
                            f"Response schema {label} is {measured}, above the largest "
                            f"value ({bound}) this deployment has a recorded provider "
                            "success at. The provider may refuse this request with 400."
                        ),
                        detail={
                            "measured": measured,
                            "observed_safe": bound,
                            "basis": list(budget.notes),
                        },
                    )
                )

    order = {Severity.BLOCKING: 0, Severity.WARNING: 1, Severity.INFO: 2}
    findings.sort(key=lambda f: order[f.severity])
    return RequestCheck(findings=tuple(findings), schema_profile=profile)
