"""What a model can actually be asked for, declared once.

**Why this exists.** Output ceilings and thinking levels were per-purpose
settings validated against one deployment-wide number
(`LLM_MAX_OUTPUT_TOKENS_SUPPORTED`). That number is a property of the *model*,
not of the deployment: `gemini-3-flash-preview` accepts a far larger ceiling
than the 16,000 most purposes default to, and a future model will accept
something else again. Holding one scalar meant raising it for one stage raised
the permitted maximum for every other model too.

So capabilities live here, keyed by model, and `Settings` validates each
per-purpose ceiling against the configured model's own limit.

**The thinking half is the same problem.** `thinking_level` is a Gemini 3
control. Sending it to a provider or model that does not expose one is at best
ignored and at worst a `400`, and *silently* ignoring a configured level is
worse than either — an operator who set `high` and got the default would have
no way to tell. A model declares which levels it supports; a configured level
outside that set fails at construction, naming the setting.

**On the numbers.** `gemini-3-flash-preview`'s 65,536 is the documented
ceiling for the model and is what this deployment is configured against. It is
a *maximum admissible* value, not a target: every purpose keeps its own, much
smaller, measured default, and raising one is a deliberate act with a cost.
`observed_max_output_tokens` records what this deployment has actually seen
accepted, which is weaker evidence than a published limit but stronger than a
guess, and is reported in diagnostics so the gap between "permitted" and
"proven" stays visible.

**An unknown model is unknown, not conservative.** A model absent from the
table falls back to `DEFAULT_CAPABILITY`, whose limits are `None` — meaning
*nothing is enforced*, not "assume something small". Guessing a low ceiling was
tried and is wrong in the one way that matters: this repository's code-default
model (`gemini-3.8-flash`) is not in the table, and a guessed 16,000 refused the
existing, working 32,000 stage-1 ceiling at startup. A table that breaks a valid
configuration because it has not been taught about a model is worse than no
table. Enforcement is opt-in by knowledge: add a model, get its guard.

Pure: no provider, no network, no settings import, no vendor SDK.
"""

from dataclasses import dataclass, field
from typing import Any

from app.core.errors import LLMError

__all__ = [
    "DEFAULT_CAPABILITY",
    "MODEL_CAPABILITIES",
    "THINKING_LEVELS",
    "ModelCapability",
    "capability_for",
    "effective_output_ceiling_limit",
    "supports_thinking",
    "validate_model_limits",
]

#: Every level Gemini 3 defines, cheapest first. Ordered so a caller can talk
#: about "at least" a level without restating the sequence.
THINKING_LEVELS: tuple[str, ...] = ("minimal", "low", "medium", "high")


@dataclass(frozen=True)
class ModelCapability:
    """One model's limits, as far as they are known.

    **`None` means "not known", and nothing unknown is enforced.** That is the
    distinction the whole module turns on: an empty `thinking_levels` tuple says
    the model demonstrably has no thinking control, so a configured level is an
    error; `None` says this table has not been taught, so a configured level is
    allowed through and reported. Likewise for the ceiling.
    """

    #: The largest `max_output_tokens` the model documents, or `None` when
    #: unknown. A per-purpose ceiling above a known limit fails when `Settings`
    #: is constructed; against an unknown one, nothing is checked.
    max_output_tokens: int | None = None
    #: The levels `thinking_level` may be set to. `None` = unknown, so any
    #: level passes; `()` = the model has no thinking control, so any level is
    #: a configuration error.
    thinking_levels: tuple[str, ...] | None = None
    #: The largest ceiling this deployment has a *recorded* provider success
    #: at, which is evidence rather than documentation. `None` when nothing has
    #: been observed. Reported, never enforced: refusing a documented ceiling
    #: because nobody has used it yet would make the table unusable.
    observed_max_output_tokens: int | None = None
    #: Notes carried into diagnostics so a reader can see where a number came
    #: from without finding this file.
    notes: tuple[str, ...] = field(default_factory=tuple)

    def permits_thinking(self, level: str | None) -> bool:
        """Whether `level` may be sent to this model.

        `None` as a *level* always may — it means "send no thinking config".
        `None` as the model's *capability* also always may, because an unknown
        capability must not refuse a configuration someone had working.
        """
        if level is None or self.thinking_levels is None:
            return True
        return level in self.thinking_levels

    def permits_output_tokens(self, ceiling: int | None) -> bool:
        """Whether `ceiling` is within this model's documented maximum."""
        if ceiling is None or self.max_output_tokens is None:
            return True
        return ceiling <= self.max_output_tokens


#: What an unrecognised model is treated as: nothing known, nothing enforced.
#: See the module docstring — a guessed limit refused a working configuration,
#: so the fallback asserts no capability at all rather than a cautious one.
DEFAULT_CAPABILITY = ModelCapability(
    notes=("model not in the capability table; no per-model limit is enforced",),
)

#: Keyed by the exact model id a request carries. Prefix matching is
#: deliberately not done: `gemini-3-flash-preview` and a future
#: `gemini-3-flash-preview-02` are different models with possibly different
#: limits, and guessing from a shared prefix is how a ceiling gets applied to a
#: model that never accepted it.
MODEL_CAPABILITIES: dict[str, ModelCapability] = {
    "gemini-3-flash-preview": ModelCapability(
        max_output_tokens=65_536,
        thinking_levels=THINKING_LEVELS,
        observed_max_output_tokens=40_000,
        notes=(
            "65,536 is the model's documented output ceiling",
            (
                "40,000 is the largest ceiling this deployment has a recorded "
                "provider success at (a test_generation call on 2026-10-23 "
                "that the provider accepted and answered normally)"
            ),
        ),
    ),
}


def capability_for(model: str | None) -> ModelCapability:
    """The capability record for `model`, or the conservative default."""
    if not model:
        return DEFAULT_CAPABILITY
    return MODEL_CAPABILITIES.get(model, DEFAULT_CAPABILITY)


def supports_thinking(model: str | None) -> bool:
    """Whether `model` is KNOWN to expose no thinking control.

    Returns `False` only when the table says the model has none - an empty
    tuple, not an unknown. The provider adapter uses it to drop a
    `thinking_config` that would certainly be rejected, and leaves an unknown
    model's request alone rather than second-guessing it.
    """
    return capability_for(model).thinking_levels != ()


def effective_output_ceiling_limit(settings: Any, model: str | None = None) -> int | None:
    """The supported maximum in force: the explicit setting, else the model's.

    `None` means nothing bounds this deployment — neither
    `LLM_MAX_OUTPUT_TOKENS_SUPPORTED` nor the table knows a limit for the
    configured model. Reported as such rather than as a number, because
    inventing one is the mistake this module's docstring records.
    """
    explicit = getattr(settings, "llm_max_output_tokens_supported", None)
    if explicit is not None:
        return int(explicit)
    return capability_for(model or getattr(settings, "gemini_model_flow", None)).max_output_tokens


def validate_model_limits(settings: Any) -> None:
    """Refuse a configuration the configured model cannot honour.

    **Called from `app.llm.factory.get_provider`**, which is the first moment
    the model and the configuration are both known and is still before any call
    is made — so a misconfiguration costs nothing. It lives here rather than in
    `Settings` because `app.config` must import nothing from `app.llm`
    (`tests/test_config.py` pins that layering) and because a model's
    capabilities are provider knowledge.

    Two checks, both skipped for a model the table does not know:

    * every per-purpose output ceiling against the model's documented maximum;
    * every per-purpose `thinking_level` against the levels it supports.

    An unsupported thinking level **raises** rather than being dropped. A
    silently ignored level is indistinguishable from one that was honoured, so
    an operator who set `high` and got the model's default would have no way to
    tell. `LLM_THINKING_STRICT=false` downgrades that to a pass for running
    against a model whose capabilities are not yet recorded here.
    """
    # Both models test generation and reconstruction run on: a tests model
    # with a smaller ceiling was never checked while only the flow model was.
    models = [getattr(settings, "gemini_model_flow", None)]
    tests_model = getattr(settings, "gemini_model_tests", None)
    if tests_model and tests_model not in models:
        models.append(tests_model)
    for model in models:
        _validate_model(settings, model)


def _validate_model(settings: Any, model: str | None) -> None:
    capability = capability_for(model)

    limit = effective_output_ceiling_limit(settings, model)
    if limit is not None:
        source = (
            "LLM_MAX_OUTPUT_TOKENS_SUPPORTED"
            if getattr(settings, "llm_max_output_tokens_supported", None) is not None
            else f"the documented ceiling for {model!r}"
        )
        for name, ceiling in getattr(settings, "configured_output_ceilings", {}).items():
            if ceiling > limit:
                raise LLMError(
                    f"{name.upper()}={ceiling} exceeds the supported maximum {limit} ({source})",
                    details={
                        "setting": name.upper(),
                        "configured": ceiling,
                        "supported_max_output_tokens": limit,
                        "model": model,
                        "notes": list(capability.notes),
                    },
                )

    if not getattr(settings, "llm_thinking_strict", True):
        return
    for name, level in getattr(settings, "configured_thinking_levels", {}).items():
        if not capability.permits_thinking(level):
            allowed = ", ".join(capability.thinking_levels or ()) or "(none)"
            raise LLMError(
                f"{name.upper()}={level!r} is not supported by {model!r}; it accepts: {allowed}",
                details={
                    "setting": name.upper(),
                    "configured": level,
                    "supported_thinking_levels": list(capability.thinking_levels or ()),
                    "model": model,
                    "hint": (
                        "unset the level to send no thinking configuration, "
                        "choose a supported one, or set LLM_THINKING_STRICT=false"
                    ),
                },
            )
