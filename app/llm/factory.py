"""Provider selection.

Keeps "which provider" out of the services. A caller asks for `get_provider()`
and receives something satisfying `app.llm.base.LLMProvider`; nothing in
`app/flow` or `app/api` ever names a vendor.

Each entry in the registry imports its module **inside** the builder, so
neither importing this module nor importing `app.llm` pulls in a vendor SDK.
Adding a provider later means adding one builder and one registry entry.
"""

import logging
from collections.abc import Callable

from app.config import Settings, get_settings
from app.core.errors import LLMError
from app.llm.base import LLMProvider
from app.llm.capabilities import validate_model_limits

logger = logging.getLogger(__name__)


def _build_anthropic(settings: Settings) -> LLMProvider:
    # Imported lazily: see the module docstring.
    from app.llm.anthropic import AnthropicProvider

    return AnthropicProvider(settings=settings)


def _build_gemini(settings: Settings) -> LLMProvider:
    # Imported lazily: see the module docstring.
    from app.llm.gemini import GeminiProvider

    return GeminiProvider(settings=settings)


def _build_openrouter(settings: Settings) -> LLMProvider:
    # Imported lazily: see the module docstring.
    from app.llm.openrouter import OpenRouterProvider

    return OpenRouterProvider(settings=settings)


def _build_offline_fake(settings: Settings) -> LLMProvider:
    """The deterministic local stand-in, refused outside development.

    This is the guard, and it lives here rather than in the provider so that
    nothing can obtain an offline provider through the ordinary path without
    passing it. Two deliberate conditions are already required to arrive here -
    `LLM_PROVIDER` explicitly set to `offline-fake`, which no real deployment
    configures by accident - and this adds the second: the environment must be
    development. A staging or production process that somehow carried the
    setting fails loudly at construction, before any suite exists, rather than
    serving fabricated test cases as though a model had written them.
    """
    from app.llm.offline import PROVIDER_NAME, OfflineProvider

    if settings.app_env != "development":
        raise LLMError(
            "the offline fake provider is refused outside development",
            details={
                "provider": PROVIDER_NAME,
                "app_env": settings.app_env,
                "required_app_env": "development",
            },
        )
    logger.warning(
        "LLM_PROVIDER=%s: no model will be called and generated suites are "
        "deterministic fixtures, not reviewable work",
        PROVIDER_NAME,
    )
    return OfflineProvider(settings=settings)


#: Provider name (as configured in `LLM_PROVIDER`) -> builder.
PROVIDER_BUILDERS: dict[str, Callable[[Settings], LLMProvider]] = {
    "anthropic": _build_anthropic,
    "gemini": _build_gemini,
    "openrouter": _build_openrouter,
    "offline-fake": _build_offline_fake,
}


def get_provider(settings: Settings | None = None, *, metered: bool = True) -> LLMProvider:
    """Return the provider named by `LLM_PROVIDER`, metered by default.

    **The returned provider is wrapped in `BudgetedProvider`**, so it reserves
    against the project-wide ledger before every call and reconciles afterwards.
    That is here rather than in each caller on purpose: the per-run guard in
    `app.flow.service` protected the one caller that asked for it, while audio
    transcription went straight to its own client and test generation has yet to
    be written. Metering the factory means transcript, voice and test generation
    draw on the same cumulative budget by construction, and a caller added later
    inherits the ceiling instead of having to remember it.

    `metered=False` returns the bare provider. It exists for the ledger's own
    tests and for a caller that does its own reservation — nothing in the
    application passes it.

    Raises `LLMError` when the configured name has no builder. `Settings`
    already constrains the value, so this guards against a registry that has
    fallen behind the config rather than against ordinary user input.
    """
    settings = settings if settings is not None else get_settings()
    name = settings.llm_provider

    # **The model-capability gate, at the first point both halves are known.**
    # A per-purpose output ceiling above what the model documents, or a
    # `thinking_level` it does not expose, fails here - before any call, so for
    # free - rather than as a provider `400` on a request that has already been
    # priced and reserved, or worse, as a level silently ignored. `app.config`
    # cannot do this: it must import nothing from `app.llm`.
    validate_model_limits(settings)

    builder = PROVIDER_BUILDERS.get(name)
    if builder is None:
        raise LLMError(
            f"unsupported LLM provider {name!r}",
            details={"provider": name, "supported": sorted(PROVIDER_BUILDERS)},
        )
    provider = builder(settings)
    if not metered:
        return provider

    # Imported here, not at module scope, so `app.llm` keeps importing without
    # pulling in SQLAlchemy models for a caller that only wants the types.
    from app.llm.budgeted import BudgetedProvider
    from app.llm.ledger import get_project_ledger

    return BudgetedProvider(provider, get_project_ledger(settings))
