"""What the LLM budget has left, at every level - the cost checkpoint.

**Why this is an endpoint and not a log line.** The workflow this backend serves
is two paid steps with a human decision between them: reconstruct a flow, look at
it, then generate tests from it. The decision in the middle is partly a money
decision, and until now the only way to make it was to read a ledger row out of
the database by hand. That is how a run came to be started with 3.80 remaining
against a 5.22 reservation.

Read-only. Nothing here reserves, charges, writes or calls a provider, so it is
safe to poll between steps and safe to call when the budget is already spent.

**Every figure is this application's estimate, not the provider's invoice.** It
is computed by `app.llm.pricing` from token counts the provider reported, against
a rate card in configuration, and it cannot see cache discounts, preview-model
pricing, exchange-rate movement, or any call made before this ledger existed - a
forensic audit of this deployment found 67 such calls. `cost_basis` says so in
every payload, and `safe_remaining` is deliberately the conservative number:
remaining minus `LLM_BUDGET_SAFETY_RESERVE_INR`.
"""

from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import Field
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.core.errors import LLMError
from app.db import get_db
from app.llm.capabilities import (
    capability_for,
    effective_output_ceiling_limit,
)
from app.models.project import Project
from app.schemas.common import ContractModel

router = APIRouter(tags=["budget"])

DbSession = Annotated[Session, Depends(get_db)]
#: Injected rather than imported inside the handler, so a test can override it
#: through `app.dependency_overrides` like every other dependency here.
AppSettings = Annotated[Settings, Depends(get_settings)]


class BudgetStatus(ContractModel):
    """The three levels of budget, each reported under its own name.

    They are different promises and were being read as one: the row named
    "project" is deployment-wide, and a project that has never called has spent
    nothing of its own while the deployment may have nothing left to give it.
    """

    enabled: bool = Field(
        description=(
            "Whether the ledger participates at all - whether spend is measured. "
            "False means nothing is recorded either, which is reported rather "
            "than left to look guarded."
        )
    )
    enforced: bool = Field(
        description=(
            "Whether any ceiling may REFUSE a call. **This is the one to read.** "
            "False means every ceiling below is reported and none blocks, which "
            "is the current development setting - usage and cost are still "
            "measured and still true. Set LLM_BUDGET_ENFORCED=true to restore "
            "protection at whatever values are configured."
        )
    )
    currency: str
    cost_basis: str = Field(
        description="That these figures are application-estimated, not provider-billed."
    )
    safe_remaining: float = Field(
        description=(
            "What may safely be committed next: the smallest remaining allowance "
            "across the levels that apply, less the safety reserve actually in "
            "force. Advisory only while `enforced` is false - nothing will stop "
            "a call from exceeding it."
        )
    )
    deployment: dict[str, Any] = Field(
        description="Cumulative across every project and modality, ever."
    )
    project: dict[str, Any] | None = Field(
        default=None,
        description=(
            "This project's own cumulative spend, when a project was asked about "
            "and per-project accounting is on. A project with no calls yet has no "
            "ledger row, which reads as zero."
        ),
    )
    run_ceiling: float = Field(
        description=(
            "The ceiling any single run is held to, from LLM_MAX_COST_INR_PER_RUN. "
            "In memory and per run, so it bounds one workflow rather than the total."
        )
    )
    safety_reserve: float = Field(
        description=(
            "Headroom actually withheld from `safe_remaining`, never from the "
            "enforced ceiling. Reported as 0 while `enforced` is false: a reserve "
            "withholds availability from a ceiling that can refuse, and with "
            "nothing refusing there is nothing to withhold from. See "
            "`configured_safety_reserve` for the value that is set."
        )
    )
    configured_safety_reserve: float = Field(
        description=(
            "What LLM_BUDGET_SAFETY_RESERVE_INR is set to, which may differ from "
            "`safety_reserve` above - the one in force."
        )
    )
    pricing_configured: bool = Field(
        description=(
            "Whether any rate is set. With all rates at zero, cost cannot bind and "
            "only the call and token backstops remain."
        )
    )
    envelope_basis: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Where the two SECONDARY ceilings in `deployment` got their numbers, "
            "and - the field to read - `binds_before_cost`. The call and token "
            "envelopes are backstops for a price list misconfigured to zero; the "
            "money ceiling is meant to bind first. They are derived from it, so "
            "that holds by construction, but a pinned value can still invert it: "
            "`binds_before_cost: true` means the token envelope, not the money "
            "ceiling, is what the next call is actually held to. It was true and "
            "unreported for every call made after the ceiling was raised from 400 "
            "to 1,000 while the envelope stayed at the 400-era 1,400,000. "
            "`*_derived` says which numbers follow the ceiling and which are "
            "pinned in configuration. Additive, so a client written against the "
            "previous shape is unaffected."
        ),
    )


def _status(project_id: UUID | None, settings: Settings) -> BudgetStatus:
    from app.llm.ledger import ESTIMATED_COST_BASIS, get_project_ledger

    ledger = get_project_ledger(settings)
    totals = ledger.totals()
    project = (
        ledger.project_totals(project_id).to_metrics()
        if project_id is not None and settings.llm_per_project_budget_enabled
        else None
    )
    return BudgetStatus(
        enabled=ledger.enabled,
        enforced=ledger.enforced,
        currency=totals.currency,
        cost_basis=ESTIMATED_COST_BASIS,
        safe_remaining=float(ledger.safe_remaining_inr(project_id=project_id)),
        deployment=totals.to_metrics(),
        project=project,
        run_ceiling=float(settings.llm_max_cost_inr_per_run),
        # The reserve in force, not the one configured: they differ while
        # enforcement is off, and reporting the configured one would overstate
        # how much is being held back.
        safety_reserve=float(ledger.safety_reserve_inr),
        configured_safety_reserve=float(settings.llm_budget_safety_reserve_inr),
        pricing_configured=totals.priced,
        envelope_basis=settings.budget_envelope_basis,
    )


@router.get(
    "/budget",
    response_model=BudgetStatus,
    summary="The deployment-wide LLM budget and what may safely be spent next",
)
def get_budget(settings: AppSettings) -> BudgetStatus:
    """The cumulative ceiling every project draws on, and the per-run ceiling.

    No project is named, so no project row is read. Call this before starting any
    paid workflow: it is the one number that decides whether the next step can
    run at all.
    """
    return _status(None, settings)


@router.get(
    "/projects/{project_id}/budget",
    response_model=BudgetStatus,
    summary="One project's LLM spend, beside the deployment total",
)
def get_project_budget(project_id: UUID, db: DbSession, settings: AppSettings) -> BudgetStatus:
    """What this project has cost, and what it may still safely spend.

    The cost checkpoint for the two-step workflow: call it after a flow
    reconstruction and before asking for tests. `safe_remaining` already accounts
    for both the deployment ceiling and this project's own, so a caller does not
    have to work out which binds.
    """
    if db.get(Project, project_id) is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"project {project_id} not found")
    return _status(project_id, settings)


class LLMConfiguration(ContractModel):
    """What this process will actually call, and with what limits.

    **A pre-flight check, not diagnostics.** Generation costs real money, and the
    only way to find out which model, endpoint and ceilings a run would use was
    to make the call and read it off the result - which is too late. `/health`
    already reports the provider name for that reason; this is the rest of it.

    Carries no secret: the configured *facts*, never a key. `auth` says which
    credential model is in force ("adc", "api_key"), never the credential.
    """

    provider: str
    model: str = Field(description="The model flow reconstruction and generation will use.")
    endpoint: str | None = Field(
        default=None, description='"vertex" or "ai_studio" for Gemini; None otherwise.'
    )
    auth: str | None = Field(
        default=None, description="Which credential model is in force, never the credential."
    )
    cloud_project: str | None = None
    location: str | None = None
    model_limits: dict[str, Any] | None = Field(
        default=None,
        description=(
            "What the configured model is known to support, and how that was "
            "decided: the documented ceiling, the largest one this deployment "
            "has had accepted, the supported thinking levels, and whether any "
            "of it is known at all. `supported_max_output_tokens: null` means "
            "no per-model ceiling is enforced because none is known. Additive "
            "and defaulted, so a client written against the previous shape is "
            "unaffected."
        ),
    )
    output_token_ceilings: dict[str, int] = Field(
        default_factory=dict,
        description=(
            "The output ceiling per purpose, which is also what each call's "
            "reservation is priced at. Thinking is spent inside these, not on top."
        ),
    )
    thinking_levels: dict[str, str | None] = Field(
        default_factory=dict,
        description="Configured thinking level per purpose; null means the model's default.",
    )
    repair_attempts: dict[str, int] = Field(
        default_factory=dict,
        description="How many re-asks each pipeline allows, so a repair loop is bounded.",
    )
    pricing: dict[str, float] = Field(
        default_factory=dict,
        description="The rate card estimates are computed from, per million tokens.",
    )
    test_generation_limits: dict[str, int] = Field(
        default_factory=dict,
        description=(
            "The three numbers that decide how large a flow one generation "
            "request can cover, and the effective maximum they produce "
            "together. Reported because they can disagree: a 100-case backstop "
            "implies 20,000 output tokens at 200 per case, which a "
            "16,000-token response cannot carry - so the effective maximum is "
            "15 screens, not the 19 the case count alone allows. A request "
            "above it is refused before any paid call, with a partition of the "
            "flow's screens into requests that would each fit."
        ),
    )


def _model_limits(settings: Settings) -> dict[str, Any]:
    """What the configured model is known to support, and how that was decided.

    Reported so the gap between *permitted* and *proven* stays visible: a
    documented ceiling and the largest one this deployment has actually had
    accepted are different facts, and an operator raising a limit needs both.
    `supported_max_output_tokens: null` means neither
    `LLM_MAX_OUTPUT_TOKENS_SUPPORTED` nor `app.llm.capabilities` knows a limit
    for this model, so no per-model ceiling is enforced.
    """
    capability = capability_for(settings.gemini_model_flow)
    return {
        "model": settings.gemini_model_flow,
        "supported_max_output_tokens": effective_output_ceiling_limit(settings),
        "documented_max_output_tokens": capability.max_output_tokens,
        "observed_max_output_tokens": capability.observed_max_output_tokens,
        "supported_thinking_levels": list(capability.thinking_levels or ()),
        "thinking_levels_known": capability.thinking_levels is not None,
        "thinking_strict": settings.llm_thinking_strict,
        "notes": list(capability.notes),
    }


def _test_generation_limits(settings: Settings) -> dict[str, int]:
    """The case-count and response-size limits, and what they allow together.

    Computed through `SuiteLimits`, the same object the generation gate uses, so
    the reported maximum cannot drift from the enforced one.
    """
    from app.testgen.prompt import SuiteLimits

    limits = SuiteLimits(
        min_qa_per_screen=settings.testgen_min_qa_cases_per_screen,
        max_qa_per_screen=settings.testgen_max_qa_cases_per_screen,
        min_developer=settings.testgen_min_developer_cases,
        max_developer=settings.testgen_max_developer_cases,
        max_total=settings.testgen_max_total_cases,
        max_qa_steps=settings.testgen_max_qa_steps,
        max_developer_assertions=settings.testgen_max_developer_assertions,
    )
    ceiling = settings.testgen_max_output_tokens
    per_case = settings.testgen_estimated_output_tokens_per_case
    by_count = limits.max_screens()
    by_tokens = limits.max_screens_for_output(max_output_tokens=ceiling, tokens_per_case=per_case)
    return {
        "min_qa_cases_per_screen": limits.min_qa_per_screen,
        "max_total_cases": limits.max_total,
        "max_output_tokens": ceiling,
        "estimated_output_tokens_per_case": per_case,
        "max_screens_by_case_count": by_count,
        "max_screens_by_response_size": by_tokens,
        # The one an operator needs: the tighter of the two.
        "max_screens_per_request": min(by_count, by_tokens),
    }


@router.get(
    "/llm/configuration",
    response_model=LLMConfiguration,
    tags=["meta"],
    summary="The model, endpoint and token ceilings this process will use",
)
def get_llm_configuration(settings: AppSettings) -> LLMConfiguration:
    """Read-only, secret-free, and callable before anything is spent."""
    endpoint = auth = cloud_project = location = None
    if settings.llm_provider == "gemini":
        try:
            from app.llm.gemini import resolve_gemini_endpoint

            chosen = resolve_gemini_endpoint(settings, caller="configuration")
            endpoint, auth = chosen.endpoint, chosen.auth
            cloud_project, location = chosen.project, chosen.location
        except LLMError:
            # A misconfiguration must be *reportable*, not fatal: finding out
            # here is the entire point of the endpoint. `resolve_gemini_endpoint`
            # raises exactly this for every combination it refuses.
            endpoint = "unresolved"

    return LLMConfiguration(
        provider=settings.llm_provider,
        model=settings.gemini_model_flow,
        endpoint=endpoint,
        auth=auth,
        cloud_project=cloud_project,
        location=location,
        model_limits=_model_limits(settings),
        output_token_ceilings={
            "default": settings.llm_max_output_tokens,
            "flow_stage1": settings.flow_stage1_max_output_tokens,
            "flow_document_screens": settings.flow_document_screens_max_output_tokens,
            "flow_document_navigation": settings.flow_document_navigation_max_output_tokens,
            "transcript_extraction": settings.transcript_extraction_max_output_tokens,
            "test_generation": settings.testgen_max_output_tokens,
            # The resolved value, not the raw optional: unset it follows
            # `testgen_max_output_tokens`, and this endpoint exists to report
            # what a call will actually be sent with.
            "test_generation_repair": settings.testgen_repair_output_ceiling,
        },
        thinking_levels={
            # Capture stage 1 was previously absent here because it sent no
            # level. It states one now, and an unset level is reported as null
            # rather than omitted, so "nothing configured" and "not reported"
            # stay distinguishable.
            "flow_stage1": settings.flow_stage1_thinking_level,
            "flow_document_screens": settings.flow_document_screens_thinking_level,
            "flow_document_navigation": settings.flow_document_navigation_thinking_level,
            "transcript_extraction": settings.transcript_extraction_thinking_level,
            "test_generation": settings.testgen_thinking_level,
            "test_generation_repair": settings.testgen_repair_thinking_level,
        },
        repair_attempts={
            "flow": settings.flow_repair_attempts,
            # The document stages carry their own, because the failure they hit
            # is recoverable and was previously fatal at the global zero.
            "flow_document": settings.flow_document_repair_attempts,
            # Generation allows one re-ask, expressed as a call ceiling rather
            # than an attempt count: one generation plus one repair.
            "test_generation_calls_per_run": settings.testgen_max_provider_calls_per_run,
        },
        test_generation_limits=_test_generation_limits(settings),
        pricing={
            "input_per_million": settings.llm_price_input_per_million_usd,
            "audio_input_per_million": settings.llm_price_audio_input_per_million_usd,
            "output_per_million": settings.llm_price_output_per_million_usd,
            "usd_to_inr": settings.llm_usd_to_inr,
        },
    )
