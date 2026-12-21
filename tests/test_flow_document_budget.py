"""The document path's money: priced before the first call, per-purpose ceilings.

**The failure this module exists for, in its own numbers.** A 346-segment PDF
planned six screen batches. Batch 0 succeeded, cost ₹3.78 and was checkpointed.
Batch 1 was refused - `refused_estimated_cost 5.216` against `cost_remaining
3.8037` - and the run ended with 33 of the document's screens reconstructed, a
`running` processing run that never completed, and no budget left to finish it.

Nothing in the design was broken. Call-by-call admission did exactly what it
promises and cannot do more: it only ever knows about the call in front of it. So
the whole plan is now priced before the first call, and a plan that will not fit
is refused with nothing spent and nothing half-built.

Two further properties are pinned here:

* the plan prices only the batches that will actually be **asked** - a resumption
  whose earlier work survived must not be refused for calls it is not going to
  make;
* the document stages have **their own** output ceilings, so the lever that sets
  the reservation per batch is reachable without moving every other purpose's.

Offline: `FakeProvider` throughout, no key, no network, no paid call.
"""

import uuid
from collections.abc import Iterator
from typing import Any

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings
from app.core.errors import BudgetExceededError, LLMError
from app.flow.checkpoints import CheckpointStore
from app.flow.document import plan_document_batches
from app.flow.failures import (
    BUDGET_REFUSED,
    FAILURE_REASON,
    OUTPUT_TRUNCATED,
    PROVIDER_ERROR,
    VALIDATION_FAILED,
    classify_failure,
    failure_details,
)
from app.flow.service import (
    DOCUMENT_STAGE1_PURPOSE,
    DOCUMENT_STAGE1_REPAIR_PURPOSE,
    DOCUMENT_STAGE2_PURPOSE,
    DOCUMENT_STAGE2_REPAIR_PURPOSE,
    FlowReconstructionService,
    _document_call_limits,
)
from app.llm.base import LLMUsage
from app.llm.budgeted import BudgetedProvider
from app.llm.ledger import ProjectBudgetLedger
from app.models.budget import LLMBudgetLedger
from app.models.enums import ChunkStatus
from app.models.processing import ProcessingRun
from tests.fakes import FakeProvider
from tests.test_flow_document_batching import batch_answers, doc_segments
from tests.test_flow_long_walkthrough import purge_project

pytestmark = pytest.mark.usefixtures("ledger_scopes_cleaned")

#: Enough segments to plan three batches at the configured bound of 60.
SEGMENT_COUNT = 130


def settings_for(**overrides: Any) -> Settings:
    """Settings with the budget ON.

    The suite turns the project budget off globally (`conftest`) so no test can
    spend the real one - the application ledger writes on `app.db`'s engine,
    which is the *development* database. These tests need it on, so they turn it
    on explicitly and inject a ledger bound to the test engine with a scope no
    other test shares. Both halves matter: without the injection this module
    would meter against the real row.
    """
    return Settings(_env_file=None, **overrides)  # type: ignore[arg-type]


def budgeted_settings_for(**overrides: Any) -> Settings:
    """Settings with the budget ON, for the tests that inject their own ledger.

    The suite turns the project budget off globally (`conftest`) so no test can
    spend the real one: the application ledger writes on `app.db`'s engine, which
    is the *development* database. A test that needs enforcement therefore has to
    do two things together - turn it on, and inject a ledger bound to the test
    engine under a scope no other test shares. Turning it on without injecting
    would meter against the real row.
    """
    base: dict[str, Any] = {
        "llm_project_budget_enabled": True,
        # **Enforcement is off by default now** - a deliberate development
        # decision, see `Settings.llm_budget_enforced`. Every test in this module
        # is about what happens when a ceiling *refuses*, so each one turns
        # enforcement back on explicitly. That is also the clearest statement of
        # the invariant: with it off, none of these refusals happen at all, which
        # `test_nothing_refuses_when_enforcement_is_off` pins directly.
        "llm_budget_enforced": True,
        "llm_project_max_cost_inr": 400.0,
        "llm_project_max_calls": 1_000,
        "llm_project_max_output_tokens": 5_000_000,
    }
    return Settings(_env_file=None, **(base | overrides))  # type: ignore[arg-type]


@pytest.fixture
def factory(db_engine: sa.Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=db_engine, expire_on_commit=False)


@pytest.fixture
def seeded(factory: sessionmaker[Session]) -> Iterator[tuple[uuid.UUID, list[Any]]]:
    """A committed project of 130 prose segments, so batching is live.

    Committed rather than rolled back for the reason the batching module's own
    fixture gives: a checkpoint has to outlive the reconstruction's transaction,
    which is half of what is under test here.
    """
    from app.models import Project, Website
    from app.models.document import Document
    from app.models.document import SourceSegment as SourceSegmentRow

    segments = doc_segments(SEGMENT_COUNT, document_id=uuid.uuid4())
    with factory() as session:
        website = Website(name=f"doc {uuid.uuid4().hex[:8]}", base_url="https://example.test")
        project = Project(website=website, name="long document")
        session.add(project)
        session.flush()
        document = Document(
            project_id=project.id,
            filename="specification.txt",
            source_type="text",
            storage_path="inline://test/specification.txt",
            metadata_={},
        )
        session.add(document)
        session.flush()
        for segment in segments:
            session.add(
                SourceSegmentRow(
                    document_id=document.id,
                    segment_id=segment.segment_id,
                    text=segment.text,
                    source_type="text",
                    ordinal=segment.ordinal,
                    metadata_={},
                )
            )
        session.commit()
        project_id = project.id

    yield project_id, segments

    purge_project(factory, project_id)


def planned_batches(segments: list[Any]) -> int:
    return len(plan_document_batches(segments, max_segments=60, max_chars=24_000, overlap=2))


def spend_the_budget(engine: sa.Engine, scope: str, *, leaving: float) -> None:
    """Put the ledger in the state the real failure was in: nearly exhausted.

    Written directly rather than by making calls, because the point is the
    *starting* state - and the real row got there over three weeks and 287
    calls, which no test should reproduce.
    """
    table = LLMBudgetLedger.__table__
    with engine.begin() as connection:
        connection.execute(table.insert().values(scope=scope))
        connection.execute(
            table.update()
            .where(table.c.scope == scope)
            .values(calls_made=287, cost_inr=400.0 - leaving)
        )


# --- the plan is priced before the first call -------------------------------------


def test_a_run_that_cannot_afford_its_whole_plan_makes_no_call_at_all(
    factory: sessionmaker[Session],
    seeded: tuple[uuid.UUID, list[Any]],
    db_engine: sa.Engine,
) -> None:
    """The regression for the CampusOne failure, in the state it happened in.

    ₹3.80 left, three batches to ask and a navigation call to follow. Before,
    this bought one batch and then stopped. Now nothing is asked, nothing is
    billed, and the refusal says so.
    """
    project_id, segments = seeded
    scope = f"test-{uuid.uuid4().hex[:12]}"
    spend_the_budget(db_engine, scope, leaving=3.8037)
    settings = budgeted_settings_for(llm_budget_scope=scope, llm_project_max_cost_inr=400.0)
    provider = FakeProvider(*batch_answers(segments))

    with factory() as session:
        service = FlowReconstructionService(
            provider=provider,
            settings=settings,
            checkpoint_store=CheckpointStore(factory),
            ledger=ProjectBudgetLedger(settings=settings, engine=db_engine, scope=scope),
        )
        with pytest.raises(BudgetExceededError) as exc:
            service.reconstruct(session, project_id=project_id)

    assert provider.calls == [], "not one call was made"
    details = exc.value.details
    assert details["stage"] == "budget_preflight"
    assert details["nothing_was_spent"] is True
    assert details["planned_calls"] == planned_batches(segments) + 1, "batches plus navigation"
    assert details["planned_worst_case_cost"] > details["budget_remaining"]

    # And nothing was half-built: no checkpoint, no flow version.
    assert CheckpointStore(factory).load_for_project(project_id) == []


def test_a_run_that_can_afford_its_plan_proceeds_and_records_the_estimate(
    factory: sessionmaker[Session],
    seeded: tuple[uuid.UUID, list[Any]],
    db_engine: sa.Engine,
) -> None:
    """The estimate is kept on the run whether or not it refused.

    "This plan was priced at X against Y remaining" is the number an operator
    needs *afterwards* too - it is how the next run's budget gets decided.
    """
    project_id, segments = seeded
    scope = f"test-{uuid.uuid4().hex[:12]}"
    settings = budgeted_settings_for(llm_budget_scope=scope, llm_project_max_cost_inr=400.0)

    with factory() as session:
        service = FlowReconstructionService(
            provider=FakeProvider(*batch_answers(segments)),
            settings=settings,
            checkpoint_store=CheckpointStore(factory),
            ledger=ProjectBudgetLedger(settings=settings, engine=db_engine, scope=scope),
        )
        response = service.reconstruct(session, project_id=project_id)
        run = session.get(ProcessingRun, response.processing_run_id)
        assert run is not None
        preflight = (run.input_summary or {}).get("budget_preflight")

    assert preflight is not None
    assert preflight["fits"] is True
    assert preflight["planned_calls"] == planned_batches(segments) + 1
    assert preflight["cost_basis"] == "application_estimated_not_provider_billed"


def test_the_plan_prices_only_the_batches_it_will_actually_ask(
    factory: sessionmaker[Session],
    seeded: tuple[uuid.UUID, list[Any]],
    db_engine: sa.Engine,
) -> None:
    """A resumption is affordable *because* the earlier work survived.

    Pricing reusable batches would refuse exactly the runs that should be
    cheapest, and would make checkpointing pointless for budget purposes.
    """
    project_id, segments = seeded
    answers = batch_answers(segments)
    scope = f"test-{uuid.uuid4().hex[:12]}"
    settings = budgeted_settings_for(llm_budget_scope=scope, llm_project_max_cost_inr=400.0)
    ledger = ProjectBudgetLedger(settings=settings, engine=db_engine, scope=scope)

    # First run: batch 0 completes, batch 1 fails. Its checkpoint survives.
    with factory() as session:
        failing = FlowReconstructionService(
            provider=FakeProvider(answers[0], LLMError("the provider gave up")),
            settings=settings,
            checkpoint_store=CheckpointStore(factory),
            ledger=ledger,
        )
        with pytest.raises(LLMError):
            failing.reconstruct(session, project_id=project_id)

    total = planned_batches(segments)
    with factory() as session:
        resumed = FlowReconstructionService(
            provider=FakeProvider(*answers[1:]),
            settings=settings,
            checkpoint_store=CheckpointStore(factory),
            ledger=ledger,
        )
        response = resumed.reconstruct(session, project_id=project_id)
        run = session.get(ProcessingRun, response.processing_run_id)
        assert run is not None
        preflight = (run.input_summary or {}).get("budget_preflight")

    assert preflight is not None
    # One batch fewer than the plan, plus the navigation call: the reused batch
    # is not priced because it is not asked.
    assert preflight["planned_calls"] == (total - 1) + 1


def test_preflight_off_restores_call_by_call_admission(
    factory: sessionmaker[Session],
    seeded: tuple[uuid.UUID, list[Any]],
    db_engine: sa.Engine,
) -> None:
    """The escape hatch behaves exactly as the old code did: pay, then stop.

    Pinned because it is the comparison that makes the default worth having -
    with preflight off, the same budget buys part of a flow and then refuses.
    """
    project_id, segments = seeded
    scope = f"test-{uuid.uuid4().hex[:12]}"
    settings = budgeted_settings_for(
        llm_budget_scope=scope,
        llm_preflight_enabled=False,
        # Just over two calls' worth: enough to buy part of the document and
        # not enough to finish it, which is the state the real run ended in.
        llm_project_max_cost_inr=11.0,
    )
    # Answers that cost what a real batch costs, so the ledger actually fills.
    # The default fake usage is a few hundred tokens, and a budget that cheap
    # calls never exhaust cannot demonstrate a mid-run refusal.
    fake = FakeProvider(
        *batch_answers(segments),
        usage=LLMUsage(input_tokens=1_200, output_tokens=15_000),
    )
    ledger = ProjectBudgetLedger(settings=settings, engine=db_engine, scope=scope)
    # **Wrapped exactly as `app.llm.factory` wraps a real provider.** Per-call
    # admission lives at that seam, not in the service, so a bare fake would
    # bypass the very guard this test is about - and the point here is what
    # happens when the plan-level guard is off and only the seam is left.
    provider = BudgetedProvider(fake, ledger)

    with factory() as session:
        service = FlowReconstructionService(
            provider=provider,
            settings=settings,
            checkpoint_store=CheckpointStore(factory),
            ledger=ledger,
        )
        with pytest.raises(BudgetExceededError) as exc:
            service.reconstruct(session, project_id=project_id)

    assert fake.calls, "with preflight off, money is spent before the refusal"
    assert exc.value.details["stage"] == "project_budget", "a mid-run refusal, not a plan one"
    assert exc.value.details["level"] == "deployment"
    # The shape of the original failure: part of the document reconstructed and
    # checkpointed, the rest unaffordable.
    saved = CheckpointStore(factory).load_for_project(project_id)
    completed = [c for c in saved if c.status is ChunkStatus.COMPLETED]
    assert completed, "paid work was done before the refusal"
    assert len(completed) < planned_batches(segments), "and the document is unfinished"


# --- per-purpose output ceilings for the document stages --------------------------


def test_each_document_stage_has_its_own_ceiling() -> None:
    """The lever that was missing.

    Both document stages ran on the global `llm_max_output_tokens`, which is
    also what the reservation prices - so the only way to make a batch cheaper
    was to make every other purpose cheaper too.
    """
    settings = settings_for()
    limits = _document_call_limits(settings)

    assert set(limits) == {
        DOCUMENT_STAGE1_PURPOSE,
        DOCUMENT_STAGE1_REPAIR_PURPOSE,
        DOCUMENT_STAGE2_PURPOSE,
        DOCUMENT_STAGE2_REPAIR_PURPOSE,
    }
    assert limits[DOCUMENT_STAGE1_PURPOSE].max_output_tokens == (
        settings.flow_document_screens_max_output_tokens
    )
    assert limits[DOCUMENT_STAGE2_PURPOSE].max_output_tokens == (
        settings.flow_document_navigation_max_output_tokens
    )
    # A repair is the same work asked again, so it shares its stage's ceiling.
    assert limits[DOCUMENT_STAGE1_REPAIR_PURPOSE] == limits[DOCUMENT_STAGE1_PURPOSE]
    assert limits[DOCUMENT_STAGE2_REPAIR_PURPOSE] == limits[DOCUMENT_STAGE2_PURPOSE]


def test_the_document_defaults_change_nothing_about_the_request_itself() -> None:
    """The output ceilings are additive; the repair budget is not, on purpose.

    The document stages already ran at 16,000 with no thinking configuration, and
    they still do - so nothing about what is *sent* changes until an operator
    lowers one. What did change deliberately is the repair budget: one re-ask
    instead of the global zero, because a draft rejected for having no actions is
    recoverable and was previously fatal.
    """
    settings = settings_for()
    limits = _document_call_limits(settings)

    for value in limits.values():
        assert value.max_output_tokens == settings.llm_max_output_tokens
        assert value.thinking_level is None
        assert value.repair_attempts == settings.flow_document_repair_attempts == 1

    # And the global setting is untouched, so every other stage still fails fast.
    assert settings.flow_repair_attempts == 0


def test_lowering_one_stage_reaches_the_provider_and_nothing_else(
    factory: sessionmaker[Session], seeded: tuple[uuid.UUID, list[Any]]
) -> None:
    """A configured ceiling has to arrive at the request to be worth anything."""
    project_id, segments = seeded
    settings = settings_for(
        flow_document_screens_max_output_tokens=9_000,
        flow_document_screens_thinking_level="low",
        flow_document_navigation_max_output_tokens=11_000,
    )

    with factory() as session:
        service = FlowReconstructionService(
            provider=FakeProvider(*batch_answers(segments)),
            settings=settings,
            checkpoint_store=CheckpointStore(factory),
        )
        service.reconstruct(session, project_id=project_id)
        calls = list(service.provider.calls)  # type: ignore[attr-defined]

    screens = [call for call in calls if call.purpose == DOCUMENT_STAGE1_PURPOSE]
    navigation = [call for call in calls if call.purpose == DOCUMENT_STAGE2_PURPOSE]
    assert screens and navigation
    assert all(call.max_output_tokens == 9_000 for call in screens)
    assert all(call.thinking_level == "low" for call in screens)
    assert all(call.max_output_tokens == 11_000 for call in navigation)
    assert all(call.thinking_level is None for call in navigation)


# --- what kind of failure it was --------------------------------------------------


def test_the_five_kinds_of_failure_are_distinguishable() -> None:
    """Five outcomes reached a failed run as one `AppError` with a message.

    They call for opposite responses: a truncation is not retryable and a budget
    refusal is not a provider fault, so a run that cannot say which it was sends
    someone to the wrong place.
    """
    from app.core.errors import CompletenessError, TraceabilityError

    assert classify_failure(BudgetExceededError("no", details={})) == BUDGET_REFUSED
    assert (
        classify_failure(LLMError("cut off", details={"stop_reason": "MAX_TOKENS"}))
        == OUTPUT_TRUNCATED
    )
    assert classify_failure(LLMError("502", details={"status_code": 502})) == PROVIDER_ERROR
    assert (
        classify_failure(LLMError("bad output", details={"problems": ["x"]})) == VALIDATION_FAILED
    )
    assert classify_failure(TraceabilityError("untraceable", details={})) == VALIDATION_FAILED
    assert classify_failure(CompletenessError("incomplete", problems=[])) == VALIDATION_FAILED


def test_a_refused_call_is_recorded_as_having_cost_nothing() -> None:
    """The question an operator asks of a failed run: did that cost me anything?"""
    assert failure_details(BudgetExceededError("no", details={}))["billed"] is False
    truncated = failure_details(LLMError("cut", details={"stop_reason": "MAX_TOKENS"}))
    assert truncated["billed"] is True, "a truncated answer was generated and billed"
    unknown = failure_details(LLMError("timeout", details={}))
    assert unknown["billed"] is None, "an unknown outcome is not a claim either way"


def test_a_failed_batch_records_which_kind_of_failure_it_was(
    factory: sessionmaker[Session],
    seeded: tuple[uuid.UUID, list[Any]],
    db_engine: sa.Engine,
) -> None:
    """On the checkpoint, beside the existing two-value `failure_kind`.

    Additive: the resume path still reads `failure_kind`, and the finer reason
    sits next to it rather than widening a vocabulary other code depends on.
    """
    project_id, segments = seeded
    answers = batch_answers(segments)

    with factory() as session:
        service = FlowReconstructionService(
            provider=FakeProvider(
                answers[0], LLMError("cut off", details={"stop_reason": "MAX_TOKENS"})
            ),
            settings=settings_for(),
            checkpoint_store=CheckpointStore(factory),
        )
        with pytest.raises(LLMError) as exc:
            service.reconstruct(session, project_id=project_id)

    assert exc.value.details["failure_kind"] == "execution_failed", "unchanged"
    assert exc.value.details[FAILURE_REASON] == OUTPUT_TRUNCATED, "and now also precise"

    saved = CheckpointStore(factory).load_for_project(project_id)
    failed = [c for c in saved if c.status is ChunkStatus.FAILED]
    assert failed, "the failed batch was recorded"


# --- the shape of the mini-PDF smoke test -----------------------------------------


@pytest.fixture
def small_document(factory: sessionmaker[Session]) -> Iterator[tuple[uuid.UUID, list[Any]]]:
    """A 31-segment document: the shape `CampusOne_Mini_E2E_Test_Spec.pdf` has.

    Measured from the file itself, parsed offline: 3 pages, 6,385 characters, 31
    segments after segmentation. Below `flow_document_batch_max_segments` (60),
    so it takes the single-call document path - which is the path the smoke test
    will actually exercise, and the reason that path was given a preflight too.
    """
    from app.models import Project, Website
    from app.models.document import Document
    from app.models.document import SourceSegment as SourceSegmentRow

    segments = doc_segments(31, document_id=uuid.uuid4())
    with factory() as session:
        website = Website(name=f"mini {uuid.uuid4().hex[:8]}", base_url="https://example.test")
        project = Project(website=website, name="mini specification")
        session.add(project)
        session.flush()
        document = Document(
            project_id=project.id,
            filename="CampusOne_Mini_E2E_Test_Spec.pdf",
            source_type="pdf",
            storage_path="inline://test/mini.pdf",
            metadata_={},
        )
        session.add(document)
        session.flush()
        for segment in segments:
            session.add(
                SourceSegmentRow(
                    document_id=document.id,
                    segment_id=segment.segment_id,
                    text=segment.text,
                    source_type="pdf",
                    ordinal=segment.ordinal,
                    metadata_={},
                )
            )
        session.commit()
        project_id = project.id

    yield project_id, segments

    purge_project(factory, project_id)


def test_a_document_this_size_is_two_calls_and_both_are_priced_first(
    factory: sessionmaker[Session],
    small_document: tuple[uuid.UUID, list[Any]],
    db_engine: sa.Engine,
) -> None:
    """The smoke-test path: one screens call, one navigation call, priced together.

    Affording the first and being refused the second leaves the same
    half-finished reconstruction the batched path's preflight exists to prevent,
    just smaller - so the single-call path is priced the same way.
    """
    project_id, segments = small_document
    scope = f"test-{uuid.uuid4().hex[:12]}"
    settings = budgeted_settings_for(llm_budget_scope=scope)
    provider = FakeProvider(*batch_answers(segments))

    with factory() as session:
        service = FlowReconstructionService(
            provider=provider,
            settings=settings,
            checkpoint_store=CheckpointStore(factory),
            ledger=ProjectBudgetLedger(settings=settings, engine=db_engine, scope=scope),
        )
        response = service.reconstruct(session, project_id=project_id)
        run = session.get(ProcessingRun, response.processing_run_id)
        assert run is not None
        preflight = (run.input_summary or {}).get("budget_preflight")

    assert planned_batches(segments) == 1, "below the batch bound, so a single call"
    assert preflight is not None
    assert preflight["planned_calls"] == 2, "screens and navigation"
    assert preflight["fits"] is True


def test_a_run_ceiling_is_what_actually_caps_the_smoke_test(
    factory: sessionmaker[Session],
    small_document: tuple[uuid.UUID, list[Any]],
    db_engine: sa.Engine,
) -> None:
    """The mechanism behind a spend target, as opposed to an estimate of one.

    A target of "about 50" is not enforceable from a PDF's size - what the
    application can enforce is a ceiling. `LLM_MAX_COST_INR_PER_RUN` is checked
    against the whole plan before the first call, so a run whose plan exceeds it
    is refused outright rather than discovered to be expensive afterwards.
    """
    project_id, segments = small_document
    scope = f"test-{uuid.uuid4().hex[:12]}"

    # Generous enough for the plan: it proceeds.
    roomy = budgeted_settings_for(llm_budget_scope=scope, llm_max_cost_inr_per_run=25.0)
    with factory() as session:
        service = FlowReconstructionService(
            provider=FakeProvider(*batch_answers(segments)),
            settings=roomy,
            checkpoint_store=CheckpointStore(factory),
            ledger=ProjectBudgetLedger(settings=roomy, engine=db_engine, scope=scope),
        )
        assert service.reconstruct(session, project_id=project_id) is not None

    # Tighter than the plan's worst case: refused, with nothing asked.
    tight = budgeted_settings_for(
        llm_budget_scope=f"test-{uuid.uuid4().hex[:12]}", llm_max_cost_inr_per_run=2.0
    )
    provider = FakeProvider(*batch_answers(segments))
    with factory() as session:
        service = FlowReconstructionService(
            provider=provider,
            settings=tight,
            checkpoint_store=CheckpointStore(factory),
            ledger=ProjectBudgetLedger(
                settings=tight, engine=db_engine, scope=tight.llm_budget_scope
            ),
        )
        with pytest.raises(BudgetExceededError) as exc:
            service.reconstruct(session, project_id=project_id)

    assert provider.calls == []
    assert exc.value.details["level"] == "run"
    assert exc.value.details["stage"] == "budget_preflight"


def test_the_reconstruction_entry_point_opens_a_budget_context(
    factory: sessionmaker[Session], small_document: tuple[uuid.UUID, list[Any]]
) -> None:
    """Every call a run makes is attributed, without the stage knowing it.

    The project id and the run ceiling travel out of band, so what makes them
    apply is the service opening a context around the whole dispatch - not any
    individual stage remembering to. If this regressed, every level below the
    deployment total would silently stop applying to this path, and the only
    symptom would be a budget that no longer refuses.
    """
    from app.llm.context import current_budget_context

    project_id, segments = small_document
    seen: list[Any] = []
    answers = batch_answers(segments)

    def record(**_: Any) -> Any:
        context = current_budget_context()
        seen.append((context.project_id if context else None, context.stage if context else None))
        return answers[len(seen) - 1]

    with factory() as session:
        service = FlowReconstructionService(
            provider=FakeProvider(record, record),
            settings=settings_for(),
            checkpoint_store=CheckpointStore(factory),
        )
        service.reconstruct(session, project_id=project_id)

    assert seen, "the provider was called"
    assert all(entry == (project_id, "flow_reconstruction") for entry in seen), seen
