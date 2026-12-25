"""Test generation service (M5).

The DB-aware orchestration layer::

    approved FlowVersion + its own cited SourceSegments
      -> prompt -> LLM -> TestSuite
      -> size and case shape -> traceability -> screen references
      -> TestCaseVersion -> ProcessingRun.test_case_version_id

The service decides *how* the workflow runs; the model decides *what* the suite
contains. Nothing here re-implements prompt assembly (`app.testgen.prompt`),
the traceability rules (`app.testgen.traceability`) or version promotion
(`app.testgen.versioning`) — those stay pure, or artifact-generic, and are
orchestrated from here. The shape of this module deliberately follows
`app.flow.service`, which is left untouched: same lifecycle, same audit rows,
same bounded-repair idea, same transaction discipline.

**The gate is an approval record, not a project status.** A suite may only be
generated from a flow a human signed off, and the only durable statement that
this happened is a row in `approval_records`. `projects.status` is *not* used:
nothing in the codebase ever writes `flow_approved`, so a status gate would
reject every real project. Resolving "which flow is approved" is delegated to
`app.flow.approval_service.FlowApprovalService.approved_flow`, unmodified, so
there is exactly one definition of it — including its rule that the approved
flow is **not necessarily the current one**: a project may have been edited or
regenerated since, and what tests are written against is what was signed off.

**Bounded repair, and single-call by default.** `MAX_REPAIR_ATTEMPTS` is 1 and
is a module constant rather than a setting, so the bound cannot be raised into
a loop by configuration; the retry is a plain `range`, never an open loop. But
a repair is also only *attempted* when the run budget can still afford a call.
`Settings.testgen_max_provider_calls_per_run` defaults to **2** — the initial
call plus that one repair. Setting it to 1 disables repair: generation is then
single-call, and a saved draft is not resumed either, because resuming *is* a
repair call (see `_resumable_draft`).

**What is never repaired**, whatever the budget allows:

* a suite over its size or case-shape caps (`TestSuiteSizeError`) — it is
  evidence the model was already writing too much, and the repair prompt is
  larger than the original;
* a suite that is not executable as written (`TestSuiteQualityError`) — the
  defects are judgement failures spread across the suite rather than one wrong
  field, so a re-ask is a second full-price generation with no reason to do
  better;
* a `MAX_TOKENS` truncation, an auth failure, a rate limit, a timeout, a
  refusal — nothing about the artifact is wrong, or nothing a re-ask fixes.

That list is not theoretical. A real run produced an over-cap suite on a
16,000-token call, was sent into a repair, and the repair hit `MAX_TOKENS` at
15,985 — two full-price generations for no artifact. `_check_size` runs before
every repairable gate precisely so that cannot recur.

**Budget, twice.** `app.flow.budget.RunBudget` is consulted immediately before
every provider call and aborts rather than calling, so a run cannot overspend
its own ceiling; and the provider returned by `app.llm.get_provider` is already
wrapped in `BudgetedProvider`, so the same call also draws on the project-wide
ledger. Neither is re-implemented here.

**Transactions.** Like `app.flow.service` and `app.ingestion.service`, this
module flushes and never commits: the caller owns the transaction. A failed
generation therefore leaves nothing behind unless the caller chooses to keep
it — which is why `_fail_run` records the failure *on the run* before raising,
so a caller that does commit has the diagnosis, and a test can read it without
one.

**Project status is not touched.** M3 moves a project to `flow_review` when it
finishes; the test-generation equivalent would be `tests_review`, and status
handling is explicitly out of scope here. No code in this module assigns
`Project.status`.
"""

import json
import logging
import uuid
from collections import Counter
from collections.abc import Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, ClassVar

import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.artifacts.traceability import TraceabilityReport as TracedReport
from app.config import Settings, get_settings
from app.core.authorship import ai_author
from app.core.errors import (
    AppError,
    BudgetExceededError,
    LLMError,
    TestSuiteQualityError,
    TestSuiteSizeError,
    TestSuiteValidationError,
    TraceabilityError,
)
from app.flow.approval_service import FlowApprovalService
from app.flow.budget import RunBudget
from app.flow.continuation import (
    CollectionSpec,
    ContinuationContract,
    ContinuationState,
    continuation_fingerprint,
    run_with_continuation,
)
from app.flow.failures import failure_details
from app.flow.schemas import (
    LLMCallSummary,
    RunStatus,
    TokenUsage,
    TraceabilityReport,
)
from app.flow.scope import segment_payload
from app.flow.telemetry import CallTelemetry, append_call_telemetry
from app.llm.base import REPAIRABLE_OUTPUT, LLMImagePart, LLMProvider, LLMResult

_ACTIVE_FEEDBACK_IMAGES: ContextVar[tuple[LLMImagePart, ...]] = ContextVar(
    "testgen_active_feedback_images", default=()
)
from app.llm.context import budget_context
from app.llm.ledger import PlannedCall
from app.llm.pricing import Pricing, estimate_text_tokens
from app.models.document import Document, SourceSegment
from app.models.enums import ArtifactOrigin, LLMCallStatus, ProcessingRunStatus
from app.models.llm_call import LLMCall
from app.models.processing import ProcessingRun
from app.models.project import Project
from app.schemas.flow import Flow
from app.schemas.source import SourceSegment as SourceSegmentSchema
from app.schemas.testing import TestSuite
from app.testgen.capture import (
    RejectedSuite,
    sanitized_diagnostic,
    write_rejected_suite,
)
from app.testgen.coverage import (
    CoveragePolicy,
    audit_coverage,
)
from app.testgen.drafts import (
    ResumableDraft,
    draft_fingerprint,
    load_resumable_draft,
    save_rejected_draft,
)
from app.testgen.environment import (
    EnvironmentContract,
    extract_environment_contract,
)
from app.testgen.executability import repair_executability
from app.testgen.flow_pin import CATALOGUE_KEY
from app.testgen.prompt import (
    DIRECTIVES_HEADING,
    PROMPT_VERSION,
    PromptContext,
    SuiteLimits,
    TestGenPrompt,
    build_coverage_gap_prompt,
    build_suite_continuation_prompt,
    build_test_suite_prompt,
    build_test_suite_repair_prompt,
)
from app.testgen.quality import (
    QualityProblem,
    Severity,
    behaviour_coverage_warnings,
    check_quality,
    review_warnings,
)
from app.testgen.quality import problem_lines as quality_problem_lines
from app.testgen.references import (
    build_additions_model,
    build_generated_suite_model,
    reference_policy,
)
from app.testgen.schemas import (
    CoverageScopeReport,
    GeneratedTestSuite,
    GenerateTestsResponse,
    QualityWarning,
    TestGenPreflight,
)
from app.testgen.selection import CoverageScope, partition_screens, scope_flow_to_screens
from app.testgen.semantics import (
    DOWNGRADE_TO,
    claims_unsubstantiated_urgency,
    downgraded,
)
from app.testgen.source_scope import decide_source_scope
from app.testgen.traceability import Origin, check_traceability
from app.testgen.versioning import append_version, version_summary

logger = logging.getLogger(__name__)

#: `app.llm.context.budget_context(stage=...)` for this service, so a refusal
#: names the workflow that was refused rather than one purpose inside it.
GENERATION_STAGE = "test_generation"

#: Recorded in `llm_calls.purpose` for the initial generation.
PURPOSE = "test_generation"

#: Recorded in `llm_calls.purpose` for the repair, so repair spend separates
#: from initial generation with a plain GROUP BY.
REPAIR_PURPOSE = "test_generation_repair"

#: Where a part-way suite continuation is checkpointed. Its own purpose, so a
#: stored continuation never collides with `app.testgen.drafts`' saved draft -
#: the two are different things: a draft is a *complete* suite that failed
#: validation and can be repaired, a continuation is an *incomplete* one that
#: still has cases to come.
CONTINUATION_PURPOSE = "test_generation_continuation"

#: The bounded pass that asks for the evidence nothing covers yet. A third
#: purpose rather than a second repair, because it is a different request: a
#: repair fixes what is wrong with the cases that exist, and this adds cases
#: for evidence that has none. Separating them keeps the audit log able to say
#: which kind of call a run spent its money on.
COVERAGE_PURPOSE = "test_generation_coverage"

#: Exactly one repair round. **Deliberately a constant, not a setting.** The
#: requirement is a hard bound, and a configurable bound is one an operator can
#: raise to something unbounded; `Settings.flow_repair_attempts` governs the
#: flow path and is not read here. Two provider calls is therefore the most a
#: generation can ever make, which is what `testgen_max_provider_calls_per_run`
#: defaults to.
MAX_REPAIR_ATTEMPTS = 1

#: Test generation's continuation contract: both case lists, each keyed by
#: `test_id`, which `TestSuite` already enforces unique across the whole suite.
#:
#: **Why generation needs this at all.** A suite is the largest single output in
#: the system, and the failure is on record: on 2026-10-23 the generation went
#: out at 40,000 tokens, the repair at 16,000, and the repair truncated at
#: 15,983 - unrecoverable the moment it was sent, with every case it had
#: written discarded. Finishing in parts is what turns that into a run that
#: completes.
#:
#: `developer` is an `also` rather than a `secondary_collection` because it
#: carries identities of its own: a secondary is unioned by value, which
#: de-duplicates an exact repeat and would silently accept a *revised* case
#: under an id already held.
SUITE_CONTINUATION = ContinuationContract(
    collection="qa",
    identity_fields=("test_id",),
    item_label="test case",
    also=(
        CollectionSpec(name="developer", identity_fields=("test_id",), item_label="developer case"),
    ),
)

#: How many problem lines reach `processing_runs.error_details`. The repair
#: prompt gets all of them; stored diagnostics get a bounded sample, for the
#: reason `app.core.errors.CompletenessError` documents.
STORED_PROBLEM_LIMIT = 50


@dataclass(frozen=True)
class _CallLimits:
    """The output ceiling and thinking level one purpose is allowed."""

    max_output_tokens: int
    thinking_level: str


@dataclass(frozen=True)
class _ApprovedScope:
    """Everything generation needs from the database, read once.

    Built only when the gate has already passed, so a scope's existence is
    itself the statement that an approved flow was found.
    """

    project: Project
    #: The artifact a human approved — not necessarily the current version.
    flow: Flow
    flow_version_id: uuid.UUID
    flow_version_no: int
    #: The `approval_records` row that is the gate, recorded so a run says
    #: which sign-off authorised it.
    approval_id: uuid.UUID
    #: **The approved flow's own cited segments**, in catalogue order — not
    #: every segment the project owns. See `relevant_segments` on the loader.
    segments: list[SourceSegment]
    documents: list[Document]
    #: How many segments the project holds in total, for the run record. Kept
    #: so the audit says what was filtered out as well as what went in.
    project_segment_count: int
    #: What a suite generated from this scope will cover. Whole-flow unless the
    #: request named a subset of screens, in which case `flow` above is already
    #: narrowed to them - so every downstream rule, from the minimum cases per
    #: screen to traceability, judges the suite against what was actually asked
    #: for and nothing has to be special-cased for a partial request.
    #: `None` means the whole flow, resolved by the `coverage_scope` property
    #: below. A default rather than a required field so that any existing
    #: construction of this scope - in a test, say - keeps meaning what it meant.
    coverage: CoverageScope | None = None
    #: Test-relevant segments the approved flow does **not** cite, admitted by
    #: `app.testgen.source_scope` when
    #: `TESTGEN_INCLUDE_TEST_RELEVANT_SEGMENTS` is on. They constrain which
    #: tests to write and what not to invent; they are never evidence of
    #: application behaviour, and they widen neither `flow` nor its screen set.
    #: Empty by default, which is the previous behaviour exactly.
    directives: list[SourceSegment] = field(default_factory=list)
    #: Uncited segments carrying test-ENVIRONMENT evidence, admitted by
    #: `app.testgen.environment_scope`: seeded data, documented simulations,
    #: identifier conventions. They state how a test can be *set up* and carry
    #: no application behaviour - a segment in a `FLOW_OWED` role is refused -
    #: so they widen neither `flow` nor its screen set. Empty by default, which
    #: is the previous behaviour exactly.
    environment_segments: list[SourceSegment] = field(default_factory=list)
    #: Why each admitted segment is in the request and how many were left out,
    #: for the run record and the response. `None` when the scope was built
    #: without the decision - a test constructing one directly, say.
    source_scope: dict[str, Any] | None = None

    @property
    def coverage_scope(self) -> CoverageScope:
        """What a suite from this scope covers: whole-flow unless narrowed."""
        return self.coverage if self.coverage is not None else CoverageScope.whole(self.flow)

    @property
    def allowed_segment_ids(self) -> frozenset[str]:
        """Every segment ID a generated test may cite.

        The catalogue the prompt showed, and nothing else. Traceability rule 1
        tells the model to cite only what the catalogue lists, so validating
        against a wider set would accept a citation the prompt forbade — and a
        citation to a segment the approved flow never used is evidence the
        model went outside the flow it was asked to test, which is exactly what
        narrowing the scope exists to prevent.

        **Directives are part of the catalogue, and that is not a loosening.**
        A case written because the document asked for unit coverage of a
        validation should be able to cite the segment that asked. What keeps
        the scope tight is not the size of this set but what the extra members
        *are*: segments classified as test constraints or negative scope, which
        cannot describe a screen, an element or an action. Everything that
        bounds the suite to the approved flow — the closed screen set, the
        coverage gate, `_check_against_flow` — reads `flow`, not this.
        """
        return frozenset(
            row.segment_id for row in (*self.segments, *self.directives, *self.environment_segments)
        )

    @property
    def segment_payloads(self) -> list[SourceSegmentSchema]:
        """The segments as the pure prompt layer sees them, in catalogue order."""
        return [_segment_payload(row) for row in self.segments]

    @property
    def directive_payloads(self) -> list[SourceSegmentSchema]:
        """The directive segments, in the same catalogue order."""
        return [_segment_payload(row) for row in self.directives]

    @property
    def environment_payloads(self) -> list[SourceSegmentSchema]:
        """The environment-evidence segments, in the same catalogue order."""
        return [_segment_payload(row) for row in self.environment_segments]

    @property
    def environment_contract(self) -> EnvironmentContract:
        """What the source establishes about test setup, from the citable set.

        **Read from `segments` *and* `directives`, and from nothing else.**
        Every fact the prompt quotes carries a `segment_id`, the prompt tells
        the model to cite it, and `citable_segment_ids` above is exactly
        `segments + directives` — so sourcing the contract from a wider
        catalogue would put IDs in front of the model that the traceability
        gate is about to refuse.

        That restriction has a real cost, and it is the honest one. The
        CampusOne specification states its environment in sections the approved
        flow does not cite: `seg_1b36be_0021` (pre-seeded fictional users) and
        `seg_1b36be_0120` (test accounts are seeded) reach the catalogue only
        when `TESTGEN_INCLUDE_TEST_RELEVANT_SEGMENTS` admits them as
        directives. With the policy off, the contract holds whatever the flow
        happened to cite — BR-03 among it — and the section says so rather than
        implying more.
        """
        return extract_environment_contract(
            [*self.segments, *self.directives, *self.environment_segments]
        )


@dataclass(frozen=True)
class _Validation:
    """What the gates concluded: the traceability report, and what they warned.

    Two halves because they are answered differently. The report is part of the
    contract a caller is given; the warnings are findings the gate could not
    prove, which travel with the suite instead of blocking it.
    """

    report: TracedReport
    warnings: list[QualityProblem]
    #: What the suite covers of the eligible evidence, counted from validated
    #: citations. `None` only for a hand-built `_Validation` in a test.
    coverage: Any = None


@dataclass(frozen=True)
class _Attempt:
    """The provider calls that produced a suite every validator accepted."""

    suite: TestSuite
    results: tuple[LLMResult[Any], ...]
    report: TracedReport
    attempts_used: int
    #: Findings that did not block this run. Carried here rather than
    #: recomputed by the caller, because the gate that found them is the one
    #: holding the evidence they were judged against.
    warnings: tuple[QualityProblem, ...] = ()
    #: What the accepted suite covers of the eligible evidence. `None` only
    #: where a caller built an attempt without running the gates.
    coverage: Any = None

    @property
    def result(self) -> LLMResult[Any]:
        """The final call, which names the provider and model that answered."""
        return self.results[-1]

    @property
    def usage_tokens(self) -> TokenUsage:
        """Token usage summed across every call this generation made."""
        return TokenUsage(
            input_tokens=sum(r.usage.input_tokens for r in self.results),
            output_tokens=sum(r.usage.output_tokens for r in self.results),
            cache_read_input_tokens=sum(r.usage.cache_read_input_tokens for r in self.results),
            cache_creation_input_tokens=sum(
                r.usage.cache_creation_input_tokens for r in self.results
            ),
        )

    @property
    def latency_ms(self) -> int | None:
        known = [r.latency_ms for r in self.results if r.latency_ms is not None]
        return sum(known) if known else None


class TestGenerationService:
    """Generates, validates and persists one immutable `TestCaseVersion`.

    Stateless between calls apart from the per-run budget. The provider is
    resolved through `app.llm.get_provider`, lazily, so constructing the
    service needs no API key — and `provider` may be injected, which is how
    every test here runs without a network.
    """

    # Not a pytest test class, despite the name.
    __test__: ClassVar[bool] = False

    def __init__(
        self,
        *,
        provider: LLMProvider | None = None,
        settings: Settings | None = None,
        approvals: FlowApprovalService | None = None,
        max_segments: int | None = None,
        limits: SuiteLimits | None = None,
        ledger: Any = None,
    ) -> None:
        self._provider = provider
        self._ledger = ledger
        #: Built lazily by `_checkpoints`, on its own session factory.
        self._checkpoint_store: Any = None
        self._settings = settings if settings is not None else get_settings()
        # The approval lookup is injectable for tests, but it is the real
        # service by default: "which flow is approved" must have one answer.
        self._approvals = approvals if approvals is not None else FlowApprovalService()
        self.max_segments = (
            max_segments if max_segments is not None else self._settings.testgen_max_segments
        )
        # The caps rule 13 states and `_check_against_flow` enforces: one set of
        # numbers, told to the model and validated against, so the prompt and
        # the gate can never disagree.
        self._limits = (
            limits
            if limits is not None
            else SuiteLimits(
                min_qa_per_screen=self._settings.testgen_min_qa_cases_per_screen,
                max_qa_per_screen=self._settings.testgen_max_qa_cases_per_screen,
                min_developer=self._settings.testgen_min_developer_cases,
                max_developer=self._settings.testgen_max_developer_cases,
                max_total=self._settings.testgen_max_total_cases,
                max_qa_steps=self._settings.testgen_max_qa_steps,
                max_developer_assertions=self._settings.testgen_max_developer_assertions,
            )
        )
        # Replaced per `generate` call, so a service used twice cannot have the
        # first run's spend starve the second, and a direct `_call_provider` in
        # a test still has a guard rather than an attribute error.
        self._budget = self._new_budget()

    @property
    def provider(self) -> LLMProvider:
        if self._provider is None:
            from app.llm.factory import get_provider

            self._provider = get_provider(self._settings)
        return self._provider

    # --- the workflow ----------------------------------------------------------

    def generate(
        self,
        session: Session,
        *,
        project_id: uuid.UUID,
        created_by: str | None = None,
        screen_ids: Sequence[str] | None = None,
        feedback_context: str | None = None,
        feedback_metadata: dict[str, Any] | None = None,
        feedback_images: Sequence[LLMImagePart] | None = None,
    ) -> GenerateTestsResponse:
        """Generate and persist one immutable `TestCaseVersion`.

        Flushes but never commits. Raises:

        * `NotFoundError` — the project does not exist, or has **no approved
          flow**. That second case is the gate: a suite is never generated from
          an unapproved flow, whatever `projects.status` says.
        * `AppError` — the approved flow's project has no source segments, or
          the catalogue exceeds `max_segments`.
        * `BudgetExceededError` — the run or the project reached its ceiling.
          Raised *before* the provider call that would have exceeded it.
        * `LLMError` — the provider failed or returned something unusable.
        * `TraceabilityError` / `TestSuiteValidationError` — the generated
          suite was still invalid after the one allowed repair.

        In every failing case **no `TestCaseVersion` is written**, and the run
        carries the diagnosis.
        """
        self._pending_failure = None
        scope = self._load_scope(session, project_id=project_id, screen_ids=screen_ids)
        self._budget = self._new_budget()

        run = self._start_run(session, scope, feedback_metadata=feedback_metadata)

        # Every call this generation makes is attributed to this project and
        # bounded by this run's own money ceiling. See `app.llm.context`: the
        # two travel out of band because the guard lives at the provider seam,
        # which cannot be asked to take them as arguments.
        img_token = _ACTIVE_FEEDBACK_IMAGES.set(tuple(feedback_images or ()))
        with budget_context(
            settings=self._settings,
            project_id=scope.project.id,
            run_id=run.id,
            stage=GENERATION_STAGE,
        ) as llm_budget:
            try:
                self._check_limits_are_satisfiable(scope)
                prompt = build_test_suite_prompt(
                    self._context(scope),
                    scope.flow,
                    scope.segment_payloads,
                    directives=scope.directive_payloads,
                    # The section rule 21 points at. Priced through the same
                    # prompt by `_preflight` below, so a run that carries it
                    # is estimated with it rather than under-estimated.
                    environment=scope.environment_contract,
                    feedback_context=feedback_context,
                    max_segments=self.max_segments,
                    limits=self._limits,
                )
                # Priced before the first call, generation and its one allowed
                # repair together: a generation that can afford to be asked but
                # not to be repaired is a generation that will fail at the gate
                # with the money already gone.
                self._preflight(run, prompt=prompt)
                attempt = self._generate_valid_suite(session, scope=scope, run=run, prompt=prompt)
                # The suite has passed every gate. If it is short of the
                # coverage policy, one bounded pass asks for the named misses
                # and merges them; otherwise this returns what it was given.
                attempt = self._fill_coverage_gaps(
                    session, scope=scope, run=run, prompt=prompt, attempt=attempt
                )
            except AppError as exc:
                # The diagnostic reference. A failed generation's
                # `processing_runs` row is rolled back with the work, so this id
                # survives only in the telemetry file `run_<id>.jsonl` and in
                # the capture filenames - and until now the response named
                # neither, so a reported failure could not be matched to the
                # record of it. `setdefault` because a nested stage may already
                # have stamped its own.
                exc.details.setdefault("run_id", str(run.id))
                self._fail_run(session, run=run, exc=exc, envelope=llm_budget.run)
                self._park_failure(run, exc.message, run.error_details)
                raise
            except Exception as exc:
                # Not an `AppError`: a database error, a coding error. The run
                # must still end `failed` rather than stay `running` for ever,
                # so the facts are parked for `record_failed_run` exactly as an
                # `AppError` is. The exception itself propagates unchanged.
                self._park_failure(
                    run,
                    "test generation failed unexpectedly",
                    {"code": "internal_error", "error_type": type(exc).__name__},
                )
                raise
            finally:
                _ACTIVE_FEEDBACK_IMAGES.reset(img_token)
            self._record_run_spend(run, llm_budget.run)

        try:
            version = append_version(
                session,
                project_id=scope.project.id,
                suite=attempt.suite,
                origin=ArtifactOrigin.AI_GENERATED,
                created_by=ai_author(created_by, attempt.result.model),
                generation_scope=scope.coverage_scope.to_dict(),
            )
            self._finish_run(session, run=run, version_id=version.id, attempt=attempt)
            session.flush()
            session.refresh(version)
        except Exception as exc:
            # The paid work succeeded but persisting it did not (a concurrent
            # version, a database error). Parked like any other failure, so the
            # run row that `_resumable_store` may already have committed is
            # finished as `failed` instead of claiming to run for ever.
            message = (
                exc.message
                if isinstance(exc, AppError)
                else ("the generated suite could not be stored")
            )
            self._park_failure(
                run, message, {"code": "persist_failed", "error_type": type(exc).__name__}
            )
            raise

        return GenerateTestsResponse(
            processing_run_id=run.id,
            status=RunStatus(run.status.value),
            test_suite_version=version_summary(version, attempt.suite),
            traceability=TraceabilityReport.from_report(attempt.report),
            quality_warnings=[
                QualityWarning(
                    path=problem.path,
                    test_id=problem.test_id,
                    kind=problem.kind,
                    detail=problem.detail,
                )
                for problem in attempt.warnings
            ],
            llm=LLMCallSummary(
                provider=attempt.result.provider,
                model=attempt.result.model,
                # Summed across calls, so a repaired run reports what it
                # actually cost rather than only its final call.
                tokens=attempt.usage_tokens,
                latency_ms=attempt.latency_ms,
            ),
            coverage_scope=CoverageScopeReport.model_validate(scope.coverage_scope.to_dict()),
            # What the suite covers of the eligible evidence, and what it does
            # not. Every figure is counted from validated citations; none of it
            # is anything the model said about itself.
            source_coverage=(
                {
                    **attempt.coverage.to_report(),
                    "policy": CoveragePolicy.from_settings(self._settings).to_dict(),
                    "meets_policy": CoveragePolicy.from_settings(self._settings).met_by(
                        attempt.coverage
                    ),
                }
                if attempt.coverage is not None
                else None
            ),
            # Which segments the generator was shown, and why. A reviewer
            # reading a suite needs to know whether it was written with the
            # document's own test targets in front of it.
            source_scope=scope.source_scope,
            budget=self._budget_report(scope, envelope=llm_budget.run),
            flow_version_id=scope.flow_version_id,
            flow_version_no=scope.flow_version_no,
        )

    @property
    def ledger(self) -> Any:
        """The budget ledger this service meters against.

        Injectable for the same reason `provider` is: the application ledger
        writes on `app.db`'s own engine - the development database - so a test
        that exercised the real one would spend the real budget. Resolved lazily
        so constructing the service opens no connection.
        """
        if self._ledger is None:
            from app.llm.ledger import get_project_ledger

            self._ledger = get_project_ledger(self._settings)
        return self._ledger

    def preflight(self, session: Session, *, project_id: uuid.UUID) -> TestGenPreflight:
        """What a generation would ask for and cost, with nothing spent.

        Deliberately a *separate* entry point rather than a flag on `generate`:
        a method that sometimes generates and sometimes does not is a method
        whose cost depends on an argument, and this one must be free to call.
        It writes nothing - no run, no version, no ledger claim - and contacts
        no provider.

        The same gate `generate` applies decides `satisfiable`, through the same
        arithmetic on the same limits, so the two cannot disagree about whether a
        request would be accepted.
        """
        scope = self._load_scope(session, project_id=project_id)
        screens = len(scope.flow.screens)
        ceiling = self._settings.testgen_max_output_tokens
        per_case = self._settings.testgen_estimated_output_tokens_per_case
        satisfiable = self._limits.satisfiable_for(screens) and self._limits.fits_output_ceiling(
            screens, max_output_tokens=ceiling, tokens_per_case=per_case
        )
        max_screens = min(
            self._limits.max_screens(),
            self._limits.max_screens_for_output(
                max_output_tokens=ceiling, tokens_per_case=per_case
            ),
        )
        # Built from the same scope the generation would use, so the directive
        # segments are in the prompt this estimate is priced from. That is the
        # whole reason the policy is readable here: turning it on lengthens the
        # prompt, which moves `estimated_cost`, and an estimate taken before the
        # switch is stale rather than merely approximate.
        prompt = build_test_suite_prompt(
            self._context(scope),
            scope.flow,
            scope.segment_payloads,
            directives=scope.directive_payloads,
            environment=scope.environment_contract,
            max_segments=self.max_segments,
            limits=self._limits,
        )
        estimate = self._estimate_plan(scope, prompt=prompt)
        subsets: list[list[str]] = []
        if not satisfiable and self._settings.testgen_allow_screen_subset and max_screens >= 1:
            subsets = [
                list(part)
                for part in partition_screens(
                    (screen.screen_id for screen in scope.flow.screens),
                    max_screens=max_screens,
                )
            ]
        from app.llm.ledger import ESTIMATED_COST_BASIS

        return TestGenPreflight(
            project_id=scope.project.id,
            flow_version_id=scope.flow_version_id,
            flow_version_no=scope.flow_version_no,
            screen_count=screens,
            screen_ids=[screen.screen_id for screen in scope.flow.screens],
            cited_segment_count=len(scope.segments),
            directive_segment_count=len(scope.directives),
            source_scope=scope.source_scope,
            # What each planned call will be sent with, read through the same
            # `_limits_for` the calls themselves use, so preflight cannot
            # disagree with the request.
            output_token_ceilings={
                PURPOSE: self._limits_for(PURPOSE).max_output_tokens,
                **(
                    {REPAIR_PURPOSE: self._limits_for(REPAIR_PURPOSE).max_output_tokens}
                    if self._settings.testgen_max_provider_calls_per_run > 1
                    else {}
                ),
            },
            satisfiable=satisfiable,
            max_screens_per_request=max_screens,
            suggested_screen_subsets=subsets,
            required_total_cases=self._limits.required_total(screens),
            max_total_cases=self._limits.max_total,
            planned_calls=estimate.calls if estimate is not None else 0,
            estimated_cost=float(estimate.worst_case_cost_inr) if estimate else 0.0,
            budget_remaining=float(estimate.remaining_inr) if estimate else 0.0,
            fits_budget=estimate.fits if estimate is not None else True,
            # Read together with `fits_budget`, which is arithmetic rather than
            # a verdict. A caller that saw only `fits_budget: false` had no way
            # to tell "this will be refused" from "this is over a ceiling that
            # refuses nothing", and stopped work that would in fact have run.
            budget_enforced=self._settings.llm_budget_enforced,
            cost_basis=ESTIMATED_COST_BASIS,
            currency=estimate.currency if estimate is not None else "INR",
        )

    def _planned_calls(self, *, prompt: TestGenPrompt) -> list[PlannedCall]:
        """The calls a generation may make, priced at the ceilings it will use.

        Generation **and** its one allowed repair. A generation that can afford
        to be asked but not to be repaired will reach the quality gate, be told
        to try again, and be refused the money to do it - with the first call
        already paid for.
        """
        estimated_input = estimate_text_tokens(
            prompt.system + prompt.user,
            chars_per_token=self._settings.llm_estimated_chars_per_token,
        )
        planned = [
            PlannedCall(
                purpose=PURPOSE,
                estimated_input_tokens=estimated_input,
                max_output_tokens=self._settings.testgen_max_output_tokens,
            )
        ]
        if self._settings.testgen_max_provider_calls_per_run > 1:
            planned.append(
                PlannedCall(
                    purpose=REPAIR_PURPOSE,
                    # A repair carries the rejected suite and the findings on top
                    # of the original prompt. Observed repairs ran 1.8-2.3x the
                    # generation's input; 2x is inside that range and errs toward
                    # refusing.
                    estimated_input_tokens=estimated_input * 2,
                    # The ceiling the repair will actually be sent with, so the
                    # preflight price is the price of the plan that runs. When
                    # the two ceilings drifted, this priced the repair at 16,000
                    # while the generation was priced at 40,000 — an estimate
                    # that was correct about a plan that could not succeed.
                    max_output_tokens=self._settings.testgen_repair_output_ceiling,
                )
            )
        return planned

    def _estimate_plan(self, scope: _ApprovedScope, *, prompt: TestGenPrompt) -> Any:
        """Price the plan without claiming anything. `None` if no ledger opens."""
        try:
            return self.ledger.estimate_plan(
                self._planned_calls(prompt=prompt),
                purpose=PURPOSE,
                project_id=scope.project.id,
                run=None,
            )
        except Exception:  # pragma: no cover - reporting must never fail a request
            logger.warning("could not estimate the generation plan", exc_info=True)
            return None

    def _check_limits_are_satisfiable(self, scope: _ApprovedScope) -> None:
        """Refuse an impossible request before spending a provider call on it.

        Two ways a request can be arithmetically impossible, and both are
        checked here, before the provider:

        * **Case count.** `max_total` is an absolute backstop while the QA
          minimum scales with the flow, so 25 screens at 5 cases each needs 125
          QA cases plus a developer case, which no 100-case suite can deliver.
        * **Response size.** The count a request demands also has to fit in one
          response. At the observed 200-350 output tokens per case, a 100-case
          suite needs 20,000-35,000 tokens against a 16,000-token ceiling - so a
          configuration could pass the first check and still be unwritable. That
          second check did not exist, and the only way to discover it was to pay
          for a truncation, which is the most expensive failure there is.

        An `AppError`, not a validation error: nothing is wrong with the model or
        the flow. **The refusal now carries the way forward** - how many screens
        would fit, and a partition of this flow's screens into requests that
        each would - because "raise `testgen_max_total_cases`" is not the only
        remedy and was rarely the right one. See `app.testgen.selection`.
        """
        screens = len(scope.flow.screens)
        by_cases = self._limits.satisfiable_for(screens)
        ceiling = self._settings.testgen_max_output_tokens
        per_case = self._settings.testgen_estimated_output_tokens_per_case
        by_tokens = self._limits.fits_output_ceiling(
            screens, max_output_tokens=ceiling, tokens_per_case=per_case
        )
        if by_cases and by_tokens:
            return

        max_screens = min(
            self._limits.max_screens(),
            self._limits.max_screens_for_output(
                max_output_tokens=ceiling, tokens_per_case=per_case
            ),
        )
        details: dict[str, Any] = {
            "screen_count": screens,
            "limit_reached": "case_count" if not by_cases else "response_tokens",
            "min_qa_cases_per_screen": self._limits.min_qa_per_screen,
            "required_total_cases": self._limits.required_total(screens),
            "max_total_cases": self._limits.max_total,
            "max_output_tokens": ceiling,
            "estimated_output_tokens_per_case": per_case,
            "estimated_output_tokens_required": (self._limits.required_total(screens) * per_case),
            "max_screens_per_request": max_screens,
            "nothing_was_spent": True,
        }
        if self._settings.testgen_allow_screen_subset and max_screens >= 1:
            partition = partition_screens(
                (screen.screen_id for screen in scope.flow.screens),
                max_screens=max_screens,
            )
            details["suggested_screen_subsets"] = [list(part) for part in partition]
            details["suggested_request_count"] = len(partition)
        raise AppError(
            "the configured case limits cannot satisfy this flow's screen coverage",
            details=details,
        )

    # --- the budget, before and after ----------------------------------------------

    def _preflight(self, run: ProcessingRun, *, prompt: TestGenPrompt) -> None:
        """Price generation and its one allowed repair before either is made.

        Both calls, not just the first. A generation that can afford to be asked
        but not to be repaired is a generation that will reach the quality gate,
        be told to try again, and be refused the money to do it - with the first
        call already paid for. The repair's prompt is larger than the original
        (it carries the rejected suite and the problem list), so it is priced at
        the repair ceiling rather than at the generation one.
        """
        if not self._settings.llm_preflight_enabled:
            return
        planned = self._planned_calls(prompt=prompt)
        try:
            estimate = self.ledger.check_plan(planned, purpose=PURPOSE)
        except BudgetExceededError as exc:
            run.input_summary = {
                **(run.input_summary or {}),
                "budget_preflight": exc.details,
            }
            raise
        run.input_summary = {
            **(run.input_summary or {}),
            "budget_preflight": estimate.to_metrics(),
        }

    def _record_run_spend(self, run: ProcessingRun, envelope: Any) -> None:
        """This run's own money figure, recorded win or lose."""
        if envelope is None:
            return
        try:
            run.input_summary = {
                **(run.input_summary or {}),
                "run_cost_budget": envelope.to_metrics(),
            }
        except Exception:  # pragma: no cover - reporting must never fail a run
            logger.warning("could not record this run's spend", exc_info=True)

    def _budget_report(self, scope: _ApprovedScope, *, envelope: Any) -> dict[str, Any] | None:
        """What this run cost and what is safely left, for the response.

        The cost checkpoint a caller needs *between* steps: after this suite,
        before the next request, without a second round trip. Read-only and
        best-effort - a reporting failure must not fail a generation that has
        already succeeded and been persisted.
        """
        try:
            from app.llm.ledger import ESTIMATED_COST_BASIS

            ledger = self.ledger
            report: dict[str, Any] = {
                "cost_basis": ESTIMATED_COST_BASIS,
                "run": envelope.to_metrics() if envelope is not None else None,
                "deployment": ledger.totals().to_metrics(),
                "safe_remaining": float(ledger.safe_remaining_inr(project_id=scope.project.id)),
            }
            if self._settings.llm_per_project_budget_enabled:
                report["project"] = ledger.project_totals(scope.project.id).to_metrics()
            return report
        except Exception:  # pragma: no cover - reporting must never fail a run
            logger.warning("could not read the budget for the response", exc_info=True)
            return None

    # --- generation, with bounded repair ---------------------------------------

    def _generate_valid_suite(
        self,
        session: Session,
        *,
        scope: _ApprovedScope,
        run: ProcessingRun,
        prompt: TestGenPrompt,
    ) -> _Attempt:
        """Ask until every validator accepts the suite, or the bound is spent.

        At most `MAX_REPAIR_ATTEMPTS + 1` provider calls, enumerated by a
        `range`. A non-repairable failure — anything but bad model output —
        propagates on the first attempt rather than buying a second call that
        cannot help.
        """
        results: list[LLMResult[Any]] = []
        current = prompt

        # **A draft an earlier request already paid for.** When a previous
        # generation got as far as a parsed suite and was then interrupted —
        # the repair's connection dropped, the process died, the run rolled
        # back — the draft and its problems were saved on their own
        # transaction. Resuming means this request starts at the repair with
        # that draft, instead of regenerating a hundred cases to rediscover
        # the same handful of defects. See `app.testgen.drafts` for every
        # condition that has to hold first; it returns None unless they all
        # do, and then this is the ordinary first call it always was.
        store = self._resumable_store(session, run)
        resumed = self._resumable_draft(scope, prompt, store)
        first_attempt = 0
        if resumed is not None:
            logger.info(
                "resuming test generation from a saved draft of %s case(s) with "
                "%s recorded problem(s); the initial call is not repeated",
                resumed.case_count,
                len(resumed.problems),
            )
            current = build_test_suite_repair_prompt(
                prompt,
                problems=list(resumed.problems),
                previous_json=json.dumps(resumed.suite, indent=2),
            )
            first_attempt = 1
            run.input_summary = {**(run.input_summary or {}), **resumed.to_metrics()}

        for attempt_no in range(first_attempt, MAX_REPAIR_ATTEMPTS + 1):
            purpose = PURPOSE if attempt_no == 0 else REPAIR_PURPOSE
            # Reset per attempt: a provider that raised produced no suite to
            # show the repair round, and showing the *previous* attempt's would
            # be worse than showing none. The rejected *text* is recovered from
            # the exception instead - see `_previous_suite_json`.
            #
            # The parsed suite, kept so a repair can also be told what was
            # merely *advisory* about it. None when the provider itself failed
            # and there is no suite to say anything about.
            rejected_suite: TestSuite | None = None

            try:
                result = self._call_suite_in_parts(
                    session,
                    scope=scope,
                    run=run,
                    prompt=current,
                    purpose=purpose,
                    attempt=attempt_no,
                    store=store if attempt_no == first_attempt else None,
                )
                results.append(result)
                suite: TestSuite = result.parsed
                rejected_suite = suite
                report = self._validate(suite, scope=scope)
            except AppError as exc:
                # **Deterministic first, because it is free.** A state setup the
                # source itself states can be written in with no provider call;
                # only what the source cannot settle is worth the one re-ask a
                # run is allowed. Returns None unless it resolves everything
                # still blocking, so a partial fix changes nothing here.
                deterministic = self._repair_executability(rejected_suite, exc, scope=scope)
                # Before the raise/repair decision, so the attempt that
                # actually propagates is captured too — the same placement, and
                # the same reason, as `FlowService._capture_rejected`. The
                # deterministic attempt has already run, so `phase` can say
                # whether it was tried and still left the suite refused.
                self._capture_rejected_suite(
                    scope=scope,
                    run=run,
                    prompt=current,
                    purpose=purpose,
                    attempt=attempt_no,
                    exc=exc,
                    draft=rejected_suite,
                    repaired=deterministic is not None,
                )
                # And durably, so the next request can repair this draft
                # rather than regenerate it. Written here rather than after
                # the raise/repair decision below, because the failure this
                # exists for happens *during* the repair that follows: the
                # capture above is a file an operator reads, and this is the
                # artifact the application itself can resume from. Costs
                # nothing when the response never parsed - there is no draft
                # then - and never fails the run.
                if rejected_suite is not None and deterministic is None:
                    self._save_draft(
                        scope=scope,
                        run=run,
                        prompt=prompt,
                        suite=rejected_suite,
                        exc=exc,
                        store=store,
                    )
                if deterministic is not None:
                    suite, repaired_notes = deterministic
                    report = self._validate(suite, scope=scope)
                    return _Attempt(
                        suite=suite,
                        results=tuple(results),
                        report=report.report,
                        attempts_used=len(results),
                        warnings=(*report.warnings, *repaired_notes),
                        coverage=report.coverage,
                    )
                # Both failure modes land here, and both are judged by the same
                # predicate: the provider rejecting its own output, and a suite
                # that arrived and failed a validator. A budget refusal is an
                # `AppError` too and is never repairable, so it propagates.
                if (
                    attempt_no >= MAX_REPAIR_ATTEMPTS
                    or not self._is_repairable(exc)
                    # **"No repair" is a setting, and it is still obeyed.**
                    # `testgen_max_provider_calls_per_run` of 1 is documented
                    # as the way to make generation single-call, so it is read
                    # here as the structural statement it is, from the setting
                    # itself.
                    #
                    # It used to be read as `calls_remaining < 1` off the live
                    # budget, which is a different question and now a wrong
                    # one: that count carries the coverage passes this run has
                    # planned, and under an unenforced spending policy it does
                    # not refuse anything at all. Asking the setting keeps the
                    # repair bound exactly where it was while a planned call
                    # elsewhere in the run can no longer consume it.
                    #
                    # Checked second: `attempt_no >= MAX_REPAIR_ATTEMPTS` is
                    # the loop's own bound and is what stops a second repair.
                    or attempt_no + 1 >= self._settings.testgen_max_provider_calls_per_run
                ):
                    # One last, deliberately narrow chance: if *everything*
                    # still blocking is an urgent case with no risk assessment,
                    # the contract already says what to do about it. See
                    # `_downgrade_unsubstantiated_urgency`.
                    salvaged = self._downgrade_unsubstantiated_urgency(
                        rejected_suite, exc, scope=scope
                    )
                    if salvaged is None:
                        raise
                    suite, downgrades = salvaged
                    report = self._validate(suite, scope=scope)
                    return _Attempt(
                        suite=suite,
                        results=tuple(results),
                        report=report.report,
                        attempts_used=len(results),
                        warnings=(*report.warnings, *downgrades),
                        coverage=report.coverage,
                    )
                logger.info(
                    "test generation attempt %s rejected (%s); repairing once",
                    attempt_no,
                    type(exc).__name__,
                )
                current = build_test_suite_repair_prompt(
                    prompt,
                    problems=(
                        self._problem_lines(exc) + self._advisory_lines(rejected_suite, scope)
                    ),
                    # `rejected_json` is None whenever the provider itself
                    # refused the response, because no suite was ever built -
                    # which is the one case where the model most needs to see
                    # what it wrote. The provider kept that text; this falls
                    # back to it rather than sending a repair with nothing to
                    # correct.
                    previous_json=self._previous_suite_json(rejected_suite, exc),
                )
                continue

            return _Attempt(
                suite=suite,
                results=tuple(results),
                report=report.report,
                attempts_used=len(results),
                warnings=tuple(report.warnings),
                coverage=report.coverage,
            )

        # Unreachable: the loop either returns or raises on its final pass. Kept
        # so a future change to the bound cannot fall through silently.
        raise AssertionError("bounded repair loop completed without a result")

    def _draft_identity(self, scope: "_ApprovedScope", prompt: TestGenPrompt) -> str:
        """The fingerprint a draft of *this* request is stored under.

        Includes the provider-facing schema's own fingerprint, so a contract
        change - a field description edited, a constraint added - invalidates
        every draft written under the old one rather than repairing against a
        shape that no longer exists.
        """
        from app.llm.gemini import gemini_response_schema, schema_fingerprint

        try:
            schema_digest: str | None = schema_fingerprint(
                gemini_response_schema(self._suite_schema(scope))
            )
        except Exception:  # pragma: no cover - a digest must not fail a run
            logger.debug("could not fingerprint the suite schema", exc_info=True)
            schema_digest = None
        return draft_fingerprint(
            flow_version_id=scope.flow_version_id,
            prompt_version=prompt.prompt_version,
            schema_fingerprint=schema_digest,
            segment_ids=sorted(scope.allowed_segment_ids),
        )

    def _resumable_store(self, session: Session, run: ProcessingRun) -> Any:
        """The checkpoint store, with the run committed so a draft may cite it.

        The same lifecycle `FlowReconstructionService._resumable_store`
        established in M3, and for the identical reason: a draft row references
        `processing_runs.id`, this service only *flushes* that row, and
        `app.api.v1.tests` commits at the end on success — so on the failed run
        a draft exists to serve, the row would never have been written and
        every draft write would fail the foreign key.

        Returns `None` when there is nothing to hang a draft on: resume turned
        off, no store, or a run the store's own sessions cannot see because an
        uncommitted outer transaction holds it, as the `db_session` test
        fixture deliberately does. The generation is still correct in that case
        — it simply is not resumable — so it proceeds without a draft rather
        than failing.

        Called once per generation, before the first provider call.
        """
        if not self._settings.testgen_resume_enabled:
            return None
        store = self._checkpoints()
        if store is None:
            return None
        try:
            session.commit()
        except Exception:  # pragma: no cover - defensive
            logger.warning("could not persist the run before generating", exc_info=True)
            return None
        if not store.run_is_visible(run.id):
            logger.debug("the run is not visible to the checkpoint store")
            return None
        return store

    def _resumable_draft(
        self, scope: "_ApprovedScope", prompt: TestGenPrompt, store: Any
    ) -> ResumableDraft | None:
        """A saved draft this request may repair instead of regenerating.

        **Only when the project has no suite at all.** Once one is persisted, a
        new request means "generate another version", and answering it by
        repairing a draft of the previous attempt would quietly produce
        something nobody asked for. Checked here rather than in
        `app.testgen.drafts` because it is a question about the project's
        artifacts, not about the draft.

        **Only when repair is enabled.** Resuming sends the draft straight into
        a repair call, so with `testgen_max_provider_calls_per_run` at 1 ("no
        repair") a saved draft is ignored and the request is an ordinary single
        generation (R-R8).
        """
        if self._settings.testgen_max_provider_calls_per_run < 2:
            return None
        if store is None or self._has_persisted_suite(scope.project.id):
            return None
        return load_resumable_draft(
            store,
            scope.project.id,
            fingerprint=self._draft_identity(scope, prompt),
            prompt_version=prompt.prompt_version,
        )

    def _has_persisted_suite(self, project_id: uuid.UUID) -> bool:
        """Whether this project already holds a stored suite.

        Read on the checkpoint store's own session, never the caller's: the
        caller's is mid-transaction for a run that may yet roll back, and this
        question is about what is committed.
        """
        store = self._checkpoints()
        if store is None:
            return False
        try:
            from app.models.artifact import TestCaseVersion

            with store._session_factory() as session:
                return (
                    session.execute(
                        sa.select(sa.func.count())
                        .select_from(TestCaseVersion)
                        .where(TestCaseVersion.project_id == project_id)
                    ).scalar_one()
                    > 0
                )
        except Exception:  # pragma: no cover - defensive
            logger.debug("could not read the project's stored suites", exc_info=True)
            # Unknown means do not resume: regenerating is wasteful, and
            # repairing against a suite that may already exist is wrong.
            return True

    def _save_draft(
        self,
        *,
        scope: "_ApprovedScope",
        run: ProcessingRun,
        prompt: TestGenPrompt,
        suite: TestSuite,
        exc: AppError,
        store: Any,
    ) -> None:
        """Persist a refused draft with the problems that refused it."""
        if store is None:
            return
        saved = save_rejected_draft(
            store,
            run.id,
            fingerprint=self._draft_identity(scope, prompt),
            suite=suite.model_dump(mode="json"),
            problems=self._problem_lines(exc),
            segment_ids=sorted(scope.allowed_segment_ids),
            prompt_version=prompt.prompt_version,
        )
        if saved:
            logger.info(
                "saved a rejected test-suite draft for run %s; a later request "
                "can repair it instead of regenerating",
                run.id,
            )

    def _checkpoints(self) -> Any:
        """The checkpoint store, or None when checkpointing is unavailable.

        Built lazily on its own session factory, exactly as
        `FlowReconstructionService._checkpoints` is and for the same reason: a
        row written on the caller's session would be rolled back with the run
        it is meant to outlive.
        """
        existing = getattr(self, "_checkpoint_store", None)
        if existing is not None:
            return existing
        try:
            from app.db import SessionLocal
            from app.flow.checkpoints import CheckpointStore
        except Exception:  # pragma: no cover - defensive
            logger.debug("checkpointing is unavailable", exc_info=True)
            return None
        self._checkpoint_store = CheckpointStore(SessionLocal)
        return self._checkpoint_store

    def _capture_rejected_suite(
        self,
        *,
        scope: "_ApprovedScope",
        run: ProcessingRun,
        prompt: TestGenPrompt,
        purpose: str,
        attempt: int,
        exc: AppError,
        draft: TestSuite | None,
        repaired: bool,
    ) -> None:
        """Write the rejected draft to the capture directory, if one is set.

        Diagnostics only, and best-effort by design: a capture explains a
        failure, so it must never replace one. Every error is swallowed and
        logged, and `exc` propagates untouched either way — the contract
        `app.flow.capture` states and `FlowService._capture_rejected` keeps.

        Off unless `FLOW_DEBUG_CAPTURE_DIR` is configured, and written under its
        `testgen/` subdirectory. The setting is shared deliberately: an operator
        has already said where diagnostics may be written, and a second switch
        would be a second thing to forget to turn on.

        Nothing here writes to the session, so the rollback of a failed
        generation is unaffected and nothing reaches `error_details`.
        """
        directory = self._settings.flow_debug_capture_path
        if directory is None:
            return

        try:
            details = exc.details
            # Three lists, because three layers refuse a suite and each fills
            # its own. `output_problems` is the provider seam's, and reading
            # only the first two is why a real refusal was captured with
            # `problem_count: 0` - the capture named no field, so the
            # investigation had no starting point and the rejected response
            # was already gone. See `app.testgen.capture.RejectedSuite`.
            problems = (
                details.get("quality_problems")
                or details.get("problems")
                or details.get("output_problems")
                or []
            )
            phase = (
                "after_deterministic_repair"
                if repaired
                else "after_model_repair"
                if attempt > 0
                else "initial_validation"
            )
            write_rejected_suite(
                directory,
                RejectedSuite(
                    project_id=str(scope.project.id),
                    run_id=str(run.id),
                    attempt=attempt,
                    stage=purpose,
                    phase=phase,
                    error_type=type(exc).__name__,
                    error_code=exc.code,
                    error_message=exc.message,
                    problems=[row for row in problems if isinstance(row, dict)],
                    prompt_version=prompt.prompt_version,
                    provider=self._provider.name,
                    model=self._settings.tests_model() or "unknown",
                    segment_count=prompt.segment_count,
                    directive_count=len(prompt.directive_ids),
                    # Counts and cited ids only - the quoted prose is already in
                    # the segments and does not need a second copy.
                    environment=scope.environment_contract.to_metrics(),
                    diagnostic=sanitized_diagnostic(exc),
                    draft_suite=(draft.model_dump(mode="json") if draft is not None else None),
                    # The other half of the same gap: when the provider refused
                    # its own output there is no draft to write, and the text
                    # it refused is the only artifact of the attempt.
                    raw_output=getattr(exc, "raw_output", None),
                ),
            )
        except Exception:
            logger.warning(
                "could not capture the rejected test suite for run %s attempt %s",
                run.id,
                attempt,
                exc_info=True,
            )

    def _repair_executability(
        self,
        suite: TestSuite | None,
        exc: AppError,
        *,
        scope: "_ApprovedScope",
    ) -> tuple[TestSuite, tuple[QualityProblem, ...]] | None:
        """Write in a state setup the source states, before spending a repair call.

        The second place the service changes what the model returned, drawn as
        narrowly as `_downgrade_unsubstantiated_urgency` and for the same kind
        of reason: the contract's own answer is already in the document, so
        refusing the suite over it buys nothing.

        * Fires **only** for a `TestSuiteQualityError`. Any other failure is
          somebody else's.
        * Fires **only** when `app.testgen.executability` resolves *everything*
          still blocking, masked problems included. `repair_executability`
          re-runs `check_quality` on the result and carries forward any problem
          the gate stopped reporting as a side effect, so a partially repaired
          suite returns `None` here and takes the ordinary model-repair path
          with better diagnostics than it had.
        * It **invents nothing**. A repair quotes the segment that states the
          mechanism or does not happen; no credential, fixture name or rule is
          composed. See that module's header.
        * It costs **no provider call**, which is why it runs before the
          bounded repair rather than after it: a problem the source can settle
          should not consume the one re-ask a run is allowed.

        Returned as warnings so the repair is visible in the response and the
        run record rather than being a silent edit.
        """
        if suite is None or not isinstance(exc, TestSuiteQualityError):
            return None

        outcome = repair_executability(
            suite, scope.segments, cited_text=_cited_text(suite, scope.segments)
        )
        if not outcome.changed or not outcome.report.executable:
            return None

        notes = tuple(
            QualityProblem(
                path=item.problem.path,
                test_id=item.problem.test_id,
                kind="executability_repaired",
                detail=(
                    f"the {item.problem.kind} problem was resolved from the source: "
                    f"{item.grounded_in.cite() if item.grounded_in else 'no citation'}"
                ),
                severity=Severity.WARNING,
            )
            for item in outcome.applied
        )
        logger.info(
            "executability repaired deterministically for %s case(s); no repair call spent",
            len({item.problem.test_id for item in outcome.applied}),
        )
        return outcome.suite, notes

    def _downgrade_unsubstantiated_urgency(
        self,
        suite: TestSuite | None,
        exc: AppError,
        *,
        scope: "_ApprovedScope",
    ) -> tuple[TestSuite, tuple[QualityProblem, ...]] | None:
        """Lower a `critical`/`high` case that could not justify its urgency.

        **This is the one place the service changes what the model returned**,
        and that is a deliberate exception to the rule stated in
        `_check_quality` - "Nothing is trimmed, rewritten or synthesised" -
        which holds everywhere else. The exception is drawn as narrowly as it
        can be:

        * It fires **only** when every remaining blocking problem is
          `thin_risk`. One `missing_assertions`, one bad citation, one unknown
          screen, and the suite is refused whole exactly as before.
        * It fires **only after** the bounded repair is spent. The model is
          asked first, twice over - the repair instruction names the field and
          names this very alternative ("mark the case `medium` or `low`
          instead") - and this is what happens when it does neither.
        * It **writes nothing**. No impact, no likelihood, no rationale is
          composed; the only change is `priority`, and only downwards.
          `app.testgen.semantics.downgraded` rebuilds the case through full
          revalidation so nothing else can drift.
        * A case whose risk *is* present keeps its priority untouched, because
          `claims_unsubstantiated_urgency` is false for it.

        Why do it at all, rather than refuse: the contract's own answer to an
        urgency nobody can ground is *not* to reject the work, it is to stop
        claiming the urgency - the prompt has said so since v19. Refusing
        fifteen sound cases over five unsupported priority labels throws away a
        paid call to preserve a label, and the honest label is the lower one.
        Every downgrade is reported, so nothing is quiet about it.

        Returns the corrected suite and one warning per downgraded case, or
        `None` when the exception does not apply - in which case the caller
        raises as it always did.
        """
        if suite is None or not isinstance(exc, TestSuiteQualityError):
            return None

        problems = check_quality(
            suite, _cited_text(suite, scope.segments), require_completeness=True
        )
        if not problems or any(p.kind != "thin_risk" for p in problems):
            return None

        affected = {case.test_id for case in suite.qa if claims_unsubstantiated_urgency(case)}
        if not affected:
            return None

        logger.info(
            "lowering %s case(s) to %s: urgency not substantiated after the repair",
            len(affected),
            DOWNGRADE_TO.value,
        )
        corrected = TestSuite.model_validate(
            {
                **suite.model_dump(mode="json"),
                "qa": [
                    (downgraded(case) if case.test_id in affected else case).model_dump(mode="json")
                    for case in suite.qa
                ],
            }
        )
        return corrected, tuple(
            QualityProblem(
                path=f"qa[{index}].priority",
                test_id=case.test_id,
                kind="priority_downgraded",
                detail=(
                    f"this case claimed {case.priority.value!r} priority with no "
                    f"risk assessment, and the repair did not supply one, so the "
                    f"priority was lowered to {DOWNGRADE_TO.value!r}. Nothing was "
                    "invented: no impact, likelihood or rationale was written. "
                    "Restore the higher priority only with a rationale the source "
                    "supports."
                ),
                severity=Severity.WARNING,
            )
            for index, case in enumerate(suite.qa)
            if case.test_id in affected
        )

    # --- validation ------------------------------------------------------------

    def _suite_schema(self, scope: _ApprovedScope) -> type[GeneratedTestSuite]:
        """The suite contract for this run, built once and reused by the repair.

        Memoised on the scope's own catalogue so the repair call is held to
        exactly the same permitted set as the first attempt - a repair told to
        fix a citation must not be handed a wider contract than the one that
        rejected it.
        """
        allowed = tuple(sorted(scope.allowed_segment_ids))
        cached = getattr(self, "_suite_schema_cache", None)
        if cached is not None and cached[0] == allowed:
            return cached[1]
        model = build_generated_suite_model(
            allowed, enum_max=self._settings.testgen_source_ref_enum_max
        )
        self._suite_schema_cache = (allowed, model)
        return model

    def _fill_coverage_gaps(
        self,
        session: Session,
        *,
        scope: "_ApprovedScope",
        run: ProcessingRun,
        prompt: TestGenPrompt,
        attempt: "_Attempt",
    ) -> "_Attempt":
        """Ask once more for the segments nothing covers, and merge the answer.

        **Appends; never regenerates.** The suite in hand has passed every
        gate. Throwing it away to ask for the whole thing again would risk
        everything that is already right in order to add a handful of cases,
        which is the pattern this project has paid for twice. So the request
        carries the accepted suite's case IDs and asks only for what is
        missing, and the result is the old cases plus the new ones.

        **Bounded, and allowed to fail.** `testgen_max_gap_fill_passes` passes,
        zero by configuration if an operator wants only the report. A pass that
        returns nothing usable, or whose output fails revalidation, leaves the
        accepted suite exactly as it was and the gaps reported honestly - a
        suite that is valid but short is a better outcome than no suite.

        The merged result is revalidated **whole**, by the same `_validate`:
        traceability, screen references, size, quality and executability all
        run again over the combined cases, so an appended case cannot enter on
        a weaker contract than the ones it joins.
        """
        policy = CoveragePolicy.from_settings(self._settings)
        audit = attempt.coverage
        if audit is None or policy.max_gap_fill_passes < 1 or policy.met_by(audit):
            return attempt

        texts = {
            segment.segment_id: segment.text
            for segment in (
                *scope.segment_payloads,
                *scope.directive_payloads,
                *scope.environment_payloads,
            )
        }
        objectives = audit.objectives(texts)
        if not objectives:
            # Below target with nothing askable: every miss is a review or
            # environment finding. Reported, not re-asked.
            return attempt

        for _ in range(policy.max_gap_fill_passes):
            if self._budget.enforce_calls and self._budget.calls_remaining < 1:
                logger.info("no call left for a coverage pass; reporting the gaps")
                break
            try:
                result = self._call_provider(
                    session,
                    scope=scope,
                    run=run,
                    prompt=build_coverage_gap_prompt(
                        prompt,
                        suite=attempt.suite,
                        objectives=objectives,
                    ),
                    purpose=COVERAGE_PURPOSE,
                    attempt=len(attempt.results),
                    schema=build_additions_model(self._suite_schema(scope)),
                )
                merged, added = merge_additional_cases(attempt.suite, result.parsed)
                if not added:
                    logger.info("the coverage pass added no new case")
                    break
                validation = self._validate(merged, scope=scope)
            except AppError as exc:
                # The accepted suite stands. A pass that cannot improve it must
                # not be able to lose it.
                logger.info(
                    "the coverage pass was rejected (%s); keeping the accepted suite",
                    type(exc).__name__,
                )
                break

            attempt = _Attempt(
                suite=merged,
                results=(*attempt.results, result),
                report=validation.report,
                attempts_used=attempt.attempts_used + 1,
                warnings=[*attempt.warnings, *validation.warnings],
                coverage=validation.coverage,
            )
            if policy.met_by(validation.coverage):
                break
        return attempt

    def _coverage_audit(self, suite: TestSuite, scope: "_ApprovedScope") -> Any:
        """What this suite covers of the eligible evidence.

        **Advisory to the gates, authoritative to the report.** Coverage never
        refuses a suite: a suite that misses a requirement is a review finding,
        the position `app.flow.source_coverage` establishes for the flow and
        for the same reason - failing a run over an uncited segment would make
        the safe answer a fabricated citation. What it does do is name the
        misses, which is what the gap-filling pass and the reviewer both need.

        Counted from the catalogue this request allowed, so a citation to
        anything else contributes nothing; `check_traceability` has already
        refused such a suite by the time this runs, and counting it would let a
        rejected suite out-score an accepted one.
        """
        environment_gaps = {
            problem.segment_id
            for problem in self._environment_findings(suite, scope)
            if getattr(problem, "segment_id", None)
        }
        return audit_coverage(
            [*scope.segment_payloads, *scope.directive_payloads, *scope.environment_payloads],
            suite,
            screen_ids=[screen.screen_id for screen in scope.flow.screens],
            allowed_segment_ids=scope.allowed_segment_ids,
            not_testable=environment_gaps,
        )

    @staticmethod
    def _environment_findings(suite: TestSuite, scope: "_ApprovedScope") -> list[Any]:
        """Quality findings that say a state cannot be produced here.

        Read from the gate rather than re-derived, so "no mechanism for this"
        is stated once. Best-effort: a coverage report must not fail a suite
        that passed every gate.
        """
        try:
            return [
                problem
                for problem in check_quality(suite)
                if problem.kind in ("unreproducible_precondition", "unsupported_environment")
            ]
        except Exception:  # pragma: no cover - reporting must not fail a run
            logger.debug("could not read environment findings for coverage", exc_info=True)
            return []

    def _validate(self, suite: TestSuite, *, scope: _ApprovedScope) -> _Validation:
        """Every gate a generated suite must pass, in order.

        **Size and shape, then traceability, then the cross-artifact rules.**
        Size leads because it is the one class of failure that must not buy a
        second provider call, and a later gate objecting first would hide it
        behind a repairable error. Each gate collects **all** its problems
        before raising, so one repair round can fix everything it is allowed to
        fix instead of discovering faults one at a time.
        """
        # Size and shape first: see `_check_size`. An oversized suite must fail
        # on this call, never be sent back as a repairable near-miss.
        self._check_size(suite, screen_count=len(scope.flow.screens))

        report = check_traceability(suite, scope.allowed_segment_ids, origin=Origin.AI_GENERATED)
        if not report.ok:
            raise TraceabilityError(
                "generated test suite violates the source traceability contract",
                details={
                    **report.to_details(limit=STORED_PROBLEM_LIMIT),
                    # What was actually enforced on references for this request.
                    # A refusal that does not say whether the provider was
                    # *constrained* to the catalogue or only *checked* against
                    # it afterwards leaves the reader unable to tell a prompt
                    # problem from a contract problem - which is the distinction
                    # that cost two paid calls once already.
                    "reference_policy": reference_policy(
                        tuple(sorted(scope.allowed_segment_ids)),
                        enum_max=self._settings.testgen_source_ref_enum_max,
                    ),
                },
            )

        self._check_against_flow(suite, flow=scope.flow)
        # Only ever fires when directives were sent, so it cannot change what a
        # flow-cited-only run accepts.
        self._check_directive_grounding(suite, scope=scope)
        # Last, because it is the most expensive to satisfy and the least
        # useful to report against a suite that is wrong in a simpler way.
        self._check_screen_coverage(suite, flow=scope.flow)
        # Quality after coverage, for the same reason: "this case cannot be
        # executed" is only worth saying about a suite that is otherwise the
        # suite that was asked for.
        warnings = self._check_quality(suite, scope=scope)
        # Last, and never a gate: the suite has passed everything that can
        # refuse it, so this measures what it ended up covering. See
        # `_coverage_audit`.
        return _Validation(
            report=report,
            warnings=warnings,
            coverage=self._coverage_audit(suite, scope),
        )

    def _check_size(self, suite: TestSuite, *, screen_count: int) -> None:
        """Case counts and case shapes, **before** anything repairable is checked.

        Order matters and is the point of this method existing. A suite that
        overran its caps must never buy a second provider call, so size is
        settled first: `TestSuiteSizeError` is non-repairable, and reaching it
        before the traceability gate means an oversized suite cannot be sent
        back as "nearly right, fix the citations".

        That ordering is what the third live failure cost. The generation
        produced an over-cap suite, traceability happened to object too, the
        service treated it as repairable, and the repair — asked for the same
        oversized artifact plus corrections — hit `MAX_TOKENS`. Two full-price
        calls, no suite. Under a fixed budget that is the worst outcome
        available, and it is now unreachable.

        **Nothing is truncated.** The suite is rejected whole; the service never
        decides which of the model's cases to delete, because choosing would
        silently destroy coverage and no record would say what went.

        `max_qa_per_screen` is checked **per screen as well as in aggregate**.
        The aggregate allowance is that ceiling times the screen count, which
        bounds the suite's size but not its shape: 11 QA cases on one screen
        and 5 on another totals 16, inside the allowance for a two-screen flow,
        while the first screen is three cases past the ceiling the prompt
        states. Both halves are size failures of the same kind — the model
        wrote more than was asked for — so both are reported here, and both are
        therefore non-repairable. Being *short* on a screen is the opposite
        problem and stays where it was, in the repairable
        `_check_screen_coverage`.
        """
        qa_by_screen = Counter(case.screen_id for case in suite.qa)
        problems = self._limits.exceeded_by(
            qa=len(suite.qa),
            developer=len(suite.developer),
            screen_count=screen_count,
        )
        overfull = self._limits.overfull_screens(qa_by_screen)
        problems.extend(overfull)
        details: dict[str, Any] = {
            "case_counts": {
                "qa": len(suite.qa),
                "developer": len(suite.developer),
                "total": len(suite.qa) + len(suite.developer),
            },
            "case_limits": {
                "qa_per_screen": self._limits.max_qa_per_screen,
                "qa": self._limits.allowed_qa(screen_count),
                "developer": self._limits.max_developer,
                "total": self._limits.max_total,
                "qa_steps": self._limits.max_qa_steps,
                "developer_assertions": self._limits.max_developer_assertions,
            },
        }
        if overfull:
            # Which screens, and by how much — the same shape
            # `_check_screen_coverage` reports a shortfall in, so a reader of
            # `processing_runs.error_details` sees one vocabulary for both.
            details["qa_cases_by_screen"] = dict(sorted(qa_by_screen.items()))
            details["screens_above_maximum"] = {
                screen_id: count
                for screen_id, count in sorted(qa_by_screen.items())
                if count > self._limits.max_qa_per_screen
            }

        # Per-case shape. An over-long case is the same disease as an over-large
        # suite — the model writing more than was asked for — so it is
        # classified the same way rather than re-asked.
        overlong: list[dict[str, Any]] = []
        for index, case in enumerate(suite.qa):
            if len(case.steps) > self._limits.max_qa_steps:
                overlong.append({"path": f"qa[{index}]", "steps": len(case.steps)})
                problems.append(
                    f"qa[{index}] has {len(case.steps)} steps; the maximum is "
                    f"{self._limits.max_qa_steps}. Move setup into "
                    "`preconditions`, or split the case."
                )
        for index, case in enumerate(suite.developer):
            if len(case.assertions) > self._limits.max_developer_assertions:
                overlong.append({"path": f"developer[{index}]", "assertions": len(case.assertions)})
                problems.append(
                    f"developer[{index}] has {len(case.assertions)} assertions; the "
                    f"maximum is {self._limits.max_developer_assertions}. Split the "
                    "case, or assert the behaviour rather than every value."
                )
        if overlong:
            details["overlong_cases"] = overlong[:STORED_PROBLEM_LIMIT]

        if problems:
            details["problem_count"] = len(problems)
            details["problems"] = problems[:STORED_PROBLEM_LIMIT]
            details["problems_truncated"] = len(problems) > STORED_PROBLEM_LIMIT
            raise TestSuiteSizeError(
                "generated test suite exceeds its size limits",
                details=details,
                problems=problems,
            )

    def _check_screen_coverage(self, suite: TestSuite, *, flow: Flow) -> None:
        """Every screen in the approved flow owes QA cases. Deterministically.

        The approved flow is the specification, so a suite that tests three
        screens thoroughly and eight not at all has not tested it — however
        good those cases are, and however comfortably the suite fits its size
        budget. The previous absolute caps could not express that: 24 QA cases
        satisfy them whether they cover eleven screens or one.

        A case counts for a screen only when its `screen_id` *is* that screen.
        Screens are counted from the flow, not from the suite, so a screen the
        suite ignores entirely is counted at zero rather than being absent from
        the tally — that omission is the failure this exists to catch.

        Developer cases are deliberately not counted here. A unit case targets
        a function and may set no `screen_id` at all; its floor is the
        `min_developer` check in `_check_against_flow`.

        Repairable, unlike a size overrun: "screens 7-11 have no cases" is a
        precise, local instruction that a second call can act on, and it asks
        for *more* coverage rather than evidence the model already wrote too
        much. At the one-call live default no repair is attempted anyway.
        """
        qa_by_screen = {screen.screen_id: 0 for screen in flow.screens}
        for case in suite.qa:
            if case.screen_id in qa_by_screen:
                qa_by_screen[case.screen_id] += 1

        problems = self._limits.short_screens(qa_by_screen)
        if not problems:
            return

        short = {
            screen_id: count
            for screen_id, count in sorted(qa_by_screen.items())
            if count < self._limits.min_qa_per_screen
        }
        raise TestSuiteValidationError(
            "generated test suite does not cover every screen of the approved flow",
            details={
                "min_qa_cases_per_screen": self._limits.min_qa_per_screen,
                "screen_count": len(flow.screens),
                "required_qa_cases": self._limits.required_qa(len(flow.screens)),
                "qa_case_count": len(suite.qa),
                "qa_cases_by_screen": qa_by_screen,
                "screens_below_minimum": short,
                "uncovered_screens": sorted(
                    screen_id for screen_id, count in short.items() if count == 0
                ),
                "problem_count": len(problems),
                "problems": problems[:STORED_PROBLEM_LIMIT],
                "problems_truncated": len(problems) > STORED_PROBLEM_LIMIT,
            },
            problems=problems,
        )

    def _check_directive_grounding(self, suite: TestSuite, *, scope: _ApprovedScope) -> None:
        """Every case must rest on **evidence**, not on a directive alone.

        **The hole this closes.** Directive segments are citable, which is
        right: a case written because the document asked for unit coverage of a
        validation should be able to say so. But a case whose *only* citation
        is a directive has no behavioural evidence at all, and would slip past
        two checks at once — `app.testgen.quality`'s grounded-outcome rule is
        built from `scope.segments`, so a case citing nothing in that set is
        handed no text and the rule simply does not fire, while traceability
        sees a legal, in-catalogue reference and passes it.

        The screen set already stops the loudest version of the failure (a case
        for a screen the flow does not declare, `_check_against_flow`). This
        stops the quiet one: a case for a *declared* screen asserting behaviour
        that only "cover the happy path" was ever offered as proof of.

        Directive text is deliberately **not** added to the quality gate's
        evidence instead. Letting an outcome be grounded in a directive is
        exactly the inversion the policy exists to prevent — "the document says
        test X" is not a statement that X behaves any particular way.

        A no-op when no directives were sent, so a flow-cited-only run is
        judged by precisely the gates it was judged by before. Repairable: the
        correction is to cite the evidence the case actually rests on, which a
        model that has the catalogue can do.
        """
        if not scope.directives:
            return

        evidence = {row.segment_id for row in scope.segments}
        problems: list[str] = []
        ungrounded: list[str] = []
        for kind, cases in (("qa", suite.qa), ("developer", suite.developer)):
            for index, case in enumerate(cases):
                if any(ref.segment_id in evidence for ref in case.source_refs):
                    continue
                ungrounded.append(case.test_id)
                problems.append(
                    f"{kind}[{index}] ({case.test_id}) cites only "
                    f"{DIRECTIVES_HEADING} and no segment from SOURCE SEGMENTS. "
                    "A directive says which tests to write; it establishes no "
                    "application behaviour. Cite the source segment this case's "
                    "expected behaviour actually rests on, keeping the directive "
                    "reference if the directive is why the case exists."
                )

        if problems:
            raise TestSuiteValidationError(
                "generated test suite contains cases grounded only in test directives",
                details={
                    "ungrounded_test_ids": sorted(ungrounded),
                    "evidence_segment_count": len(evidence),
                    "directive_segment_ids": sorted(row.segment_id for row in scope.directives),
                },
                problems=problems,
            )

    def _check_against_flow(self, suite: TestSuite, *, flow: Flow) -> None:
        """The rules traceability cannot see, because they need the flow.

        Two of them, reported together so a repair fixes both at once:

        * every `screen_id` a case sets must name a screen the approved flow
          declares — `TestSuite.unknown_screen_ids`, which existed since M1 and
          until now had no caller;
        * the suite must carry both kinds of case. A suite of only QA cases
          satisfies the contract's own validator, which requires merely that
          one of the two lists is non-empty, but it is not what was asked for.
        """
        problems: list[str] = []
        details: dict[str, Any] = {}

        unknown = suite.unknown_screen_ids(flow)
        if unknown:
            declared = sorted(screen.screen_id for screen in flow.screens)
            details["unknown_screen_ids"] = sorted(unknown)
            details["declared_screen_ids"] = declared
            for screen_id in sorted(unknown):
                problems.extend(
                    f"{path} references screen_id {screen_id!r}, which the approved "
                    f"flow does not declare; the declared screens are {declared}"
                    for path in _paths_citing_screen(suite, screen_id)
                )

        missing = [
            kind for kind, cases in (("qa", suite.qa), ("developer", suite.developer)) if not cases
        ]
        if missing:
            details["missing_case_kinds"] = missing
            problems.extend(
                f"the suite carries no {kind} test cases; both kinds are required"
                for kind in missing
            )
        elif len(suite.developer) < self._limits.min_developer:
            # Non-empty but below the configured floor. Separate from `missing`
            # so the diagnosis distinguishes "none at all" from "not enough",
            # which call for different corrections.
            details["developer_case_count"] = len(suite.developer)
            details["min_developer_cases"] = self._limits.min_developer
            problems.append(
                f"the suite has {len(suite.developer)} developer case(s); at least "
                f"{self._limits.min_developer} are required"
            )

        if problems:
            details["problem_count"] = len(problems)
            details["problems"] = problems[:STORED_PROBLEM_LIMIT]
            details["problems_truncated"] = len(problems) > STORED_PROBLEM_LIMIT
            raise TestSuiteValidationError(
                "generated test suite does not match the approved flow",
                details=details,
                problems=problems,
            )

    def _check_quality(self, suite: TestSuite, *, scope: _ApprovedScope) -> list[QualityProblem]:
        """Whether the cases can actually be executed as written (M5.2).

        The gap M5 left: a suite can satisfy every structural, traceability,
        size and coverage rule and still not be runnable — a step claiming to
        enter a padded email whose value has no spaces, a lockout case that
        says only "use a locked account", an `expected_result` of "the system
        handles this correctly", an assertion comparing against an identifier
        the case never defines.

        Only defects `app.testgen.quality` can decide **from the artifact**
        reach here. It judges no semantics: whether a boundary value is the
        right one, or whether a cart-merge case asserts the quantity the source
        implies, is left to the prompt and to the reviewer, and is deliberately
        not claimed as validated.

        **Nothing is trimmed, rewritten or synthesised.** The suite is rejected
        whole, naming each case and what is wrong with it, exactly as the other
        gates do.

        **Not repairable**, at any provider-call budget: see `_is_repairable`.
        The failure is still a `TestSuiteValidationError` subclass, so the API
        still answers 422 with the per-case diagnosis.

        **The evidence goes in with the suite.** Some findings are only
        decidable against the segments a case cites — whether an outcome
        paraphrases text its own evidence states, for one — and this is the
        stage that holds both. `scope.segments` is the approved flow's own
        cited catalogue, so the text a case could have used is exactly the text
        it was generated from. Callers without segments (approval, review) get
        the same verdict they always did: a check that needs evidence and is
        given none does not fire.

        Returns the **non-blocking** findings for the caller to carry into the
        response and the run record. They are deliberately not raised: a
        warning that ended the run would be a blocking gate with a softer name,
        and this gate is not repairable, so the suite would be lost over a
        finding the validator cannot prove.
        """
        cited = _cited_text(suite, scope.segments)
        # `require_completeness` is on here and nowhere else. A case with no
        # assertion has no verifiable outcome, so new output must not have
        # one - and this is the only caller that can do anything about it,
        # because a `TestSuiteQualityError` here buys one bounded repair
        # round. Approval deliberately does not set it: raising the bar
        # retroactively would make every suite stored before this check
        # existed unapprovable, with no model in the loop to fix it. See
        # `test_the_older_artifact_still_passes_the_quality_gate`.
        problems = check_quality(suite, cited, require_completeness=True)
        if not problems:
            # Plus the one finding that needs the approved flow itself: a
            # validation or rule the suite only ever confirms. It warns rather
            # than blocks - see `quality.behaviour_coverage_warnings`.
            return review_warnings(suite, cited) + behaviour_coverage_warnings(suite, scope.flow)

        lines = quality_problem_lines(problems)
        kinds: dict[str, int] = {}
        for problem in problems:
            kinds[problem.kind] = kinds.get(problem.kind, 0) + 1
        raise TestSuiteQualityError(
            "generated test suite is not executable as written",
            details={
                "problem_count": len(problems),
                "problem_kinds": dict(sorted(kinds.items())),
                # Which cases to look at, and why — the two questions a
                # reviewer reading a failed run asks first.
                "affected_test_ids": sorted({problem.test_id for problem in problems}),
                "quality_problems": [
                    problem.to_dict() for problem in problems[:STORED_PROBLEM_LIMIT]
                ],
                "problems": lines[:STORED_PROBLEM_LIMIT],
                "problems_truncated": len(problems) > STORED_PROBLEM_LIMIT,
            },
            problems=lines,
        )

    @staticmethod
    def _is_repairable(exc: AppError) -> bool:
        """Whether a second provider call could possibly do better.

        Repairable — worth one more call:

        * `TraceabilityError` — the model cited a segment that does not exist,
          or left a case unsourced. A correction is small and local.
        * `TestSuiteValidationError` — an unknown `screen_id`, or a suite
          missing one of the two kinds of case. Also small and local.
        * `LLMError` **only** when the provider marked it `REPAIRABLE_OUTPUT`:
          invalid JSON or a schema violation.

        Never repairable — a second call cannot help and is pure cost:

        * `TestSuiteSizeError` — checked first and subclassed from
          `TestSuiteValidationError` precisely so it can be excluded here. An
          over-cap suite means the model was already writing too much; asking
          again with a *larger* prompt is how a 16,000-token generation became
          two of them.
        * `TestSuiteQualityError` — **repairable since M5.3**, and the one
          classification here that has been reversed. It was excluded on the
          reasoning that its defects are judgement failures spread across a
          whole suite rather than one wrong field, so a second call had no
          reason to come back better. Four live runs since then say otherwise:
          the problems arrive as a short, per-case list with an exact `path`
          and the sentence that was wrong (5 cases out of ~50, then 1 out of
          ~50), and a third of what was reported was never a defect at all but
          a validator false positive, now fixed. A re-ask that is handed
          `qa[4].steps[0]: the action ... consumes an input` is a correction,
          not a fresh attempt at the same request.
          `TestSuiteSizeError` stays excluded, because its reasoning is
          untouched: an over-cap suite plus a larger prompt is how one
          truncation becomes two.
        * a `MAX_TOKENS` truncation — `app.llm.gemini` deliberately omits
          `REPAIRABLE_OUTPUT` from it.
        * auth, rate limiting, timeouts, refusals — nothing about the artifact
          is wrong.
        * `BudgetExceededError` — a repair is another call, which is the thing
          being refused.

        Both exclusions are still `TestSuiteValidationError` subclasses, so the
        router maps them to 422 exactly as before: what is non-repairable is a
        separate question from what the client is told.
        """
        # Before the parent class, which would otherwise match it.
        if isinstance(exc, TestSuiteSizeError):
            return False
        if isinstance(exc, TraceabilityError | TestSuiteValidationError):
            return True
        if isinstance(exc, LLMError):
            return exc.details.get(REPAIRABLE_OUTPUT) is True
        return False

    def _advisory_lines(self, suite: TestSuite | None, scope: "_ApprovedScope") -> list[str]:
        """The non-blocking findings, for a repair that is happening anyway.

        **Why this exists.** Some findings are deliberately warnings - a
        paraphrased outcome where the evidence carried the exact words, a
        declared constraint nothing probes - because a validator cannot prove
        them wrong and must not reject a suite or spend the single repair call
        on a judgement. The cost of that choice showed in a real run: two
        paraphrased outcomes were reported, nothing asked for them to be
        fixed, and the suite was stored with them.

        A repair round triggered by something else is the one moment when
        saying so is free. The findings are appended *after* the blocking ones
        and marked as advisory, so the model repairs the defects first and
        improves these if it can - and a run with no blocking failure never
        reaches here, so no warning has become a gate.

        Returns nothing when there is no suite to judge, which is the case when
        the provider itself failed.
        """
        if suite is None:
            return []
        advisory = review_warnings(suite, _cited_text(suite, scope.segments))
        advisory += behaviour_coverage_warnings(suite, scope.flow)
        if not advisory:
            return []
        return [
            "ALSO WORTH FIXING (these did not reject the suite):",
            *quality_problem_lines(advisory[:STORED_PROBLEM_LIMIT]),
        ]

    @staticmethod
    def _problem_lines(exc: AppError) -> list[str]:
        """Prompt-ready lines describing what was wrong with the last suite.

        Derived from the structured report, never from a raw exception string.
        `TestSuiteValidationError` carries the complete set on `problems`; a
        traceability failure's are rebuilt from its stored details, which are
        already path/kind/detail triples and carry no source text.

        **`output_problems` is the third list and it was not being read**,
        which is the defect a ParcelPilot run turned into two wasted calls. A
        gate fills `problems`; the *provider seam* fills `output_problems`
        when Pydantic refuses the response, with one entry per offending field
        - `qa.37.steps.0.step_number`, `qa.4.assertions.0.assertion` - built by
        `app.llm.gemini._validation_problems`. Without this branch the fallback
        below returned the one line "provider output did not match the
        requested schema", so the repair round was told that its answer was
        wrong and nothing whatever about where. It regenerated a hundred-odd
        cases blind and failed the same way; the telemetry shows the two calls
        costing 32,462 and 20,500 output tokens for no artifact.

        The provider caps that list at 20 entries, so this stays bounded.
        """
        if isinstance(exc, TestSuiteValidationError) and exc.problems:
            return list(exc.problems)

        problems = exc.details.get("problems")
        if isinstance(problems, list) and problems:
            lines: list[str] = []
            for problem in problems:
                if isinstance(problem, dict):
                    path = problem.get("path") or "(suite)"
                    detail = problem.get("detail") or problem.get("kind") or "invalid"
                    lines.append(f"{path}: {detail}")
                elif isinstance(problem, str) and problem.strip():
                    lines.append(problem)
            if lines:
                return lines

        output_problems = exc.details.get("output_problems")
        if isinstance(output_problems, list) and output_problems:
            lines = []
            for problem in output_problems:
                if not isinstance(problem, dict):
                    continue
                # A suite-level validator - a duplicate `test_id`, say - reports
                # an empty path. Naming it "(suite)" is what the branch above
                # already does, and is more honest than an empty prefix.
                path = problem.get("path") or "(suite)"
                kind = problem.get("type") or "invalid"
                message = problem.get("message") or ""
                lines.append(f"{path}: {kind} — {message}".rstrip(" —"))
            if lines:
                return lines

        return [exc.message]

    @staticmethod
    def _previous_suite_json(rejected: TestSuite | None, exc: AppError) -> str | None:
        """The rejected artifact, so the problem paths resolve to something.

        Two failure shapes reach the repair and only one of them produces a
        suite. A gate failure parsed cleanly, so the object is available and is
        re-serialized through the contract. A **schema** failure was rejected
        inside the provider before any `TestSuite` existed, and for that case
        the provider hands over the text it could not validate
        (`LLMError.raw_output`) - the only record of what the model wrote.

        Without it the repair prompt lists paths against output the model
        cannot see and its "change nothing else" instruction has nothing to
        refer to, which is how a repair that was asked to fix one field
        regenerated the whole suite instead. `FlowService._previous_flow_json`
        has done exactly this since M3; this is its counterpart.

        Re-indented when it parses as JSON and passed through untouched when it
        does not - the malformed-output case, where the broken text is
        precisely what needs correcting. Its size is already bounded by the
        call's `max_output_tokens`, so no cap is applied here.
        """
        if rejected is not None:
            return rejected.model_dump_json(indent=2)

        # `getattr`: only `LLMError` carries this, and a gate failure always
        # arrives with a parsed suite above.
        raw = getattr(exc, "raw_output", None)
        if not isinstance(raw, str) or not raw.strip():
            return None
        try:
            return json.dumps(json.loads(raw), indent=2)
        except ValueError:
            return raw

    # --- the provider call -----------------------------------------------------

    def _limits_for(self, purpose: str) -> _CallLimits:
        """The output ceiling and thinking level for one purpose.

        **The single place a test-generation call's ceiling is chosen**, which
        is what makes the pair auditable. Both ceilings come from `Settings`
        already resolved — `testgen_repair_output_ceiling` follows the
        generation ceiling unless an operator set a different one — so this
        method never re-applies a fallback. A live run truncated because the
        two numbers were independent literals that drifted: the generation went
        out at 40,000 and the repair at 16,000, which a repair returning the
        whole corrected suite cannot fit.
        """
        if purpose == REPAIR_PURPOSE:
            return _CallLimits(
                max_output_tokens=self._settings.testgen_repair_output_ceiling,
                thinking_level=self._settings.testgen_repair_thinking_level,
            )
        return _CallLimits(
            max_output_tokens=self._settings.testgen_max_output_tokens,
            thinking_level=self._settings.testgen_thinking_level,
        )

    def _call_suite_in_parts(
        self,
        session: Session,
        *,
        scope: _ApprovedScope,
        run: ProcessingRun,
        prompt: TestGenPrompt,
        purpose: str,
        attempt: int,
        store: Any = None,
    ) -> LLMResult[Any]:
        """One provider call, or several that finish one suite between them.

        **A suite is the largest single output in the system**, and a
        truncation here used to end the run with every case it had written
        discarded — the 2026-10-23 failure `build_suite_continuation_prompt`
        records. `app.flow.continuation` drives the parts; this supplies the
        three things it deliberately does not own:

        * **the call**, which stays `_call_provider`, so every part is
          budget-reserved before it is sent, reconciled against its real usage
          afterwards and written to `llm_calls`. A continuation therefore costs
          nothing in audit fidelity and cannot escape the run's money ceiling:
          `BudgetExceededError` from a later part propagates untouched.
        * **the schema**, which is this run's own catalogue-bound
          `GeneratedTestSuite` for the first part and the collections-only part
          model afterwards — because the real contract requires both case lists
          non-empty and a correct continuation may legitimately have nothing
          left to add to one of them. The *merged* suite still faces the whole
          contract, and then every validator in `_validate`.
        * **the prompt**, which for a continuation carries the ids already
          accepted, grouped by list.

        `attempt` is the repair attempt, not the part, so a continued attempt
        keeps one attempt's identity in the audit log while each of its parts
        is its own `llm_calls` row.
        """
        from app.flow.continuation import continuation_part_model

        schema = self._suite_schema(scope)
        contract = SUITE_CONTINUATION

        resumed, sink = self._suite_continuation_hooks(
            store, run=run, prompt=prompt, purpose=purpose
        )

        def call(active: type[Any], part_index: int, working: ContinuationState) -> LLMResult[Any]:
            current = prompt
            if working.accepted_count:
                current = build_suite_continuation_prompt(
                    prompt,
                    already_returned={
                        spec.name: working.bucket(spec)[1] for spec in contract.specs
                    },
                )
            return self._call_provider(
                session,
                scope=scope,
                run=run,
                prompt=current,
                purpose=purpose,
                attempt=attempt,
                schema=active,
            )

        outcome = run_with_continuation(
            schema=schema,
            contract=contract,
            call=call,
            continuation_schema=lambda _state: continuation_part_model(schema, contract),
            state=resumed,
            on_part=sink,
        )
        if outcome.continued:
            logger.info(
                "test generation completed in %d parts (%d cases)",
                outcome.parts_used,
                outcome.state.accepted_count,
            )
        return outcome.result

    def _suite_continuation_hooks(
        self,
        store: Any,
        *,
        run: ProcessingRun,
        prompt: TestGenPrompt,
        purpose: str,
    ) -> tuple[ContinuationState | None, Any]:
        """`(resumed_state, sink)` for a suite continuation, or `(None, None)`.

        **The fingerprint is request identity.** Stored parts answer one exact
        question, so the digest folds in the prompt version and this request's
        own catalogue alongside the purpose: a changed prompt or a different
        approved flow means the remaining cases would be asked for under
        different instructions, and continuing across that is how two eras of
        output end up in one suite.

        Persisting is best-effort. A part that cannot be written costs
        resumability, not correctness — the continuation carries on in memory
        and the merged suite still faces every validator.
        """
        if store is None:
            return None, None

        request = continuation_fingerprint(
            purpose,
            str(prompt.prompt_version),
            *prompt.segment_ids,
            *prompt.screen_ids,
        )

        def sink(state: ContinuationState) -> None:
            try:
                store.record_continuation(
                    run.id,
                    purpose=CONTINUATION_PURPOSE,
                    chunk_index=0,
                    segment_ids=list(prompt.segment_ids),
                    envelope=state.to_envelope(),
                    fingerprint=request,
                    prompt_version=prompt.prompt_version,
                )
            except Exception:  # never fatal - see the docstring
                logger.warning("could not persist suite continuation progress", exc_info=True)

        resumed: ContinuationState | None = None
        try:
            envelope = store.continuation_for(
                run.id,
                purpose=CONTINUATION_PURPOSE,
                chunk_index=0,
                fingerprint=request,
            )
            resumed = ContinuationState.from_envelope(envelope, SUITE_CONTINUATION)
        except Exception:  # pragma: no cover - defensive, same reasoning
            logger.warning("could not read suite continuation progress", exc_info=True)
        if resumed is not None and resumed.accepted_count:
            logger.info(
                "resuming test generation from %d already-accepted case(s)",
                resumed.accepted_count,
            )
        return resumed, sink

    def _call_provider(
        self,
        session: Session,
        *,
        scope: _ApprovedScope,
        run: ProcessingRun,
        prompt: TestGenPrompt,
        purpose: str,
        attempt: int,
        schema: type[Any] | None = None,
    ) -> LLMResult[GeneratedTestSuite]:
        """One provider call, budget-checked, then audited whether it succeeds.

        **The budget is checked first and can refuse the call.** `reserve`
        raises `BudgetExceededError` before the provider is touched, so a run
        that has spent its ceiling stops instead of overspending it. The
        reservation is then reconciled with the call's real usage — including a
        failed call's, because a response that arrived and was rejected was
        still generated and still billed.

        The project-wide ledger is enforced one layer further in, by the
        `BudgetedProvider` wrapper `app.llm.get_provider` returns, so a
        generation draws on the same cumulative ceiling as reconstruction and
        transcription without this module arranging it.
        """
        limits = self._limits_for(purpose)
        self._budget.reserve(purpose=purpose, max_output_tokens=limits.max_output_tokens)

        try:
            call_kwargs: dict[str, Any] = {
                # The strict generation contract, not the permissive stored
                # one: `GeneratedTestSuite` marks both case lists required and
                # non-empty, so the model cannot omit `developer` the way a real
                # run did. It subclasses `TestSuite`, so everything downstream
                # — validators, `append_version`, the stored artifact — is
                # unchanged.
                #
                # Bound to *this* request's catalogue by
                # `app.testgen.references`: `segment_id` is canonical-checked
                # when the response is parsed, and narrowed to an `enum` of the
                # permitted IDs whenever the catalogue is small enough to send.
                # A live run cited the literal string "segment_id" through the
                # unbound contract and spent both of its calls before the
                # traceability validator refused it.
                # The request's own contract unless a stage needs a
                # narrower one: the coverage pass asks for *additions*, which
                # may legitimately be all QA or all developer cases. See
                # `app.testgen.references.build_additions_model`.
                "schema": schema or self._suite_schema(scope),
                "prompt": prompt.user,
                "system": prompt.system,
                "purpose": purpose,
                # GEMINI_MODEL_TESTS / OPENROUTER_MODEL_TESTS / LLM_MODEL_TESTS:
                # without this every generation ran on the flow model.
                "model": self._settings.tests_model(),
                "max_output_tokens": limits.max_output_tokens,
                "thinking_level": limits.thinking_level,
            }
            active_images = _ACTIVE_FEEDBACK_IMAGES.get()
            if active_images:
                call_kwargs["images"] = active_images
            result = self.provider.generate_structured(**call_kwargs)
        except LLMError as exc:
            usage = exc.details.get("usage")
            self._budget.record(
                reserved=limits.max_output_tokens,
                input_tokens=int((usage or {}).get("input_tokens") or 0)
                if isinstance(usage, dict)
                else 0,
                output_tokens=int((usage or {}).get("output_tokens") or 0)
                if isinstance(usage, dict)
                else 0,
            )
            self._record_failed_call(
                session,
                scope=scope,
                run=run,
                prompt=prompt,
                purpose=purpose,
                attempt=attempt,
                exc=exc,
                limits=limits,
            )
            self._append_telemetry(
                run=run,
                scope=scope,
                prompt=prompt,
                purpose=purpose,
                attempt=attempt,
                status="failed",
                exc=exc,
                limits=limits,
            )
            raise

        self._budget.record(
            reserved=limits.max_output_tokens,
            input_tokens=result.usage.input_tokens,
            output_tokens=result.usage.output_tokens,
            thinking_tokens=int(result.response_metadata.get("thoughts_token_count") or 0),
        )
        # Recorded before validation: the call itself did complete, and a suite
        # that is about to be rejected still cost what it cost.
        self._record_llm_call(
            session,
            scope=scope,
            run=run,
            prompt=prompt,
            result=result,
            purpose=purpose,
            attempt=attempt,
            limits=limits,
        )
        self._append_telemetry(
            run=run,
            scope=scope,
            prompt=prompt,
            purpose=purpose,
            attempt=attempt,
            status="succeeded",
            result=result,
            limits=limits,
        )
        return result

    # --- loading ---------------------------------------------------------------

    def _load_scope(
        self,
        session: Session,
        *,
        project_id: uuid.UUID,
        screen_ids: Sequence[str] | None = None,
    ) -> _ApprovedScope:
        """The approved flow, its project and that project's segments.

        **This is the gate.** `approved_flow` raises `NotFoundError` both for an
        unknown project and for a project nobody has approved a flow for, and
        neither case gets as far as creating a `ProcessingRun` — there is
        nothing to record a run about.
        """
        approved = self._approvals.approved_flow(session, project_id=project_id)

        project = session.get(Project, project_id)
        if project is None:  # pragma: no cover - approved_flow already checked
            raise AppError(f"project {project_id} disappeared during generation")

        documents = list(
            session.execute(
                sa.select(Document)
                .where(Document.project_id == project_id)
                .order_by(Document.created_at, Document.id)
            ).scalars()
        )
        project_segments = self._load_segments(session, documents)

        # **The input scope.** Only the segments the approved flow actually
        # cites. A project accumulates everything ever ingested into it, and the
        # rest is not evidence for anything the approved flow says: sending all
        # 281 of the real ShopSphere scope spent a third of the input budget on
        # 142 segments the flow never used, and invited cases for behaviour the
        # flow does not represent.
        # **The subset, applied here and nowhere else.** Narrowing the flow at
        # the point it is loaded means every rule downstream - the prompt, the
        # case limits, the screen-coverage gate, traceability - judges the suite
        # against exactly what was asked for, with no branch anywhere asking
        # "was this a partial request?". The segment catalogue narrows with it,
        # so a case citing a segment that belongs only to an unselected screen
        # becomes a traceability failure: the scope tightens, never loosens.
        flow = approved.flow
        coverage = CoverageScope.whole(flow)
        if screen_ids is not None:
            if not self._settings.testgen_allow_screen_subset:
                raise AppError(
                    "generating tests for a subset of screens is disabled",
                    details={
                        "setting": "TESTGEN_ALLOW_SCREEN_SUBSET",
                        "requested_screen_count": len(list(screen_ids)),
                    },
                )
            flow, coverage = scope_flow_to_screens(flow, screen_ids)

        # **The catalogue, decided in one place.** With the directive policy off
        # this is exactly `_cited_segments(flow, project_segments)` in the same
        # order; with it on, the flow's citations are unchanged and a named,
        # classified subset of the uncited ones is admitted alongside them as
        # directives. The decision is handed the WHOLE project catalogue because
        # the classifier detects a running header by its repetition across the
        # document, which a pre-filtered list would hide.
        decision = decide_source_scope(
            project_segments,
            flow,
            enabled=self._settings.testgen_include_test_relevant_segments,
        )
        segments = list(decision.cited)
        directives = list(decision.directives)
        environment_segments = list(decision.environment)
        cited = flow.referenced_segment_ids()

        if not segments:
            raise AppError(
                "no source segments to generate test cases from",
                details={
                    "project_id": str(project_id),
                    "document_count": len(documents),
                    "project_segment_count": len(project_segments),
                    # Distinguishes "nothing ingested" from "the approved flow
                    # cites nothing this project still holds", which are
                    # different problems with different fixes.
                    "flow_cited_segment_count": len(cited),
                },
            )

        return _ApprovedScope(
            project=project,
            flow=flow,
            flow_version_id=approved.id,
            flow_version_no=approved.version_no,
            approval_id=approved.approval.id,
            segments=segments,
            documents=documents,
            project_segment_count=len(project_segments),
            coverage=coverage,
            directives=directives,
            environment_segments=environment_segments,
            source_scope=decision.to_dict(),
        )

    @staticmethod
    def _cited_segments(flow: Flow, segments: Sequence[SourceSegment]) -> list[SourceSegment]:
        """The project's segments that the approved flow actually cites.

        **The input scope of a test generation, in one place.** The approved
        flow is the specification; its `source_refs` are the evidence behind it.
        Everything else the project holds is material some other flow version,
        or no flow at all, was built from — not evidence for anything this flow
        says.

        Deterministic and stable:

        * order is `segments`' own, which `_load_segments` fixed as
          `(document.created_at, document.id, segment.ordinal)`, so the same
          project always yields the same catalogue in the same sequence;
        * de-duplicated inherently — `referenced_segment_ids` is a set and
          `source_segments.segment_id` is globally unique, so a segment cited
          twenty times across the flow appears exactly once here;
        * an intersection, not a lookup: a citation naming a segment the project
          no longer holds simply does not match, so a stale reference in an old
          approved flow narrows the catalogue instead of raising.
        """
        cited = flow.referenced_segment_ids()
        return [segment for segment in segments if segment.segment_id in cited]

    @staticmethod
    def _load_segments(session: Session, documents: Sequence[Document]) -> list[SourceSegment]:
        """Segments in deterministic reading order.

        Ordered by the document's ingestion time, then its id to break ties,
        then the segment's position within that document — so the same project
        always produces the same catalogue. The same order `app.flow.service`
        loads them in, so a suite and the flow it tests read the same evidence
        in the same sequence.
        """
        if not documents:
            return []
        return list(
            session.execute(
                sa.select(SourceSegment)
                .join(Document, Document.id == SourceSegment.document_id)
                .where(SourceSegment.document_id.in_([d.id for d in documents]))
                .order_by(Document.created_at, Document.id, SourceSegment.ordinal)
            ).scalars()
        )

    @staticmethod
    def _context(scope: _ApprovedScope) -> PromptContext:
        """The application and testing scope, for the prompt header."""
        project = scope.project
        website = project.website
        return PromptContext(
            project_name=project.name,
            project_description=project.description,
            website_name=website.name if website is not None else None,
            website_base_url=website.base_url if website is not None else None,
        )

    # --- the processing run ----------------------------------------------------

    def _new_budget(self) -> RunBudget:
        """This run's ceiling, from the test-generation settings.

        Built directly rather than through `RunBudget.from_settings`, which
        chooses between the two *flow* pairs. A generation is the initial call
        and at most one repair, so it carries its own pair and neither flow
        ceiling is touched.

        The bounded coverage passes are declared on top rather than folded into
        the setting. `testgen_max_provider_calls_per_run` means what it says -
        generation plus repair - and a pass that closes a coverage gap is
        planned work the audit asks for, decided before the suite is
        generated and already bounded by `testgen_max_gap_fill_passes`.
        Without this the last repair consumed the allowance and every gap-fill
        pass was skipped as unaffordable, which is the same conflation
        `RunBudget.admit_plan` exists to undo.
        """
        budget = RunBudget(
            max_calls=self._settings.testgen_max_provider_calls_per_run,
            max_output_tokens=self._settings.testgen_max_output_tokens_per_run,
            pricing=Pricing.from_settings(self._settings),
            # Both ceilings follow the deployment's stated policy. The
            # repair loop stays bounded without either of them: it is a
            # `range(MAX_REPAIR_ATTEMPTS + 1)` that cannot be re-entered. See
            # `RunBudget.enforce_calls`.
            enforce_output_tokens=self._settings.llm_budget_enforced,
            enforce_calls=self._settings.llm_budget_enforced,
        )
        budget.admit_plan(self._settings.testgen_max_gap_fill_passes, stage=COVERAGE_PURPOSE)
        return budget

    def _start_run(
        self,
        session: Session,
        scope: _ApprovedScope,
        *,
        feedback_metadata: dict[str, Any] | None = None,
    ) -> ProcessingRun:
        """Open the run, recording what it is generating from.

        Deliberately records the approved flow version and the approval that
        authorised it: "which sign-off produced these tests?" is the first
        question anyone asks of a stored suite, and the current flow version is
        not the answer.
        """
        run = ProcessingRun(
            project_id=scope.project.id,
            status=ProcessingRunStatus.RUNNING,
            started_at=datetime.now(UTC),
            input_summary={
                "stage": "test_generation",
                "flow_version_id": str(scope.flow_version_id),
                "flow_version_no": scope.flow_version_no,
                "approval_id": str(scope.approval_id),
                "document_ids": [str(document.id) for document in scope.documents],
                "document_count": len(scope.documents),
                "segment_count": len(scope.segments),
                # Both numbers, side by side: a reader can see that the
                # catalogue was narrowed to the approved flow's own citations
                # and by how much, which is the one fact that explains the
                # input-token figure in `llm_calls`.
                "project_segment_count": scope.project_segment_count,
                "screen_count": len(scope.flow.screens),
                "case_limits": {
                    "min_qa_per_screen": self._limits.min_qa_per_screen,
                    "max_qa_per_screen": self._limits.max_qa_per_screen,
                    "required_qa_cases": self._limits.required_qa(len(scope.flow.screens)),
                    "min_developer": self._limits.min_developer,
                    "max_developer": self._limits.max_developer,
                    "max_total": self._limits.max_total,
                },
                "max_repair_attempts": MAX_REPAIR_ATTEMPTS,
                "prompt_versions": {PURPOSE: PROMPT_VERSION},
                # R-17: the exact catalogue the prompt showed, so a later edit
                # or approval of this suite is held to the same citations.
                CATALOGUE_KEY: sorted(scope.allowed_segment_ids),
                **(
                    {"feedback_loop": dict(feedback_metadata)}
                    if feedback_metadata
                    else {}
                ),
            },
        )
        run.documents = list(scope.documents)
        session.add(run)
        session.flush()
        return run

    def _finish_run(
        self,
        session: Session,
        *,
        run: ProcessingRun,
        version_id: uuid.UUID,
        attempt: _Attempt,
    ) -> None:
        """Record success, and the artifact this run produced.

        `test_case_version_id` is the column migration `9a1c4e7b52d8` added for
        exactly this: before it, a test-generation run could not name what it
        made. `Project.status` is deliberately untouched.
        """
        run.status = ProcessingRunStatus.SUCCEEDED
        run.test_case_version_id = version_id
        run.completed_at = datetime.now(UTC)
        # Rebound so the JSONB column is marked dirty.
        run.input_summary = {
            **(run.input_summary or {}),
            "provider_calls": attempt.attempts_used,
            "repairs_used": attempt.attempts_used - 1,
            "run_budget": self._budget.to_metrics(),
            "project_budget": self._project_budget_metrics(),
            # Findings that did not block the run, kept with the run that
            # produced them: a reviewer opening a stored suite can see what the
            # gate could not prove, which is the whole reason the severity
            # exists. Capped like every other stored problem list.
            "quality_warnings": [
                problem.to_dict() for problem in attempt.warnings[:STORED_PROBLEM_LIMIT]
            ],
        }
        session.flush()

    def _park_failure(
        self, run: ProcessingRun, message: str, details: dict[str, Any] | None
    ) -> None:
        """Remember what a failed run needs to be finished, for `record_failed_run`."""
        self._pending_failure = {
            "run_id": run.id,
            "error_message": message,
            "error_details": dict(details or {}),
        }

    def record_failed_run(self) -> bool:
        """Give the last failed run a durable `failed` state. Safe to call always.

        **Call after the request's unit of work has been rolled back.** With
        resume enabled (the default), `_resumable_store` *commits* the run row as
        `running` before the first provider call, so the row survives the
        rollback while `_fail_run`'s flushed `failed` status does not. Without
        this, every refused, over-budget or invalid generation left a run that
        claimed to be running for ever. The write goes through the checkpoint
        store's own session, which is the connection that survives the rollback,
        and it only moves a run that is still `running` or `queued`, so calling
        it twice, or for a run that was never committed, changes nothing.

        Never raises: the run has already failed, and a bookkeeping error must
        not replace its real error.
        """
        pending, self._pending_failure = getattr(self, "_pending_failure", None), None
        if not pending:
            return False
        store = self._checkpoints()
        if store is None:
            return False
        try:
            if not store.run_is_visible(pending["run_id"]):
                return False
            return bool(
                store.record_run_failed(
                    pending["run_id"],
                    error_message=pending["error_message"],
                    error_details=pending["error_details"],
                )
            )
        except Exception:  # never raises - see the docstring
            logger.warning(
                "could not record the terminal state of run %s",
                pending["run_id"],
                exc_info=True,
            )
            return False

    def _fail_run(
        self,
        session: Session,
        *,
        run: ProcessingRun,
        exc: AppError,
        envelope: Any = None,
    ) -> None:
        """Record the failure on the run, then let the caller decide its fate.

        No `TestCaseVersion` exists at this point and none is created: the
        write happens only after `_generate_valid_suite` returns.

        The run row is updated and flushed rather than committed, like every
        other write here. A caller that rolls back loses it — which is M3's
        behaviour too — and a caller that commits keeps a run that says exactly
        what was wrong. `details` is the validator's own structured report, so
        it carries IDs, paths and counts and never source text or a credential.
        """
        run.status = ProcessingRunStatus.FAILED
        run.completed_at = datetime.now(UTC)
        run.error_message = exc.message
        run.error_details = exc.to_dict()
        run.input_summary = {
            **(run.input_summary or {}),
            "provider_calls": self._budget.calls_made,
            "run_budget": self._budget.to_metrics(),
            # Which of the five kinds of failure this was, and whether anything
            # was billed. See `app.flow.failures`.
            **failure_details(exc),
        }
        self._record_run_spend(run, envelope)
        session.flush()

    def _project_budget_metrics(self) -> dict[str, Any]:
        """The project-wide ledger's totals, for this run's audit record.

        Best-effort and read-only: a reporting query must not fail a generation
        that has already succeeded. Returns a disabled marker when no project
        ceiling is configured, so a run never *looks* guarded when it is not.
        The enforcing happens at the provider seam
        (`app.llm.budgeted.BudgetedProvider`), not here.
        """
        try:
            ledger = self.ledger
            if not ledger.enabled:
                return {"enabled": False}
            return {"enabled": True, **ledger.totals().to_metrics()}
        except Exception:  # pragma: no cover - reporting must never fail a run
            logger.warning("could not read the project budget totals", exc_info=True)
            return {"enabled": None}

    # --- audit -----------------------------------------------------------------

    def _append_telemetry(
        self,
        *,
        run: ProcessingRun,
        scope: _ApprovedScope,
        prompt: TestGenPrompt,
        purpose: str,
        attempt: int,
        status: str,
        limits: _CallLimits,
        result: LLMResult[Any] | None = None,
        exc: LLMError | None = None,
    ) -> None:
        """One line per provider call, written **outside** the transaction.

        The gap this closes. A generation that fails validation is rolled back
        with its run, so its `llm_calls` rows and its `processing_runs` row
        both disappear — which is right for the artifact and leaves the one
        case that most needs explaining with no record at all. After four
        rejected live runs the database could not answer "did the repair call
        run, and what did it return": every `processing_runs` row in the
        project said `succeeded`, because the failures had erased themselves.

        `app.flow.service` already solved this for reconstruction with the same
        helper, which commits to a file rather than the caller's session. This
        is the same call, from the other service, reusing
        `FLOW_TELEMETRY_DIR` — one cost record per project, not one per
        pipeline. Carries no prompt text and no credential; see
        `app.flow.telemetry`.

        Best-effort and never fatal: `append_call_telemetry` swallows its own
        IO errors, and a diagnostic must not fail a generation that worked.
        """
        directory = self._settings.flow_telemetry_dir
        if not directory:
            return

        usage = getattr(result, "usage", None)
        metadata = getattr(result, "response_metadata", {}) or {}
        details = exc.details if exc is not None else {}

        def _int(value: Any) -> int | None:
            return value if isinstance(value, int) and not isinstance(value, bool) else None

        reported = details.get("usage") if isinstance(details.get("usage"), dict) else {}
        append_call_telemetry(
            directory,
            CallTelemetry(
                run_id=str(run.id),
                project_id=str(scope.project.id),
                purpose=purpose,
                attempt=attempt,
                status=status,
                provider=getattr(result, "provider", None) or details.get("provider"),
                model=getattr(result, "model", None) or details.get("model"),
                max_output_tokens=limits.max_output_tokens,
                thinking_level=limits.thinking_level,
                # Which response contract this call asked for. The suite schema
                # is built per request - `app.testgen.references` narrows
                # `segment_id` to this catalogue - so "the test-generation
                # schema" is not one fixed thing, and a failed run that cannot
                # say which shape it was held to cannot be compared with one
                # that succeeded. Set by `app.llm.gemini` on both the result's
                # request metadata and a failure's details.
                response_schema=_as_str(_request_field(result, details, "response_schema")),
                response_schema_fingerprint=_as_str(
                    _request_field(result, details, "response_schema_fingerprint")
                ),
                prompt_version=prompt.prompt_version,
                segment_count=prompt.segment_count,
                input_tokens=getattr(usage, "input_tokens", None)
                or _int(reported.get("input_tokens")),
                output_tokens=getattr(usage, "output_tokens", None)
                or _int(reported.get("output_tokens")),
                thinking_tokens=_int(metadata.get("thoughts_token_count"))
                or _int(details.get("thoughts_token_count")),
                latency_ms=getattr(result, "latency_ms", None),
                stop_reason=getattr(result, "stop_reason", None) or details.get("stop_reason"),
                error_type=type(exc).__name__ if exc is not None else None,
                error_code=getattr(exc, "code", None) if exc is not None else None,
                calls_made=self._budget.calls_made,
                run_output_tokens=self._budget.output_committed,
            ),
        )

    def _record_llm_call(
        self,
        session: Session,
        *,
        scope: _ApprovedScope,
        run: ProcessingRun,
        prompt: TestGenPrompt,
        result: LLMResult[Any],
        purpose: str,
        attempt: int,
        limits: _CallLimits,
    ) -> LLMCall:
        """Audit a provider call that returned.

        Deliberately records shape, not content: no prompt text, no generated
        suite, no credentials. The same discipline, and the same columns, as
        `app.flow.service._record_llm_call`.
        """
        chosen = {
            "max_output_tokens": limits.max_output_tokens,
            "thinking_level": limits.thinking_level,
            **dict(result.request_metadata),
        }
        call = LLMCall(
            project_id=scope.project.id,
            processing_run_id=run.id,
            provider=result.provider,
            model=result.model,
            purpose=purpose,
            status=LLMCallStatus.SUCCEEDED,
            request_metadata={
                "prompt_version": prompt.prompt_version,
                "segment_count": prompt.segment_count,
                "screen_count": len(prompt.screen_ids),
                "attempt": attempt,
                "case_limit_total": prompt.limits.max_total,
                **chosen,
            },
            response_metadata={
                **result.response_metadata,
                "stop_reason": result.stop_reason,
                "usage": result.usage.to_dict(),
            },
            input_tokens=result.usage.input_tokens,
            output_tokens=result.usage.output_tokens,
            latency_ms=result.latency_ms,
        )
        session.add(call)
        session.flush()
        return call

    def _record_failed_call(
        self,
        session: Session,
        *,
        scope: _ApprovedScope,
        run: ProcessingRun,
        prompt: TestGenPrompt,
        purpose: str,
        attempt: int,
        exc: LLMError,
        limits: _CallLimits,
    ) -> LLMCall:
        """Audit a provider call that raised.

        The row records what the call *cost*, not only that it failed: a
        truncation or a schema rejection means output was generated and billed,
        and the provider reports those counts in `details["usage"]`.
        `exc.message` is the provider's own controlled string — never a
        traceback, a prompt or a credential.
        """
        usage = exc.details.get("usage")
        usage = usage if isinstance(usage, dict) else {}
        chosen = {
            "max_output_tokens": limits.max_output_tokens,
            "thinking_level": limits.thinking_level,
            **{
                key: value
                for key, value in exc.details.items()
                if key in {"endpoint", "auth", "model", "location", "project"}
            },
        }
        call = LLMCall(
            project_id=scope.project.id,
            processing_run_id=run.id,
            provider=str(exc.details.get("provider") or self.provider.name),
            model=str(exc.details.get("model") or ""),
            purpose=purpose,
            status=LLMCallStatus.FAILED,
            request_metadata={
                "prompt_version": prompt.prompt_version,
                "segment_count": prompt.segment_count,
                "screen_count": len(prompt.screen_ids),
                "attempt": attempt,
                **chosen,
            },
            response_metadata={"usage": usage} if usage else {},
            input_tokens=int(usage.get("input_tokens") or 0),
            output_tokens=int(usage.get("output_tokens") or 0),
            error_type=type(exc).__name__,
            error_message=exc.message,
        )
        session.add(call)
        session.flush()
        return call


def merge_additional_cases(accepted: TestSuite, additions: Any) -> tuple[TestSuite, int]:
    """The accepted suite plus any genuinely new cases from a coverage pass.

    Deterministic and conservative:

    * **Order is preserved.** Accepted cases keep their positions and the new
      ones follow, so a reviewer reading version N+1 finds version N's suite
      where it was.
    * **A repeated `test_id` is dropped, never merged.** The accepted case is
      the one that passed the gates; an addition claiming its ID is either a
      rewrite of work that was already right or an accident, and both are
      answered by keeping what was accepted.
    * **A case duplicating an accepted one's title on the same screen is
      dropped too.** That is the shape a count-inflating addition takes when it
      cannot reuse an ID.
    * Nothing is edited. This function adds or declines to add.

    Returns the merged suite and how many cases were actually added, so a
    caller can tell "the pass answered with nothing new" from "the pass
    answered".
    """
    payload = additions if isinstance(additions, dict) else additions.model_dump(mode="json")
    merged = accepted.model_dump(mode="json")

    taken = {
        str(case.get("test_id"))
        for key in ("qa", "developer")
        for case in (merged.get(key) or [])
        if isinstance(case, dict)
    }
    shapes = {
        (
            " ".join(str(case.get("title") or "").lower().split()),
            str(case.get("screen_id") or ""),
        )
        for key in ("qa", "developer")
        for case in (merged.get(key) or [])
        if isinstance(case, dict)
    }

    added = 0
    for key in ("qa", "developer"):
        for case in payload.get(key) or []:
            if not isinstance(case, dict):
                continue
            test_id = str(case.get("test_id") or "")
            shape = (
                " ".join(str(case.get("title") or "").lower().split()),
                str(case.get("screen_id") or ""),
            )
            if not test_id or test_id in taken or (shape[0] and shape in shapes):
                continue
            merged.setdefault(key, []).append(case)
            taken.add(test_id)
            shapes.add(shape)
            added += 1

    if not added:
        return accepted, 0
    # Through the stored contract, so an appended case is held to exactly what
    # every other case in the artifact was.
    return TestSuite.model_validate(merged), added


def _as_str(value: Any) -> str | None:
    """A recorded field as a string, or None when it is absent or not one."""
    return value if isinstance(value, str) else None


def _request_field(result: Any, details: dict[str, Any], key: str) -> Any:
    """One request fact, from a successful result or from a failure's details.

    `app.llm.gemini` records the response-schema identity in two places for
    exactly this reason: on `LLMResult.request_metadata` when the call
    returned, and in the error context when it did not. A caller that has to
    report both outcomes should not have to know which.
    """
    metadata = getattr(result, "request_metadata", None)
    if isinstance(metadata, dict) and key in metadata:
        return metadata[key]
    return details.get(key)


def _paths_citing_screen(suite: TestSuite, screen_id: str) -> list[str]:
    """JSON paths of the cases referencing one screen, for a repair prompt.

    Mirrors the paths `app.testgen.traceability.walk_claims` yields, so a
    reviewer and a repair round read one set of coordinates for both kinds of
    problem.
    """
    paths = [f"qa[{index}]" for index, case in enumerate(suite.qa) if case.screen_id == screen_id]
    paths += [
        f"developer[{index}]"
        for index, case in enumerate(suite.developer)
        if case.screen_id == screen_id
    ]
    return paths


def _cited_text(suite: TestSuite, segments: Sequence[SourceSegment]) -> dict[str, list[str]]:
    """Each QA case's `test_id` -> the text of the segments that case cites.

    The shape `app.testgen.quality` asks for, built once per validation. Only
    segments this scope actually holds are included, so a citation the
    traceability gate is about to reject contributes nothing here either.
    """
    by_id = {row.segment_id: row.text for row in segments}
    return {
        case.test_id: [by_id[ref.segment_id] for ref in case.source_refs if ref.segment_id in by_id]
        for case in suite.qa
    }


#: Kept under its old name: tests import it from here.
_segment_payload = segment_payload
