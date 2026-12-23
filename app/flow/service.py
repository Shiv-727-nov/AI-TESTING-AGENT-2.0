"""Flow reconstruction service (M3).

The DB-aware orchestration layer::

    SourceSegments -> prompt -> LLM -> Flow -> traceability -> FlowVersion

The service decides *how* the workflow runs; the model decides *what* the flow
contains. Nothing here re-implements prompt assembly (`app.flow.prompt`) or
the traceability rules (`app.flow.traceability`) — those stay pure and are
orchestrated from here.

**Bounded repair.** When an attempt produces unusable *output* — a flow that
fails traceability, or one the provider could not validate — the service may
re-ask, at most `Settings.flow_repair_attempts` times. The bound is a plain
`range`, never an open loop, so with the default of 1 a reconstruction makes
at most two provider calls. Infrastructure failures (auth, rate limit,
timeout, a refusal, a truncated response) are never repaired: asking again
does not fix them, and the repair prompt is larger than the original.

**Transactions.** Like `app.ingestion.service`, this module flushes and never
commits: the caller owns the transaction. A failed reconstruction therefore
leaves nothing behind — the `ProcessingRun` and `llm_calls` rows written along
the way are rolled back with everything else.

**Version promotion.** `flow_versions` carries a non-deferrable partial unique
index (`UNIQUE (project_id) WHERE is_current`), so the previous current row is
cleared and flushed *before* the new row is inserted. Doing it in the other
order trips the index — see `docs/ARCHITECTURE.md` -> Version promotion.

**What is stored.** `flow_versions.artifact` holds exactly the `Flow` dump and
nothing else, because it is read back with `Flow.model_validate`, which forbids
extra keys. Generation metadata — including every repair attempt — lives in
`processing_runs.input_summary` and `llm_calls`.
"""

import json
import logging
import time
import uuid
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Generic, TypeVar

import sqlalchemy as sa
from pydantic import BaseModel, ValidationError
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.core.authorship import ai_author
from app.core.errors import (
    AppError,
    BudgetExceededError,
    CompletenessError,
    LLMError,
    TraceabilityError,
)
from app.evidence.modality import segment_metadata
from app.evidence.provenance import stamp_stage
from app.evidence.spans import (
    apply_segment_spans,
    localise_references,
    locate_quotation,
    spans_by_segment,
)
from app.flow.action_schema import (
    plan_screen_actions_schema,
    run_with_action_schema_fallback,
)
from app.flow.batching import (
    CoverageLedger,
    ScreenBatch,
    plan_group_batches,
    plan_screen_batches,
)
from app.flow.budget import RunBudget
from app.flow.capture import RejectedAttempt, sanitized_diagnostic, write_rejected_attempt
from app.flow.checkpoints import (
    fingerprint_artifact,
    fingerprint_dependency,
    fingerprint_inputs,
)
from app.flow.completeness import (
    ACTION_KIND,
    OBSERVATION_KIND,
    CompletenessProblem,
    CompletenessReport,
    ConfidenceAdjustment,
    NavigationAdjustment,
    SourceEvidence,
    check_completeness,
    check_control_coverage,
    check_control_regression,
    check_interaction_confidence,
    check_interaction_coverage,
    check_representation_regression,
    ground_interaction_confidence,
    navigation_requirements,
    primary_host_of,
    resolve_navigation,
    validate_completeness,
)
from app.flow.continuation import (
    ContinuationContract,
    ContinuationState,
    continuation_fingerprint,
    run_with_continuation,
)
from app.flow.document import (
    DOCUMENT_STAGE1_PROMPT_VERSION,
    DocumentBatch,
    DocumentBatchDraft,
    DocumentFlowDraft,
    build_document_screens_prompt,
    build_document_screens_repair_prompt,
    merge_document_drafts,
    plan_document_batches,
    thin_screens,
    without_quotes,
)
from app.flow.failures import failure_details
from app.flow.navigation_schema import (
    plan_navigation_schema,
    run_with_schema_fallback,
)
from app.flow.prompt import (
    PROMPT_VERSION,
    STAGE1_PROMPT_VERSION,
    STAGE1B_PROMPT_VERSION,
    STAGE2_PROMPT_VERSION,
    TRANSCRIPT_NAVIGATION_PROMPT_VERSION,
    TRANSCRIPT_REPRESENTATION_PROMPT_VERSION,
    FlowPrompt,
    FlowPromptContext,
    build_continuation_prompt,
    build_flow_prompt,
    build_repair_prompt,
    build_screen_actions_prompt,
    build_screen_actions_repair_prompt,
    build_stage1_prompt,
    build_stage1_repair_prompt,
    build_stage2_prompt,
    build_stage2_repair_prompt,
    build_transcript_additions_prompt,
    build_transcript_evidence_repair_prompt,
    build_transcript_evidence_retry_prompt,
    build_transcript_extraction_prompt,
    build_transcript_flow_prompt,
    build_transcript_flow_repair_prompt,
    build_transcript_navigation_prompt,
    build_transcript_navigation_repair_prompt,
    build_transcript_representation_prompt,
)
from app.flow.schemas import (
    FlowVersionSummary,
    LLMCallSummary,
    ReconstructResponse,
    RunStatus,
    TokenUsage,
    TraceabilityReport,
)
from app.flow.scope import segment_payload
from app.flow.screen_binding import bind_screens
from app.flow.screen_refs import ground_screen_refs
from app.flow.source_coverage import audit_source_coverage
from app.flow.staged import (
    FlowDraft,
    NavigationPlan,
    ScreenActions,
    ScreenRequirement,
    WalkthroughFlowDraft,
    assemble_flow,
    attach_screen_actions,
    build_scoped_navigation_model,
    build_stage1_model,
)
from app.flow.telemetry import CallTelemetry, append_call_telemetry
from app.flow.traceability import Origin, validate_traceability
from app.flow.transcript import (
    CoverageReport,
    TranscriptAdditions,
    TranscriptChunk,
    TranscriptEvidence,
    TranscriptEvidenceBatch,
    attribute_screens,
    attributed_screens,
    audit_coverage,
    batch_evidence,
    build_evidence_model,
    build_transcript_additions_model,
    build_transcript_navigation_model,
    chunk_segments,
    defective_findings,
    merge_additions,
    merge_evidence,
    merge_navigation,
    navigation_conflicts,
    navigation_evidence,
    patch_ownership_problems,
    segments_for_second_look,
    splice_repaired_evidence,
)
from app.flow.versioning import append_version, version_summary
from app.llm.base import REPAIRABLE_OUTPUT, LLMProvider, LLMResult, LLMUsage
from app.llm.context import budget_context
from app.llm.ledger import PlannedCall
from app.llm.pricing import estimate_text_tokens
from app.models.artifact import FlowVersion
from app.models.document import Document, SourceSegment
from app.models.enums import ArtifactOrigin, LLMCallStatus, ProcessingRunStatus, ProjectStatus
from app.models.llm_call import LLMCall
from app.models.processing import ProcessingRun
from app.models.project import Project
from app.schemas.enums import SourceConfidence, SourceType
from app.schemas.flow import Action, Flow, NavigationEdge, Screen
from app.schemas.source import SourceRef as SourceRefSchema
from app.schemas.source import SourceSegment as SourceSegmentSchema

#: The window `_pace_input_tokens` measures over. A minute, because that is
#: the unit provider rate limits are expressed in.
_TOKEN_WINDOW_SECONDS = 60.0

logger = logging.getLogger(__name__)

#: Recorded in `llm_calls.purpose` for the first attempt.
PURPOSE = "flow_reconstruction"

#: Recorded in `llm_calls.purpose` for every repair attempt, so repair spend
#: separates from initial generation with a plain GROUP BY.
#: How a unit stopped, recorded in `processing_run_chunks.error_details` and
#: echoed on the error a caller sees. `ChunkStatus.FAILED` says a unit is
#: unfinished; these say why, which is what decides whether retrying it is
#: sensible:
#:
#: * `execution_failed` - a call was made and did not produce usable output.
#: * `stopped_at_ceiling` - a configured technical ceiling refused the call
#:   before it was made, so nothing was spent and the unit is untried. Retried
#:   as soon as the ceiling allows, which for a resumed run is immediately.
#:
#: Carried in the existing structured diagnostic rather than as a new status:
#: `chunk_status` is a native database enum, so a fourth value would mean a
#: migration plus every reader, resume path and test updated, for a distinction
#: the error metadata already has room to express.
#: Distinguishes "the caller passed no store" from "the caller passed None",
#: which means a store was looked for and is unavailable. Only the first
#: should make a callee go and acquire one.
_UNSET: Any = object()

CHUNK_EXECUTION_FAILED = "execution_failed"
CHUNK_STOPPED_AT_CEILING = "stopped_at_ceiling"

REPAIR_PURPOSE = "flow_reconstruction_repair"

#: Staged generation's purposes. Distinct values so a GROUP BY separates the
#: two stages, their repairs, and the single-pass path from each other. All
#: fit `llm_calls.purpose` (VARCHAR(64)), so no migration is needed.
STAGE1_PURPOSE = "flow_reconstruction_stage1"
STAGE1_REPAIR_PURPOSE = "flow_reconstruction_stage1_repair"
#: Stage 1b runs once per screen that has recorded interactions, so these
#: appear many times in one reconstruction where the others appear once.
STAGE1B_PURPOSE = "flow_reconstruction_stage1_actions"
STAGE1B_REPAIR_PURPOSE = "flow_reconstruction_stage1_actions_repair"
STAGE2_PURPOSE = "flow_reconstruction_stage2"
STAGE2_REPAIR_PURPOSE = "flow_reconstruction_stage2_repair"

#: The document path's two calls. Named apart from the capture stages so one
#: `llm_calls` row never has to be guessed at: a run that reconstructed a PDF
#: and a run that reconstructed a recording are different work against
#: different evidence, and the audit says which happened.
#: `app.llm.context.budget_context(stage=...)` for this service, so a refusal
#: says which workflow was refused without naming an individual purpose.
RECONSTRUCTION_STAGE = "flow_reconstruction"

DOCUMENT_STAGE1_PURPOSE = "flow_reconstruction_document_screens"
DOCUMENT_STAGE1_REPAIR_PURPOSE = "flow_reconstruction_document_screens_repair"
DOCUMENT_STAGE2_PURPOSE = "flow_reconstruction_document_navigation"
DOCUMENT_STAGE2_REPAIR_PURPOSE = "flow_reconstruction_document_navigation_repair"

#: Which collection each continuable stage can be finished in parts, keyed by
#: the purpose that asks for it. A stage absent from here is not continued and
#: behaves exactly as it always has — a truncation ends it.
#:
#: **Declared per purpose rather than per model**, because the purpose is what
#: a call site, a checkpoint and an `llm_calls` row all already agree on, and
#: because the same model can be asked for under two purposes with different
#: continuation sense. `identity_fields` is what the exclusion list is written
#: from, so it has to be the field the *source contract* makes unique — see
#: `app.schemas.flow.Screen`, which enforces `screen_id` uniqueness, and
#: `Action`, which enforces `action_id` within a screen.
#:
#: Stage 2's navigation is deliberately **absent**: an edge has no id of its
#: own, so two edges are distinguishable only by their whole body, and an
#: exclusion list of bodies is the size problem a continuation exists to
#: escape. A navigation answer that does not fit needs a smaller batch, which
#: `_batched_navigation` already provides.
CONTINUABLE_STAGES: dict[str, ContinuationContract] = {
    STAGE1_PURPOSE: ContinuationContract(
        collection="screens",
        identity_fields=("screen_id",),
        item_label="screen",
        # Flow-level claims a part may also make about what it saw. Unioned
        # across parts for the reason `_reconcile_drafts` unions them across
        # batches: dropping one loses evidence.
        secondary_collections=("rules", "source_refs"),
    ),
    STAGE1B_PURPOSE: ContinuationContract(
        collection="actions",
        identity_fields=("action_id",),
        item_label="action",
    ),
    DOCUMENT_STAGE1_PURPOSE: ContinuationContract(
        collection="screens",
        identity_fields=("screen_id",),
        item_label="screen",
        # `supporting_quotes` belongs with the screens it was read for, so a
        # part that contributes screens must be able to contribute their
        # quotations too — otherwise every screen a continuation adds loses the
        # quotation its evidence spans are localised from.
        secondary_collections=("rules", "source_refs", "supporting_quotes"),
    ),
}

#: The transcript path's purposes. Extraction appears once per chunk, so it
#: appears many times in one reconstruction; the others appear at most once.
TRANSCRIPT_EXTRACT_PURPOSE = "flow_transcript_extract"
TRANSCRIPT_EXTRACT_REPAIR_PURPOSE = "flow_transcript_extract_repair"
#: The re-read of segments one chunk's first call passed over. A distinct
#: purpose so the recall that the second look recovers separates from the first
#: pass with a plain GROUP BY, and so its cost is visible. Appears at most once
#: per chunk. Fits `llm_calls.purpose` (VARCHAR(64)), so no migration is needed.
TRANSCRIPT_SECOND_LOOK_PURPOSE = "flow_transcript_extract_second_look"
TRANSCRIPT_SECOND_LOOK_REPAIR_PURPOSE = "flow_transcript_extract_second_look_repair"
TRANSCRIPT_FLOW_PURPOSE = "flow_transcript_reconstruct"
TRANSCRIPT_FLOW_REPAIR_PURPOSE = "flow_transcript_reconstruct_repair"
#: The navigation half of transcript synthesis, split out so its schema can be
#: narrowed to the IDs the first half declared. Its own purpose so the extra
#: call is visible in `llm_calls` and in the cost telemetry.
TRANSCRIPT_NAVIGATION_PURPOSE = "flow_transcript_navigation"
TRANSCRIPT_NAVIGATION_REPAIR_PURPOSE = "flow_transcript_navigation_repair"
#: Representing the findings synthesis did not carry, a bounded batch at a
#: time. Its own purpose, and deliberately not a "repair": nothing was invalid.
#: One call was asked to represent every requirement at once and answered with a
#: summary, which is a question asked at the wrong granularity rather than bad
#: output to re-ask for. Fits `llm_calls.purpose` (VARCHAR(64)).
TRANSCRIPT_REPRESENT_PURPOSE = "flow_transcript_represent"
TRANSCRIPT_REPRESENT_REPAIR_PURPOSE = "flow_transcript_represent_repair"
TRANSCRIPT_REPAIR_PURPOSE = "flow_transcript_coverage_repair"
#: The targeted evidence repair: re-asks only for the findings a chunk's
#: citation check rejected, instead of regenerating the whole batch.
TRANSCRIPT_EVIDENCE_REPAIR_PURPOSE = "flow_transcript_evidence_repair"

#: Key in `LLMError.details` listing the `evidence_id`s a citation check
#: rejected. What makes the repair targetable: without it the only possible
#: re-ask was "send the whole batch again".
DEFECTIVE_EVIDENCE_IDS = "defective_evidence_ids"


@dataclass(frozen=True)
class _CallLimits:
    """The output ceiling and thinking level one purpose is allowed.

    Two controls, chosen together and per purpose, because on Gemini 3 thinking
    is charged as output and counted *inside* the ceiling — so a stage with an
    unbounded thinking default can exhaust its ceiling before emitting any JSON,
    which is how a real 36-segment extraction repair was truncated.

    A purpose with no entry falls back to the configured global ceiling and the
    model's own thinking default, which is exactly the walkthrough path's
    existing behaviour. That fallback is what keeps this change additive: the
    staged and single-pass paths are untouched.
    """

    max_output_tokens: int
    thinking_level: str | None = None
    #: How many re-asks this purpose may make, or `None` to use the global
    #: `flow_repair_attempts`.
    #:
    #: **Why per purpose.** The global setting is 0 in this deployment, which is
    #: right for the stages it was chosen for - a transcript extraction that
    #: fails is usually failing for a reason another identical ask will not fix,
    #: and each re-ask is a full-price call. But the document screens stage
    #: fails in a way a re-ask *does* fix: the contract requires at least one
    #: element and one action across the draft, the rejection names exactly what
    #: was missing, and the repair prompt hands the model its own rejected answer
    #: and tells it to add what it left out. At 0 that recoverable failure was
    #: fatal - a real run returned 3 screens with elements and no actions and
    #: ended there, with the call already paid for and nothing persisted.
    #:
    #: Bounded the same way as the global one, by the same `range` in
    #: `_run_stage`, so "one repair" means exactly two calls for that stage and
    #: no loop is possible.
    repair_attempts: int | None = None


def _transcript_call_limits(settings: Settings) -> dict[str, _CallLimits]:
    """Per-purpose limits for the transcript path, from configuration.

    Scoped to the transcript purposes on purpose. The walkthrough path
    (`flow_reconstruction*`, `flow_reconstruction_stage*`) is deliberately
    absent, so nothing about its requests changes: it keeps the global
    `llm_max_output_tokens` and sends no thinking configuration, exactly as
    before. A repair shares its stage's limits, because it is the same work
    asked again.
    """
    extraction = _CallLimits(
        settings.transcript_extraction_max_output_tokens,
        settings.transcript_extraction_thinking_level,
    )
    second_look = _CallLimits(
        settings.transcript_second_look_max_output_tokens,
        settings.transcript_second_look_thinking_level,
    )
    synthesis = _CallLimits(
        settings.transcript_synthesis_max_output_tokens,
        settings.transcript_synthesis_thinking_level,
    )
    navigation = _CallLimits(
        settings.transcript_navigation_max_output_tokens,
        settings.transcript_navigation_thinking_level,
    )
    coverage_repair = _CallLimits(
        settings.transcript_coverage_repair_max_output_tokens,
        settings.transcript_coverage_repair_thinking_level,
    )
    representation = _CallLimits(
        settings.transcript_representation_max_output_tokens,
        settings.transcript_representation_thinking_level,
    )
    return {
        TRANSCRIPT_EXTRACT_PURPOSE: extraction,
        TRANSCRIPT_EXTRACT_REPAIR_PURPOSE: extraction,
        # The targeted repair asks for a handful of findings, so it lives within
        # the second-look ceiling rather than extraction's.
        TRANSCRIPT_EVIDENCE_REPAIR_PURPOSE: second_look,
        TRANSCRIPT_SECOND_LOOK_PURPOSE: second_look,
        TRANSCRIPT_SECOND_LOOK_REPAIR_PURPOSE: second_look,
        TRANSCRIPT_FLOW_PURPOSE: synthesis,
        TRANSCRIPT_FLOW_REPAIR_PURPOSE: synthesis,
        TRANSCRIPT_NAVIGATION_PURPOSE: navigation,
        TRANSCRIPT_NAVIGATION_REPAIR_PURPOSE: navigation,
        TRANSCRIPT_REPRESENT_PURPOSE: representation,
        TRANSCRIPT_REPRESENT_REPAIR_PURPOSE: representation,
        TRANSCRIPT_REPAIR_PURPOSE: coverage_repair,
    }


def _document_call_limits(settings: Settings) -> dict[str, _CallLimits]:
    """Per-purpose limits for the document path, from configuration.

    The document path had no entry at all, so both its stages ran on the global
    `llm_max_output_tokens`. That is also the number the *reservation* prices,
    which is why one refused batch quoted a worst case of 5.216: 8,320 estimated
    input tokens plus the full 16,000-token output allowance. Giving each stage
    its own setting makes that lever reachable per stage - lowering the screen
    batch's ceiling no longer lowers every other purpose's with it.

    The defaults are the values these stages already ran with, so no request
    changes until an operator lowers one. A repair shares its stage's limits,
    because it is the same work asked again.
    """
    screens = _CallLimits(
        settings.flow_document_screens_max_output_tokens,
        settings.flow_document_screens_thinking_level,
        repair_attempts=settings.flow_document_repair_attempts,
    )
    navigation = _CallLimits(
        settings.flow_document_navigation_max_output_tokens,
        settings.flow_document_navigation_thinking_level,
        repair_attempts=settings.flow_document_repair_attempts,
    )
    return {
        DOCUMENT_STAGE1_PURPOSE: screens,
        DOCUMENT_STAGE1_REPAIR_PURPOSE: screens,
        DOCUMENT_STAGE2_PURPOSE: navigation,
        DOCUMENT_STAGE2_REPAIR_PURPOSE: navigation,
    }


def _capture_call_limits(settings: Settings) -> dict[str, _CallLimits]:
    """The one capture purpose that needs more than the global ceiling.

    Kept apart from `_transcript_call_limits` so that function stays true to
    its name and its docstring: nothing about the transcript path changes here,
    and nothing here is read by it.

    Only stage 1, and only its ceiling and thinking level. Stage 1b and stage 2
    answer about a single screen and about edges between already-declared
    screens respectively, and neither has been observed near the limit, so both
    stay on the global fallback. A repair shares its stage's limits, because it
    is the same work asked again.

    **`thinking_level` is now stated rather than left unset**, which is a
    change in what is *said*, not in what the model may spend. Unset does not
    mean thinking is off: it means the model's own default, which on Gemini 3
    is unbounded and was measured taking 70-97% of the output ceiling in this
    project's audit log. `FLOW_STAGE1_THINKING_LEVEL` defaults to `high`
    because this is the most substantive single call the walkthrough path makes
    - it reads a whole capture and writes every screen with its controls - and
    thinking bills inside `flow_stage1_max_output_tokens`, so the two are
    chosen together. Setting it to null restores the previous request exactly.
    """
    stage1 = _CallLimits(
        settings.flow_stage1_max_output_tokens,
        settings.flow_stage1_thinking_level,
        # `None` keeps the global `flow_repair_attempts`, which is what this
        # stage has always used, so the default changes nothing. What it adds
        # is the lever: this stage's rejection names the screens that are short
        # of their recorded controls and by how many, and the repair prompt
        # returns the model's own answer with that list - the recoverable case
        # the document path already sets its own count for.
        repair_attempts=settings.flow_capture_repair_attempts,
    )
    return {
        STAGE1_PURPOSE: stage1,
        STAGE1_REPAIR_PURPOSE: stage1,
    }


#: The document-metadata key M2 already uses to record what an input *is*, as
#: distinct from the container it arrived in: `app.ingestion.adapters.walkthrough`
#: writes "walkthrough", the JSON adapter "json", `app.ingestion.audio` "audio".
INPUT_FORMAT_KEY = "input_format"

#: The one value this path adds to that vocabulary. Deliberately the only
#: addition: the marker answers "is this a conversation?" and nothing else.
TRANSCRIPT_INPUT_FORMAT = "transcript"

_StageOutput = TypeVar("_StageOutput")


def _capture_problems(problems: Sequence[Any]) -> list[dict[str, Any]]:
    """Problem entries for a capture file, whatever shape the error carried.

    A traceability or citation failure carries dicts; `CompletenessError.problems`
    carries prompt-ready *strings*, and those were being filtered out — so the
    one field that named the unrepresented requirement came through as `[]` and
    a real investigation had to reconstruct it from the database. Strings are now
    wrapped rather than dropped.
    """
    kept: list[dict[str, Any]] = []
    for problem in problems:
        if isinstance(problem, dict):
            kept.append(problem)
        elif isinstance(problem, str) and problem.strip():
            kept.append({"detail": problem})
    return kept


def _is_transcript_document(document: Document) -> bool:
    """Whether one document's content is a conversation.

    `==`, not `is`: `source_type` is a `SourceType` once loaded, but a row
    written in the current session still holds whatever the caller assigned, and
    `SourceType` is a `StrEnum` so value equality covers both.
    """
    metadata = document.metadata_ or {}
    return (
        metadata.get(INPUT_FORMAT_KEY) == TRANSCRIPT_INPUT_FORMAT
        or document.source_type == SourceType.TRANSCRIPT
    )


@dataclass(frozen=True)
class _LoadedScope:
    """Everything the reconstruction needs from the database, read once."""

    project: Project
    documents: list[Document]
    segments: list[SourceSegment]

    @property
    def allowed_segment_ids(self) -> frozenset[str]:
        return frozenset(row.segment_id for row in self.segments)

    @property
    def segment_payloads(self) -> list[SourceSegmentSchema]:
        """The segments as the pure layers see them, in load order."""
        return [segment_payload(row) for row in self.segments]

    @property
    def evidence(self) -> SourceEvidence:
        """What the source material records, for the completeness guard.

        Empty for prose sources, which carry no observation metadata, so
        the guard makes no demand of a flow reconstructed from a
        specification or a transcript.
        """
        return SourceEvidence.from_segments(self.segment_payloads)

    @property
    def is_transcript(self) -> bool:
        """Whether this scope is a conversation rather than prose or a capture.

        Read off explicit input metadata, never guessed. Two markers, because a
        conversation arrives in two different ways:

        * `input_format == "transcript"` — the content-kind marker the caller
          supplies at ingestion. A conversation is routinely circulated as a PDF
          or a DOCX, and the real ShopSphere transcript is a PDF: its document
          row is indistinguishable from an ordinary requirements PDF in every
          field, down to the segment metadata, differing only in the words. So
          the kind has to be *stated*, and this is where it is stated. The
          container format is untouched by it — a marked PDF is still parsed by
          `PDFAdapter`, because what parses the bytes and what the bytes *are*
          are different questions.
        * `SourceType.TRANSCRIPT` — what `app.ingestion.adapters.transcript`
          records for a native `.vtt`, `.srt` or `.transcript`. Kept so rows
          ingested before the marker existed keep routing as they did.

        Nothing here reads text, a filename, or a language, so the answer is the
        same for an English, Hinglish or Tamil conversation whatever it arrived
        in. An unmarked PDF, DOCX, TXT or Markdown matches neither clause and
        keeps exactly the reconstruction it has today.

        A walkthrough capture is `HTML` carrying `input_format ==
        "walkthrough"`, so it matches neither clause and can never contend with
        this path.

        **Every** document must be a transcript, not merely one of them. A run
        produces a single `Flow`, so a project that mixes a conversation with a
        specification cannot be reconstructed two ways and merged; routing it
        here would change the behaviour of mixed and static projects that work
        today, which this path must not do. A mixed project therefore keeps the
        existing reconstruction, and the cost — that its transcript half does
        not get evidence extraction — is a stated limitation rather than a
        silent one.
        """
        return (
            bool(self.documents)
            # A recorded capture is never a conversation, whatever metadata says.
            # Adapters merge `raw.metadata` last, so a caller who marked a
            # `.walkthrough.json` upload as a transcript would overwrite the
            # walkthrough adapter's own `input_format` and reroute it. The
            # observation metadata on the segments cannot be overwritten that
            # way, so it is the signal that settles it.
            and not self.evidence.observed
            and all(_is_transcript_document(document) for document in self.documents)
        )

    @property
    def transcript_segments(self) -> list[SourceSegmentSchema]:
        """The conversation's segments, in catalogue order.

        Every segment the scope loaded, deliberately. `is_transcript` is already
        unanimous over the documents, so there is nothing here that is not part
        of the conversation — and filtering by *segment* `source_type` would be
        actively wrong: a conversation circulated as a PDF has `pdf` segments,
        which is exactly the case the content-kind marker exists to serve. An
        earlier version filtered, and extracted nothing at all from the real
        ShopSphere document.
        """
        return self.segment_payloads

    @property
    def transcript_origin_segments(self) -> list[SourceSegmentSchema]:
        """The segments belonging to this project's conversation documents.

        For the **mixed** path only. `transcript_segments` deliberately returns
        everything, which is right when `is_transcript` has already established
        that every document is a conversation. Here it has not, so the
        conversation has to be separated from the specification it arrived
        beside — by *document*, never by segment `source_type`, because a
        conversation circulated as a PDF has `pdf` segments.

        A document whose segments carry observation metadata is excluded
        however it is labelled. `_is_transcript_document` reads
        `metadata.input_format` and `source_type`, and a caller can set both on
        an upload; the observation metadata the walkthrough adapter writes onto
        each segment cannot be overwritten that way, so it is what settles it.
        That is the same reasoning `is_transcript` applies project-wide, applied
        per document because a mixed project may legitimately hold a capture
        *and* a conversation.
        """
        observed_documents = {
            segment.document_id
            for segment in self.segments
            if isinstance(segment.metadata_, dict)
            and segment.metadata_.get(OBSERVATION_KIND) is not None
        }
        transcript_documents = {
            document.id
            for document in self.documents
            if _is_transcript_document(document) and document.id not in observed_documents
        }
        return [
            segment_payload(segment)
            for segment in self.segments
            if segment.document_id in transcript_documents
        ]

    @property
    def has_transcript_portion(self) -> bool:
        """Whether some — not necessarily all — of this project is a conversation."""
        return bool(self.transcript_origin_segments)

    @property
    def is_mixed_transcript(self) -> bool:
        """Whether this scope is a conversation *plus* something else.

        True only when a transcript portion exists and `is_transcript` is
        false, so the three existing routes are mutually exclusive with this
        one by construction: an all-transcript project is `is_transcript`, a
        project with no conversation has no transcript portion, and a project
        that is only a capture has neither.

        Says nothing about the feature flag — the caller decides whether to act
        on it, so a test can assert the shape of a project independently of
        whether this build would route it that way.
        """
        return self.has_transcript_portion and not self.is_transcript


@dataclass(frozen=True)
class _StageResult(Generic[_StageOutput]):
    """One stage that ran to a validated output, and what it cost."""

    output: _StageOutput
    result: LLMResult[Any]
    attempts_used: int


@dataclass(frozen=True)
class _FailedRun:
    """What it takes to give a failed run a terminal state, parked until it can.

    `reconstruct` knows all of this at the moment it fails and cannot act on
    it: its own transaction holds the `processing_runs` row lock, so the write
    has to wait for the unit of work to be resolved. See
    `FlowReconstructionService.record_failed_run`.

    `error_details` is assembled at failure time rather than kept as the
    exception, because the exception goes on to be mapped to a response and a
    reader of this row must see what the failure was, not what it became.
    """

    run_id: uuid.UUID
    project_id: uuid.UUID
    previous_project_status: ProjectStatus
    error_message: str
    error_details: dict[str, Any]


@dataclass(frozen=True)
class _ActionPass:
    """What stage 1b produced, across every screen it ran for."""

    by_screen: dict[str, list[Action]]
    results: tuple[LLMResult[Any], ...]
    attempts_used: int


@dataclass(frozen=True)
class _EvidencePass:
    """One chunk's accepted evidence, and every call it took to get there.

    `results` is a tuple rather than one result because a targeted repair is an
    extra call whose cost belongs to the same chunk.
    """

    output: TranscriptEvidenceBatch
    results: tuple[LLMResult[Any], ...]
    attempts_used: int


@dataclass(frozen=True)
class _Attempt:
    """The provider calls that produced a flow the validators accepted.

    `results` holds one entry per stage — a single-pass reconstruction has one,
    a staged one has two — so the response can report the whole cost rather
    than the last call's share of it.
    """

    flow: Flow
    results: tuple[LLMResult[Any], ...]
    report: Any
    attempts_used: int

    @property
    def result(self) -> LLMResult[Any] | None:
        """The final call, which names the provider and model that answered.

        `None` when the reconstruction made no call at all. That is reachable
        now that batches are checkpointed: a resumption of a run whose every
        batch already completed assembles the flow from stored output and asks
        the provider nothing. It is a successful run with no provider to name,
        which is different from a failed one — so the callers that report a
        provider and a model handle the absence rather than this inventing one.
        """
        return self.results[-1] if self.results else None

    @property
    def usage(self) -> LLMUsage:
        """Token usage summed across every stage."""
        return LLMUsage(
            input_tokens=sum(r.usage.input_tokens for r in self.results),
            output_tokens=sum(r.usage.output_tokens for r in self.results),
            cache_read_input_tokens=sum(r.usage.cache_read_input_tokens for r in self.results),
            cache_creation_input_tokens=sum(
                r.usage.cache_creation_input_tokens for r in self.results
            ),
        )

    @property
    def latency_ms(self) -> int | None:
        """Total latency across stages, or None when no stage reported one."""
        measured = [r.latency_ms for r in self.results if r.latency_ms is not None]
        return sum(measured) if measured else None


def _rule_ids(flow: Flow) -> tuple[str, ...]:
    """Every rule ID in `flow`, flow-level and screen-scoped, in order."""
    return (
        *(rule.rule_id for rule in flow.rules),
        *(rule.rule_id for screen in flow.screens for rule in screen.rules),
    )


class FlowReconstructionService:
    """Reconstructs a project's flow from its ingested source segments.

    `provider` is injectable so tests drive the seam with a fake; left unset it
    is resolved through `app.llm.get_provider`, lazily, so constructing the
    service needs no API key.
    """

    def __init__(
        self,
        *,
        provider: LLMProvider | None = None,
        settings: Settings | None = None,
        max_segments: int | None = None,
        checkpoint_store: Any = None,
        ledger: Any = None,
    ) -> None:
        self._provider = provider
        self._ledger = ledger
        self._settings = settings if settings is not None else get_settings()
        # Configuration owns the limit; an explicit argument still wins, which
        # is what the pure prompt layer's own parameter remains there for.
        self.max_segments = (
            max_segments if max_segments is not None else self._settings.flow_max_segments
        )
        self._call_limits = _transcript_call_limits(self._settings)
        # Kept in its own map rather than merged into the one above, because
        # `_pace` reads that map's keys as its definition of a transcript
        # call: merging would have rate-paced the walkthrough path, which is
        # not what giving one stage a bigger ceiling is supposed to do.
        self._capture_call_limits = _capture_call_limits(self._settings)
        # And a third map, for the document path, kept separate for the same
        # reason: `_pace` must not start pacing document batches because they
        # were given their own ceilings.
        self._document_call_limits = _document_call_limits(self._settings)
        # Replaced per `reconstruct` call. A fresh budget here means a service
        # constructed once and used twice cannot have the first run's spend
        # starve the second, and that a direct `_call_provider` in a test still
        # has a guard rather than an attribute error.
        self._budget = RunBudget.from_settings(self._settings)
        #: When the last paced call was issued, for `_pace`. `None` means "no
        #: call yet", so the first call of a run is never delayed.
        self._last_call_monotonic: float | None = None
        #: Set when `reconstruct` fails and cleared by `record_failed_run`,
        #: which the router calls once the failing transaction is resolved.
        #: Parked rather than written, because this service's own session holds
        #: the row lock the write needs — see `_FailedRun`.
        self._pending_failure: _FailedRun | None = None
        #: (monotonic, estimated input tokens) for recent transcript calls, for
        #: `_pace_input_tokens`. Oldest first; entries age out of the window.
        self._input_token_window: deque[tuple[float, int]] = deque()
        #: Durable per-batch checkpoints. Its sessions are its own, so a
        #: checkpoint survives the rollback of the run that produced it — which
        #: also means it needs its own factory, and therefore its own engine.
        #: Injectable because the default reaches for `app.db.SessionLocal`, and
        #: a caller running against a different database (a test, or a second
        #: deployment) would otherwise have its checkpoints written to, and read
        #: from, the wrong one.
        self._checkpoint_store: Any = checkpoint_store

    @property
    def provider(self) -> LLMProvider:
        if self._provider is None:
            from app.llm.factory import get_provider

            self._provider = get_provider(self._settings)
        return self._provider

    # --- the workflow ----------------------------------------------------------

    def reconstruct(
        self,
        session: Session,
        *,
        project_id: uuid.UUID,
        document_ids: Sequence[uuid.UUID] | None = None,
        created_by: str | None = None,
    ) -> ReconstructResponse:
        """Reconstruct and persist one immutable `FlowVersion`.

        Flushes but never commits. Raises `AppError` when there is nothing to
        reconstruct from, `LLMError` when the provider fails or returns
        something unusable, and `TraceabilityError` when the generated flow
        does not honour the source-traceability contract — in which case no
        `FlowVersion` is written, however many repair attempts were allowed.
        """
        scope = self._load_scope(session, project_id=project_id, document_ids=document_ids)
        # One budget per run, replacing any previous one, and sized for the
        # strategy this run will take: the transcript ceiling bounds a call count
        # that grows with the transcript, while the walkthrough path keeps a
        # generous runaway stop because one call per screen is its design.
        # A mixed run takes the **transcript** pair, never the walkthrough one.
        # Its cost is driven by extraction, which grows with the conversation,
        # so that is the ceiling that has to bind — and a capture sitting
        # alongside must not be able to buy the looser walkthrough runaway stop.
        # The pair is per *run* and every stage reserves against it, so base
        # reconstruction, extraction and representation share one allowance.
        self._budget = RunBudget.from_settings(
            self._settings,
            transcript=scope.is_transcript or self._mixed_transcript_enabled(scope),
        )

        run = self._start_run(session, scope)
        # Captured *before* the transition, because it is what a failed run
        # restores. `ProjectStatus` has no failure value, so a run that stops
        # returns the project to where it actually was rather than leaving it
        # reading `flow_generating` for ever. See
        # `CheckpointStore.record_run_failed`.
        previous_project_status = scope.project.status
        scope.project.status = ProjectStatus.FLOW_GENERATING
        session.flush()

        # **Every call this run makes is attributed and bounded here.** The
        # project id and this run's own money ceiling travel out of band - see
        # `app.llm.context` for why the provider seam cannot take them as
        # arguments - so the three budget levels apply to every stage below
        # without any stage having to remember them.
        with budget_context(
            settings=self._settings,
            project_id=scope.project.id,
            run_id=run.id,
            stage=RECONSTRUCTION_STAGE,
        ) as llm_budget:
            try:
                attempt = self._generate_for(session, scope=scope, run=run)
            except AppError as exc:
                # The diagnostic reference. `setdefault` because a nested stage
                # may already have stamped its own.
                exc.details.setdefault("run_id", str(run.id))
                # **And what it will take to give the row a terminal state.**
                #
                # This used to say the `processing_runs` row is rolled back with
                # the unit of work, so the id survived only in the telemetry
                # file and the capture filenames. That stopped being true when
                # `_checkpointing` began committing the run before batching, to
                # give checkpoints something to reference — and nothing was
                # added to finish the row off. A failed staged run therefore
                # left `status = 'running'` with no error and no
                # `completed_at`, which is what the API reports: YTM run
                # `e9a9ca5d` was still claiming to be running when it was
                # examined, having been refused by the provider.
                #
                # **Recorded here, written later, and the order is not a
                # detail.** The write has to happen on a second connection, for
                # the reason the checkpoints do — this session is the one that
                # gets rolled back. But this session still *holds a row lock* on
                # `processing_runs`, so an `UPDATE` from anywhere else blocks on
                # it until it is released, which is after this exception has
                # propagated. Writing from here deadlocks the request against
                # itself; it was tried, and it hangs. So the facts are parked
                # and `record_failed_run` is called by the caller once the unit
                # of work is resolved.
                self._pending_failure = _FailedRun(
                    run_id=run.id,
                    project_id=scope.project.id,
                    previous_project_status=previous_project_status,
                    error_message=exc.message,
                    error_details={
                        **exc.details,
                        **failure_details(exc),
                        "diagnostic": sanitized_diagnostic(exc),
                    },
                )
                raise
            except Exception as exc:
                # Not an `AppError` - a database or coding error. The run must
                # still reach a terminal state, so it is parked the same way.
                self._pending_failure = _FailedRun(
                    run_id=run.id,
                    project_id=scope.project.id,
                    previous_project_status=previous_project_status,
                    error_message="flow reconstruction failed unexpectedly",
                    error_details={"code": "internal_error", "error_type": type(exc).__name__},
                )
                raise
            finally:
                # Recorded whether the run succeeded or failed. A failed run's
                # spend is the spend most worth knowing about: the forensic audit
                # that prompted this found paid calls whose only surviving record
                # was the ledger, because the run row rolled back with them.
                self._record_run_spend(run, llm_budget)

        try:
            version = self._persist_version(
                session,
                scope=scope,
                flow=attempt.flow,
                created_by=created_by,
                result=attempt.result,
            )
            self._finish_run(session, run=run, version=version, scope=scope, attempt=attempt)
            session.flush()
            session.refresh(version)
        except Exception as exc:
            # The model's work succeeded but storing it did not. Without this,
            # a run committed by `_checkpointing` stayed `running` and the
            # project stayed `flow_generating` for ever (review item R-13).
            self._pending_failure = _FailedRun(
                run_id=run.id,
                project_id=scope.project.id,
                previous_project_status=previous_project_status,
                error_message=(
                    exc.message if isinstance(exc, AppError) else "the flow could not be stored"
                ),
                error_details={"code": "persist_failed", "error_type": type(exc).__name__},
            )
            raise

        return ReconstructResponse(
            processing_run_id=run.id,
            status=RunStatus(run.status.value),
            flow_version=self._summary(version, attempt.flow),
            traceability=TraceabilityReport.from_report(attempt.report),
            budget=self._budget_report(scope, envelope=llm_budget.run),
            source_coverage=self._source_coverage(scope, attempt.flow),
            llm=LLMCallSummary(
                # A fully-reused resumption named no provider because it asked
                # none. Reported as such rather than as a provider that did not
                # answer, which is what inventing a name here would say.
                provider=attempt.result.provider if attempt.result else "reused",
                model=attempt.result.model if attempt.result else "reused",
                # Summed across stages, so a staged reconstruction reports what
                # it actually cost rather than only its final call.
                tokens=TokenUsage.from_usage(attempt.usage),
                latency_ms=attempt.latency_ms,
            ),
        )

    def _generate_for(
        self, session: Session, *, scope: _LoadedScope, run: ProcessingRun
    ) -> _Attempt:
        """Choose the strategy this source calls for, and run it.

        Extracted from `reconstruct` so the whole dispatch sits inside one
        `app.llm.context.budget_context`; the selection itself is unchanged.
        """
        # Strategy selection, in one place. A walkthrough capture and a
        # conversation are different enough kinds of source that one prompt
        # cannot serve both: the capture states a fact per segment, the
        # conversation buries its requirements in prose. Transcript is the only
        # kind routed away from the existing paths, and it is identified by the
        # input kind ingestion recorded — never by language, filename or text.
        if scope.is_transcript:
            attempt = self._generate_transcript_flow(session, scope=scope, run=run)
        elif self._mixed_transcript_enabled(scope):
            # A conversation beside a specification or a capture. Composed from
            # the existing stages rather than a fourth pipeline: see
            # `_generate_mixed_flow`.
            attempt = self._generate_mixed_flow(session, scope=scope, run=run)
        elif self._uses_staged_generation(scope):
            # Staged generation, for the sources it was built for: a capture,
            # whose recorded observations are what gives every stage its rigour.
            #
            # **The condition is `screens`, not `is_empty`.** They are not the
            # same question. `SourceEvidence.is_empty` is the gate the
            # *validation* rules honour and its docstring says it is
            # "deliberately unchanged by the addition of `screens`", because a
            # screen observation on its own implies no claim that could be
            # missing. So a real capture that recorded screens but no controls,
            # interactions or navigations is `is_empty` — and routing on that
            # would send it down the prose path, which is the opposite of the
            # intent. `screens` is what answers "did this source observe an
            # application", which is the question that decides the strategy.
            # Stage 2 picks its `action_id` from an enumeration of what stage 1
            # declared on that screen, so it cannot cite an action from another
            # screen the way a single unrestricted response did.
            #
            # **Observed evidence is a precondition, not a preference.** Asked
            # of prose it produced a skeleton: a 7-page PDF of 79 segments came
            # back as 7 screens with zero elements, zero actions and zero
            # per-screen rules, and the same specification reconstructed
            # single-pass gave 20 elements and 8 actions. Three things in this
            # path are driven by observations and so demand nothing without
            # them — `_reconstruct_actions` iterates
            # `interactions_by_screen()` and never runs; the per-screen element
            # and action instruction in `app.flow.prompt.build_stage1_prompt`
            # is only added for observed screens; and
            # `app.flow.completeness` accepts a screen with no elements and no
            # actions when there is no evidence to compare it against. Stage
            # 1's own tendency to return zero actions, which
            # `app.flow.staged.ScreenActions` documents and stage 1b exists to
            # correct, is therefore unmitigated and unchecked for prose.
            attempt = self._generate_staged_flow(session, scope=scope, run=run)
        elif self._reconstructs_a_document(scope):
            # A document: a specification, a pasted requirement, a PDF. Two
            # calls, for the reasons `app.flow.document` sets out - one
            # single-pass call had to mint an `action_id` namespace and
            # reference it in the same answer, and a real 32-segment PDF came
            # back with three screens, no elements, no actions and three edges
            # citing actions it had never declared.
            #
            # The capture path above is untouched by this: it is chosen first,
            # by the same `_uses_staged_generation` predicate it always was,
            # and this branch is reached only when a project records no
            # observation at all.
            attempt = self._generate_document_flow(session, scope=scope, run=run)
        else:
            # The single-call path, unchanged: a document with
            # `flow_staged_generation` turned off, which is the documented way
            # back to one call against the full `Flow` contract.
            prompt = self._build_prompt(scope)
            attempt = self._generate_valid_flow(session, scope=scope, run=run, prompt=prompt)
        return attempt

    # --- generation, with bounded repair -------------------------------------------

    def _run_stage(
        self,
        session: Session,
        *,
        scope: _LoadedScope,
        run: ProcessingRun,
        prompt: FlowPrompt,
        schema: type[BaseModel],
        purpose: str,
        repair_purpose: str,
        finalize: Callable[[LLMResult[Any]], _StageOutput],
        repair: Callable[..., FlowPrompt] = build_repair_prompt,
        continuation: ContinuationContract | None = None,
        continuation_sink: Callable[[ContinuationState], None] | None = None,
        continuation_state: ContinuationState | None = None,
        expected_total: int | None = None,
    ) -> _StageResult[_StageOutput]:
        """Ask until `finalize` accepts the output, or the repair bound is spent.

        The bounded-repair loop, generalized over what is being asked for.
        `finalize` validates the provider's output and returns whatever the
        caller needs from it, raising `LLMError`, `TraceabilityError` or
        `CompletenessError` when the output is unusable — the failures a re-ask
        can address.

        At most `flow_repair_attempts` re-asks **per stage**, so a staged
        reconstruction is bounded at `2 * (flow_repair_attempts + 1)` calls.
        The bound is a plain `range`, never an open loop.

        **`continuation` makes an attempt multi-part.** Given a contract, a
        `MAX_TOKENS` failure stops being the end of the attempt: the complete
        items are kept and the remainder is asked for, until one part finishes
        the collection. `finalize` is then handed the *merged* result and does
        not know a continuation happened, which is the point — every bound,
        traceability rule and completeness check still judges the total.

        The two loops nest in the order that makes sense: continuation handles
        "the answer did not fit" inside one attempt, and repair handles "the
        answer was wrong" across attempts. A continuation that cannot finish
        raises `IncompleteOutput`, which is not repairable, so it ends the
        stage rather than buying the same truncation again.

        `continuation_sink` is called with the state after every part, which is
        where the caller persists it; `continuation_state` is a restored
        envelope, so a resumed run starts mid-answer. Both are optional and a
        stage without them is simply not resumable, exactly as a stage without
        a checkpoint store is not.
        """
        # Per purpose where one is configured, the global setting otherwise. The
        # bound is still a plain `range` below, so a stage with one repair makes
        # at most two calls and an open loop remains impossible.
        max_repairs = self._repairs_allowed(purpose)
        current = prompt

        for attempt_no in range(max_repairs + 1):
            stage_purpose = purpose if attempt_no == 0 else repair_purpose
            rejected: BaseModel | None = None
            try:
                result = self._call_possibly_in_parts(
                    session,
                    scope=scope,
                    run=run,
                    prompt=current,
                    schema=schema,
                    purpose=stage_purpose,
                    attempt=attempt_no,
                    contract=continuation,
                    sink=continuation_sink,
                    # Only the first attempt resumes a stored continuation. A
                    # repair is a fresh question about a rejected answer, so
                    # carrying the previous attempt's parts into it would merge
                    # two different answers.
                    state=continuation_state if attempt_no == 0 else None,
                    expected_total=expected_total,
                )
                # Kept before `finalize` so a rejected artifact is still
                # available to the repair prompt and the capture file.
                rejected = result.parsed if isinstance(result.parsed, BaseModel) else None
                return _StageResult(
                    output=finalize(result), result=result, attempts_used=attempt_no + 1
                )
            except (LLMError, TraceabilityError, CompletenessError) as exc:
                # Before the raise/repair decision, so the last attempt — the
                # one that actually propagates — is captured too.
                self._capture_rejected(
                    scope=scope,
                    run=run,
                    prompt=current,
                    purpose=stage_purpose,
                    attempt=attempt_no,
                    exc=exc,
                    rejected=rejected,
                )
                if attempt_no >= max_repairs or not self._is_repairable(exc):
                    self._record_attempt(
                        exc,
                        attempt=attempt_no,
                        max_repairs=max_repairs,
                        purpose=stage_purpose,
                    )
                    raise
                current = repair(
                    prompt,
                    problems=self._problem_lines(exc),
                    previous_json=self._previous_flow_json(rejected, exc),
                )

        # `range(max_repairs + 1)` always yields at least one iteration, and
        # every path in it either returns or raises.
        raise AssertionError("unreachable: the repair loop is bounded and total")

    def _continuation_hooks(
        self,
        store: Any,
        *,
        run: ProcessingRun,
        purpose: str,
        chunk_index: int,
        segment_ids: Sequence[str],
        fingerprint: str,
        prompt_version: int | None = None,
        screen_key: str | None = None,
    ) -> tuple[
        ContinuationContract | None,
        Callable[[ContinuationState], None] | None,
        ContinuationState | None,
    ]:
        """`(contract, sink, resumed_state)` for one continuable unit.

        One helper rather than three call-site blocks, because the three are a
        single decision: a stage is continuable, its parts are persisted, and a
        previous run's parts are restored, or none of that happens. Returning a
        `None` contract turns the whole mechanism off for this call, which is
        what a stage with no entry in `CONTINUABLE_STAGES` gets.

        **The fingerprint is request identity, not segment identity.** Stored
        parts are an answer to one exact question, so the digest folds the
        prompt version in alongside the segments: a changed prompt means the
        remaining items would be asked for under different instructions, and
        continuing across that is how two eras of output end up in one
        artifact. The segment digest alone is what a *completed* checkpoint is
        keyed by, and `record_completed` overwrites this row with it when the
        unit finishes.

        **Persisting is best-effort and never fatal.** A part that cannot be
        written costs resumability, not correctness: the continuation carries on
        in memory and the stage still validates the whole. Losing the run to a
        checkpointing failure would be the worse trade.
        """
        contract = CONTINUABLE_STAGES.get(purpose)
        if contract is None or store is None:
            return contract, None, None

        request = continuation_fingerprint(
            fingerprint, purpose, str(prompt_version), screen_key or ""
        )

        def sink(state: ContinuationState) -> None:
            try:
                store.record_continuation(
                    run.id,
                    purpose=purpose,
                    chunk_index=chunk_index,
                    segment_ids=segment_ids,
                    envelope=state.to_envelope(),
                    fingerprint=request,
                    prompt_version=prompt_version,
                    screen_key=screen_key,
                )
            except Exception:  # never fatal - see the docstring
                logger.warning(
                    "could not persist continuation progress for %s/%d",
                    purpose,
                    chunk_index,
                    exc_info=True,
                )

        resumed: ContinuationState | None = None
        try:
            envelope = store.continuation_for(
                run.id, purpose=purpose, chunk_index=chunk_index, fingerprint=request
            )
            resumed = ContinuationState.from_envelope(envelope, contract)
        except Exception:  # pragma: no cover - defensive, same reasoning
            logger.warning(
                "could not read continuation progress for %s/%d",
                purpose,
                chunk_index,
                exc_info=True,
            )
        if resumed is not None and resumed.accepted_count:
            logger.info(
                "resuming %s/%d from %d already-accepted %ss",
                purpose,
                chunk_index,
                resumed.accepted_count,
                contract.item_label,
            )
        return contract, sink, resumed

    def _call_possibly_in_parts(
        self,
        session: Session,
        *,
        scope: _LoadedScope,
        run: ProcessingRun,
        prompt: FlowPrompt,
        schema: type[BaseModel],
        purpose: str,
        attempt: int,
        contract: ContinuationContract | None,
        sink: Callable[[ContinuationState], None] | None = None,
        state: ContinuationState | None = None,
        expected_total: int | None = None,
    ) -> LLMResult[Any]:
        """One provider call, or several that finish one answer between them.

        With no contract this *is* `_call_provider` — the common path adds one
        branch and no behaviour. With one, `app.flow.continuation` drives the
        parts and this supplies the two things it deliberately does not own:

        * **the call**, which stays `_call_provider`, so every part is
          budget-reserved before it is sent, reconciled against its real usage
          afterwards, written to `llm_calls`, paced and recorded in telemetry.
          A continuation therefore costs nothing in audit fidelity and cannot
          escape the run's money ceiling — `BudgetExceededError` from a later
          part propagates untouched and ends the stage.
        * **the prompt**, which for part 0 is the stage's own and afterwards is
          `build_continuation_prompt` over it, carrying the identities already
          accepted so the model is told what not to repeat.

        `attempt` is the repair attempt, not the part, so a continued attempt
        keeps one attempt's identity in the audit log while each of its parts
        is its own `llm_calls` row.
        """
        if contract is None:
            return self._call_provider(
                session,
                scope=scope,
                run=run,
                prompt=prompt,
                schema=schema,
                purpose=purpose,
                attempt=attempt,
            )

        def call(
            active: type[BaseModel], part_index: int, working: ContinuationState
        ) -> LLMResult[Any]:
            current = prompt
            if working.accepted_count:
                current = build_continuation_prompt(
                    prompt,
                    collection=contract.collection,
                    # Grouped by collection where the contract has more than
                    # one, so the model is told which list each id came from
                    # and a reader of the prompt can see it too.
                    already_returned=(
                        {spec.name: working.bucket(spec)[1] for spec in contract.specs}
                        if contract.also
                        else working.identities
                    ),
                    item_label=contract.item_label,
                    expected_total=expected_total,
                )
            return self._call_provider(
                session,
                scope=scope,
                run=run,
                prompt=current,
                schema=active,
                purpose=purpose,
                attempt=attempt,
            )

        outcome = run_with_continuation(
            schema=schema,
            contract=contract,
            call=call,
            state=state,
            on_part=sink,
        )
        if outcome.continued:
            logger.info(
                "%s completed in %d parts (%d %ss)",
                purpose,
                outcome.parts_used,
                outcome.state.accepted_count,
                contract.item_label,
            )
        return outcome.result

    def _generate_valid_flow(
        self, session: Session, *, scope: _LoadedScope, run: ProcessingRun, prompt: FlowPrompt
    ) -> _Attempt:
        """Single-pass generation: one `Flow` per call, repaired if rejected.

        The default strategy, unchanged in behaviour: with
        `flow_repair_attempts` at 0 this is one call and the first failure
        propagates untouched.
        """

        evidence = scope.evidence

        def finalize(result: LLMResult[Any]) -> tuple[Flow, Any]:
            flow = self._validated_output(result, Flow, purpose=PURPOSE)
            report = validate_traceability(
                flow, scope.allowed_segment_ids, origin=Origin.AI_GENERATED
            )
            # Traceability checks the claims that are present; completeness
            # checks the recorded observations are claimed at all.
            validate_completeness(flow.screens, evidence, navigation=flow.navigation, stage=PURPOSE)
            return flow, report

        stage = self._run_stage(
            session,
            scope=scope,
            run=run,
            prompt=prompt,
            schema=Flow,
            purpose=PURPOSE,
            repair_purpose=REPAIR_PURPOSE,
            finalize=finalize,
        )
        flow, report = stage.output
        return _Attempt(
            flow=flow,
            results=(stage.result,),
            report=report,
            attempts_used=stage.attempts_used,
        )

    def _generate_staged_flow(
        self, session: Session, *, scope: _LoadedScope, run: ProcessingRun
    ) -> _Attempt:
        """Two-call generation: screens and actions first, then navigation.

        Stage 1 is validated by assembling the real `Flow` with no navigation,
        so every rule the single-pass path enforces is enforced here too, by
        the same code. Stage 2 is asked against a schema built from the IDs
        stage 1 actually declared, so an unknown `action_id` cannot be emitted.

        **Including the per-screen rule.** Stage 2 asks
        `build_scoped_navigation_model`, a `oneOf` over one variant per screen:
        each pins `from_screen_id` to one screen and narrows `action_id` to the
        actions *that* screen declared, null-only where it declared none. The
        flat `build_navigation_model` this replaces accepted any declared
        action from any screen, which is how a live prose run emitted
        `cart -> checkout-action` and lost the whole reconstruction to
        `Flow._check_references`. That validator still runs at assembly and is
        unchanged — it is now a backstop rather than the only guard.
        """
        context = self._context(scope)
        segments = scope.segment_payloads
        evidence = scope.evidence

        # Recorded screens shape the *request*, not just the verdict: each slot
        # carries the minimums that screen's own observations imply, so a draft
        # with an empty `actions` list is no longer schema-valid where the source
        # recorded an interaction. Prose records no screens, so it asks for the
        # unmodified `FlowDraft` exactly as before.
        requirements = [ScreenRequirement(*entry) for entry in evidence.screen_requirements()]
        # The recorder's key for each screen, by position: the contract the
        # prompt states ("one screen per entry in OBSERVED SCREENS, in that
        # order"), the schema's `min_length` backs, and `_reconstruct_actions`
        # already matches actions on. Passing it to the control check is what
        # makes "represented" mean "represented on the screen it was observed
        # on" rather than anywhere in the flow.
        screen_keys = [requirement.screen_key for requirement in requirements]

        # Bounded units, but only for a capture that does not fit one call.
        #
        # **Two conditions, each with a failure behind it.**
        #
        # The first is the catalogue size, unchanged. `flow_max_segments` is a
        # refusal threshold: above it `build_flow_prompt` refuses outright, so
        # a single call is not an option at all and the batched path is what
        # replaces that refusal.
        #
        # The second is the *answer* size, and it is new. A segment count
        # measures the question; `app.flow.completeness` requires an element
        # for every recorded control, so what stage 1 must write is set by the
        # screens' control inventory and not by how many observations recorded
        # it. A 108-segment capture of a content-dense application — a quarter
        # of the cap, so the first condition was nowhere near — recorded 384
        # controls across 16 screens and asked one call for 384 fully-cited
        # elements. It answered with 46: complete, un-truncated, schema-valid
        # at the provider, and refused by the per-screen element floor with the
        # run's only call already paid for. Nothing could see that demand,
        # because neither the catalogue size nor the character count counts
        # what has to be written.
        #
        # **Why the answer size and not the planner's verdict.** The planner
        # would also divide a capture that merely has many segments — the
        # 219-segment fixtures the regression suite is built from plan as four
        # batches — and those captures reconstruct correctly in one call today.
        # Splitting them would buy nothing and cost three more calls per run.
        # So the trigger stays on the two dimensions with a demonstrated
        # failure behind them, and the segment and character bounds keep doing
        # what they always did: sizing the units, once something has decided
        # there will be units.
        #
        # The cap is not raised and no evidence is dropped to fit under it.
        # And only when a batch would actually fit the cap: an operator who
        # lowers `max_segments` below one batch is asking for a refusal, not
        # for silent division into units that would themselves be refused — so
        # that configuration keeps the loud failure it has always produced.
        can_batch = self._settings.flow_batch_max_segments <= self.max_segments
        # One per recorded control, which is exactly what the stage-1 schema
        # floor and `check_control_coverage` go on to require of the answer.
        element_demand = sum(requirement.min_elements for requirement in requirements)
        over_cap = len(segments) > self.max_segments
        if can_batch and (over_cap or element_demand > self._settings.flow_batch_max_elements):
            batches = plan_screen_batches(
                evidence,
                segments,
                max_segments=self._settings.flow_batch_max_segments,
                max_chars=self._settings.flow_batch_max_chars,
                max_elements=self._settings.flow_batch_max_elements,
            )
            # Above the cap one batch is still the batched path, because a
            # single call is not an option there. Under it, a plan of one batch
            # means the demand sits on a single screen — which a batch cannot
            # divide, since a screen is never split — so the single-call path
            # below is used unchanged rather than wrapped in machinery that
            # would change nothing about the request.
            if batches and (over_cap or len(batches) > 1):
                return self._generate_batched_flow(
                    session,
                    scope=scope,
                    run=run,
                    context=context,
                    segments=segments,
                    evidence=evidence,
                    batches=batches,
                )

        # The single-call path is continuable too. It is reached when the demand
        # sits on one screen, which a batch cannot divide — so if that one
        # screen's answer does not fit, there is no smaller request to fall back
        # to and finishing it in parts is the only way through. Index 0 because
        # a single call is batch 0 of one, which is also what makes a stored
        # continuation from this path findable.
        continuation, sink, resumed = self._continuation_hooks(
            self._resumable_store(session, run),
            run=run,
            purpose=STAGE1_PURPOSE,
            chunk_index=0,
            segment_ids=[segment.segment_id for segment in segments],
            fingerprint=fingerprint_inputs(segments),
            prompt_version=STAGE1_PROMPT_VERSION,
        )
        stage1 = self._stage1_draft(
            session,
            scope=scope,
            run=run,
            context=context,
            segments=segments,
            evidence=evidence,
            requirements=requirements,
            screen_keys=screen_keys,
            continuation=continuation,
            continuation_sink=sink,
            continuation_state=resumed,
        )
        draft = stage1.output
        actions = self._reconstruct_actions(
            session, scope=scope, run=run, draft=draft, evidence=evidence, context=context
        )
        draft = attach_screen_actions(draft, actions.by_screen)

        # Both stages that produce claims have now answered, so the artifact is
        # judged whole — by the same validators, unchanged. A per-screen gate
        # already rejected an incomplete answer where a repair could still fix
        # it; this catches anything those gates cannot see on their own.
        partial = self._assembled(draft.to_flow, result=stage1.result, purpose=STAGE1B_PURPOSE)
        validate_traceability(partial, scope.allowed_segment_ids, origin=Origin.AI_GENERATED)
        validate_completeness(
            draft.screens,
            evidence,
            include_navigation=False,
            stage=STAGE1B_PURPOSE,
            screen_keys=self._aligned_keys(draft.screens, evidence, screen_keys),
        )

        # The edges a rejected stage-2 attempt did represent, so a repair is
        # judged against it rather than against nothing.
        previous_navigation: list[NavigationEdge] = []
        settled_navigation: list[NavigationAdjustment] = []

        def finalize_flow(result: LLMResult[Any]) -> tuple[Flow, Any]:
            plan = self._validated_output(result, NavigationPlan, purpose=STAGE2_PURPOSE)
            # Which action caused a movement, and whether two edges are one
            # movement, are answers the capture holds: `trigger_index` names
            # the cause outright. `resolve_navigation` takes them from the
            # record where they are unambiguous and leaves them alone where
            # they are not, so the checks below still have the last word.
            edges, adjusted = resolve_navigation(plan.navigation, draft.screens, evidence)
            flow = self._assembled(
                lambda: assemble_flow(draft, NavigationPlan(navigation=edges)),
                result=result,
                purpose=STAGE2_PURPOSE,
            )
            report = validate_traceability(
                flow, scope.allowed_segment_ids, origin=Origin.AI_GENERATED
            )
            regressions = check_representation_regression(
                draft.screens,
                flow.screens,
                evidence,
                previous_navigation=previous_navigation,
                navigation=flow.navigation,
                screen_keys=screen_keys,
            )
            problems = [
                *regressions,
                *check_completeness(
                    flow.screens,
                    evidence,
                    navigation=flow.navigation,
                    screen_keys=screen_keys,
                ).problems,
            ]
            if problems:
                previous_navigation[:] = flow.navigation
                self._check(problems, evidence=evidence, stage=STAGE2_PURPOSE)
            settled_navigation.extend(adjusted)
            return flow, report

        stage2 = self._run_stage(
            session,
            scope=scope,
            run=run,
            prompt=build_stage2_prompt(
                context,
                segments,
                screens_to_actions=draft.actions_by_screen(),
                # The recorded transitions, with each one's endpoints and the
                # action the recorder attributes each to. Without them the
                # request showed no movements and no citations, so neither
                # identity nor cause was answerable from it.
                movements=navigation_requirements(draft.screens, evidence, screen_keys=screen_keys),
                max_segments=self.max_segments,
            ),
            schema=build_scoped_navigation_model(draft.screens),
            purpose=STAGE2_PURPOSE,
            repair_purpose=STAGE2_REPAIR_PURPOSE,
            finalize=finalize_flow,
            repair=build_stage2_repair_prompt,
        )
        flow, report = stage2.output
        if settled_navigation:
            run.input_summary = {
                **(run.input_summary or {}),
                "navigation_resolved": [adjustment.to_dict() for adjustment in settled_navigation],
            }

        return _Attempt(
            flow=flow,
            results=(stage1.result, *actions.results, stage2.result),
            report=report,
            attempts_used=stage1.attempts_used + actions.attempts_used + stage2.attempts_used,
        )

    def _generate_document_flow(
        self, session: Session, *, scope: _LoadedScope, run: ProcessingRun
    ) -> _Attempt:
        """Two-call reconstruction for a document: screens, then navigation.

        The same shape as `_generate_staged_flow` and for the same reason -
        the second call chooses `action_id` from an enumeration of what the
        first actually declared, so a dangling reference is not a value the
        schema admits - but built from a document's evidence rather than a
        capture's:

        * **pass 1** asks for the screens the document describes *with their
          elements, actions and rules*, against `DocumentFlowDraft`, which
          refuses an answer that declares no element and no action anywhere.
          That refusal is a repairable output failure, so the existing bounded
          loop may re-ask with the reason attached.
        * **pass 2** asks for navigation against
          `build_scoped_navigation_model(draft.screens)` - the same model the
          capture path uses, unchanged - which pins each edge's `action_id` to
          the actions of its own from-screen, or to null where that screen
          declared none.

        Nothing about a capture is simulated. There are no observed screens to
        place slots from, no recorded interactions to demand actions for, and
        no recorded movements to check edges against; a document records none
        of those, and `validate_completeness` accordingly makes no demand of
        this path - `SourceEvidence.is_empty` is true for it. What *is*
        enforced is the whole of `Flow`, the whole of the traceability
        contract, and the draft floor above.

        Screens that end up with neither an element nor an action are reported
        in the run summary rather than filled in: a document may mention a
        screen without describing anything on it, and inventing a control for
        it is the one thing this path must not do.
        """
        context = self._context(scope)
        segments = scope.segment_payloads

        # The whole-run limit, before anything is planned or paid for. A
        # document above `flow_max_segments` used to be refused by
        # `build_flow_prompt` because the whole catalogue went into one call;
        # now it is divided, so what bounds it is the run limit rather than the
        # call limit.
        self._check_accepted_input(len(segments), stage=DOCUMENT_STAGE1_PURPOSE)

        # **Pass 1 is batched when the document is larger than one call should
        # carry.** `build_flow_prompt` admits a catalogue up to
        # `flow_max_segments`, so a document just under that cap used to produce
        # a single call carrying several hundred segments — the same unbounded
        # request `app.flow.batching` exists to stop on the capture path, and
        # the reason stage 1 there was batched in the first place.
        #
        # The guard mirrors `_generate_staged_flow`'s exactly, and for its
        # reason: an operator who lowers `flow_max_segments` below one batch is
        # asking for a refusal, not for silent division into units that would
        # themselves be refused. At or below the bound this is a single call, so
        # the short-document behaviour this path was built for — the 32-segment
        # PDF, two calls — is unchanged.
        # Candidate quotations the document stage offered, accumulated across
        # however many calls it took. Verified and turned into spans once, after
        # the flow is assembled.
        quotes: list[Any] = []
        bound = self._settings.flow_document_batch_max_segments
        if bound <= self.max_segments and len(segments) > bound:
            draft, screen_results, screen_attempts = self._document_screens_batched(
                session,
                scope=scope,
                run=run,
                context=context,
                segments=segments,
                quotes=quotes,
            )
        else:
            stage = self._document_screens_single(
                session,
                scope=scope,
                run=run,
                context=context,
                segments=segments,
                quotes=quotes,
            )
            draft = stage.output
            screen_results = (stage.result,)
            screen_attempts = stage.attempts_used

        def finalize_flow(result: LLMResult[Any]) -> tuple[Flow, Any]:
            plan = self._validated_output(result, NavigationPlan, purpose=DOCUMENT_STAGE2_PURPOSE)
            flow = self._assembled(
                lambda: assemble_flow(draft, plan),
                result=result,
                purpose=DOCUMENT_STAGE2_PURPOSE,
            )
            report = validate_traceability(
                flow, scope.allowed_segment_ids, origin=Origin.AI_GENERATED
            )
            # A document records no observation, so this makes no demand here -
            # it is called for the same reason the single-pass path calls it:
            # the gate belongs to every path, and a mixed project that reaches
            # this code with recorded material is still judged by it.
            validate_completeness(
                flow.screens,
                scope.evidence,
                navigation=flow.navigation,
                stage=DOCUMENT_STAGE2_PURPOSE,
            )
            return flow, report

        stage2_prompt = build_stage2_prompt(
            context,
            segments,
            screens_to_actions=draft.actions_by_screen(),
            max_segments=self.max_segments,
        )
        # **Which navigation schema to send is measured, not assumed.**
        # `build_scoped_navigation_model` stays the default and stays the
        # preference: it is the only one that refuses a cross-screen `action_id`
        # at decode time, for free. But it emits one `oneOf` variant per screen,
        # and a 21-screen CampusOne document produced a 28,594-byte / 44-branch
        # request that the provider refused outright with HTTP 400 - three
        # screen batches having already been paid for in the same run.
        #
        # `plan_navigation_schema` builds both candidates, profiles the reduced
        # schema each would post, and prefers the scoped one whenever it
        # measures within what this deployment has observed the provider accept.
        # Evidence stays required on every edge either way: an edge is a claim
        # the traceability gate blocks on, and the CivicDesk failure showed that
        # a claim whose `source_refs` is optional in the request comes back
        # without any. Opt-in, so the transcript path's request is unchanged.
        schema_plan = plan_navigation_schema(
            draft.screens,
            require_source_refs=True,
            model_name=self._settings.gemini_model_flow,
        )
        navigation = run_with_schema_fallback(
            schema_plan,
            lambda navigation_schema: self._run_stage(
                session,
                scope=scope,
                run=run,
                prompt=stage2_prompt,
                schema=navigation_schema,
                purpose=DOCUMENT_STAGE2_PURPOSE,
                repair_purpose=DOCUMENT_STAGE2_REPAIR_PURPOSE,
                finalize=finalize_flow,
                repair=build_stage2_repair_prompt,
            ),
        )
        flow, report = navigation.output

        # The quotations become spans here, through the same helper the
        # transcript path uses: localised against the canonical segment text,
        # kept only when unique, and applied by segment because the claims were
        # written by a call that never saw a quotation.
        flow = self._document_spans(flow, quotes, segments)

        thin = thin_screens(flow.screens)
        if thin:
            run.input_summary = {
                **(run.input_summary or {}),
                "document_screens_without_detail": list(thin),
            }

        return _Attempt(
            flow=flow,
            results=(*screen_results, navigation.result),
            report=report,
            attempts_used=screen_attempts + navigation.attempts_used,
        )

    def _reusable_global(
        self,
        store: Any,
        scope: _LoadedScope,
        model: type[BaseModel],
        *,
        purpose: str,
        fingerprint: str,
        prompt_version: int | None = None,
    ) -> Any:
        """A global stage's stored answer, if it is still the right answer.

        **Designed around the unit of work this stage actually has.** Synthesis,
        navigation and representation each produce *one* combined artifact from
        everything upstream, not a result per chunk, so their identity is not a
        segment range — it is whether the chain they depend on is unchanged.
        They are therefore recorded at `chunk_index=0` against a dependency
        digest, rather than pretending to be independent per chunk.

        Returns `None` whenever there is nothing safely reusable: no store,
        resume disabled, no row, a row from a different dependency chain, a row
        from a different prompt, or a row whose stored output no longer parses
        against the contract. That last case is the point of re-validating here
        — a database row is not evidence that the answer in it is usable.
        """
        if store is None or not self._settings.flow_resume_enabled:
            return None
        checkpoint = store.reusable_index(scope.project.id, purpose=purpose).get((0, fingerprint))
        if checkpoint is None or not checkpoint.reusable_for(
            fingerprint=fingerprint, prompt_version=prompt_version
        ):
            return None
        try:
            return model.model_validate(checkpoint.output)
        except ValidationError:
            # Stored under a schema this build no longer accepts. Reprocessed
            # rather than trusted, and not an error: the only cost is the call
            # that would have been saved.
            logger.info(
                "a stored %s checkpoint no longer matches its contract; reprocessing",
                purpose,
            )
            return None

    def _record_global(
        self,
        store: Any,
        run: ProcessingRun,
        output: Any,
        *,
        purpose: str,
        fingerprint: str,
        segment_ids: Sequence[str],
        prompt_version: int | None = None,
    ) -> None:
        """Record one global stage's validated artifact, at index 0.

        Written only after the stage's own validation has accepted the output,
        so a checkpoint never carries something the pipeline would have refused.
        """
        if store is None:
            return
        store.record_completed(
            run.id,
            purpose=purpose,
            chunk_index=0,
            segment_ids=segment_ids,
            output=output.model_dump(mode="json"),
            prompt_version=prompt_version,
            fingerprint=fingerprint,
        )

    def _project_transcript_calls(self, chunks: int) -> dict[str, Any]:
        """The worst-case call plan for this transcript, before it is started.

        Derived rather than guessed: one extraction per chunk, at most one
        second look each, one synthesis, one navigation, the representation
        batch ceiling, and one coverage repair. A second look only fires where a
        call skipped part of its chunk selectively, so the real count is
        normally well under this.

        Reported rather than enforced, and now **declared**: this figure is
        what the caller hands to `RunBudget.admit_plan`, so the ceiling admits
        it and `completes_in_one_run` is true for every plan rather than for
        the short ones only. It used to be false whenever a transcript planned
        past `flow_max_provider_calls_per_run`, and that was an accurate
        report of a run that would stop part-way - which is the behaviour the
        declaration removes.

        `calls_allowed` is still the configured setting, because that is the
        number an operator would change; what it bounds is the calls made
        beyond this plan.
        """
        allowed = self._settings.flow_max_provider_calls_per_run
        worst_case = 2 * chunks + 2 + self._settings.transcript_max_representation_batches + 1
        return {
            "chunk_count": chunks,
            "projected_calls_worst_case": worst_case,
            # The setting, which now bounds only the calls made *beyond* this
            # plan - so the plan itself always fits, and the one thing that
            # could still stop a run part-way is a repair storm on top of it.
            "calls_allowed": allowed,
            "completes_in_one_run": True,
        }

    def _check_accepted_input(self, count: int, *, stage: str) -> None:
        """Refuse an input larger than one chunked run accepts.

        **A whole-run limit, deliberately distinct from the size of one call.**
        `flow_max_segments` bounds the catalogue a single prompt may carry and
        is still enforced by `app.flow.prompt` for every path that builds one.
        It was also being used as the acceptance threshold for the chunked
        paths, which conflated two different questions: a transcript of 600
        segments is not one call of 600 segments, it is thirty-four calls of
        eighteen, and refusing it on a per-call bound refused work the
        architecture can do.

        What bounds a run is technical: the segments, the chunk plan and the
        merged evidence are held for the length of one synchronous request, so
        wall clock and process memory are the constraints, and both are
        deployment properties rather than correctness ones — hence a setting
        rather than a constant.

        Checked before any provider call, and never satisfied by truncating:
        dropping segments would break the traceability contract silently.
        """
        limit = self._settings.flow_max_total_segments
        if count > limit:
            raise AppError(
                "more source segments than one reconstruction accepts",
                details={
                    "stage": stage,
                    "segment_count": count,
                    "max_total_segments": limit,
                    "setting": "FLOW_MAX_TOTAL_SEGMENTS",
                    # Named so the caller knows which bound to raise, and that
                    # raising the per-call one would not help.
                    "max_segments_per_call": self.max_segments,
                },
            )

    def _check_planned_units(self, planned: int, *, stage: str, unit: str) -> None:
        """Refuse a plan with more units than one run should execute.

        The second half of the pair above, and a different failure: an input
        inside the accepted size can still plan an absurd number of units if a
        chunk bound is misconfigured — a chunk size of 1 turns two thousand
        segments into two thousand calls. Checked after planning, because the
        unit count is what planning decides, and still before any provider call.

        The same moment is where the plan is **declared** to the run budget:
        this is the one place that knows, before any call, how many units the
        stage intends to ask about. See `RunBudget.admit_plan` - the count is
        the stage's own, so the ceiling cannot refuse the fifth of five batches
        while still bounding the retries any one of them is allowed.
        """
        limit = self._settings.flow_max_planned_chunks
        if planned > limit:
            raise AppError(
                f"the plan has more {unit}s than one reconstruction allows",
                details={
                    "stage": stage,
                    "planned_units": planned,
                    "unit": unit,
                    "max_planned_chunks": limit,
                    "setting": "FLOW_MAX_PLANNED_CHUNKS",
                },
            )
        self._budget.admit_plan(planned, stage=stage)

    def _aligned_keys(
        self, screens: Sequence[Any], evidence: Any, screen_keys: Sequence[str]
    ) -> list[str]:
        """The recorder's key per screen position, resolved from the evidence.

        **Every consumer of a per-position key list goes through here.** That
        list used to be the prompt's own ordering, on the assumption that the
        model returns exactly one screen per observed screen in that order —
        which `build_stage1_model` explicitly does not require, and which
        batching breaks outright. The assumption had spread to five places and
        was guaranteed in none of them, and a shifted list is not merely
        unhelpful:

        * `_reconstruct_actions` asked one screen's interactions against
          another screen's elements, or never asked at all. That is the
          reported failure.
        * `app.flow.screen_refs` cites a screen's own observation; shifted, it
          attaches screen A's observation segment to screen B — a reference
          that does not support the claim it hangs on.
        * `app.flow.completeness._element_candidates` only lets an element
          represent a control observed *on its own screen*; shifted, a
          correctly-cited element represents nothing and the control is
          reported missing when it is present.

        So the alignment is resolved from what the capture recorded — see
        `app.flow.screen_binding`. A source with no screen observations (a
        document, a transcript) has nothing to resolve against and gets the
        caller's list back untouched, which is exactly what those pipelines did
        before this existed.
        """
        observations = getattr(evidence, "screens", None)
        if not observations:
            return list(screen_keys)
        # **Only the screens this evidence answers for.** A batch now *knows*
        # every screen in the capture, so that a movement leaving it is
        # nameable - but its own draft screens can only be about the screens it
        # owns. Binding against the whole set would let a batch ground one of
        # its screens in another batch's observation, which is the
        # misattribution `_ground_screens` and `check_control_coverage` consume
        # this list for. For a whole capture `owned()` is every screen, so
        # nothing changes there.
        owned = set(evidence.owned()) if hasattr(evidence, "owned") else None
        if owned is not None:
            observations = {key: value for key, value in observations.items() if key in owned}
            if not observations:
                return list(screen_keys)
        binding = bind_screens(screens, observations, screen_keys=screen_keys)
        return binding.keys_by_position(len(screens))

    def _ground_screens(
        self,
        draft: FlowDraft,
        *,
        scope: "_LoadedScope",
        evidence: Any = None,
        screen_keys: Sequence[str] = (),
    ) -> tuple[FlowDraft, tuple[Any, ...]]:
        """Recover a missing screen-level citation from real evidence.

        One seam for every path that builds a draft, so the invariant is
        enforced in one place rather than restated per pipeline. The capture
        path passes its recorded observations, which is the stronger source;
        the document path passes none and falls back to the screen's own
        children. Neither can introduce an ID outside `allowed_segment_ids`.

        Returns the draft - unchanged when nothing needed recovering - and the
        record of what was grounded.
        """
        screens, grounded = ground_screen_refs(
            draft.screens,
            # Resolved, not positional: a screen is grounded in the observation
            # of the screen it is actually about, or in its own children. See
            # `_aligned_keys` for what citing a neighbour's observation cost.
            screen_keys=self._aligned_keys(draft.screens, evidence, screen_keys),
            observations=getattr(evidence, "screens", None),
            allowed=scope.allowed_segment_ids,
        )
        if not grounded:
            return draft, ()
        repaired = FlowDraft.model_validate(
            draft.model_copy(update={"screens": screens}).model_dump()
        )
        return repaired, grounded

    def _record_grounding(self, run: ProcessingRun, grounded: Sequence[Any], *, stage: str) -> None:
        """Say on the run which screens were grounded and from what.

        A recovery that leaves no trace is indistinguishable from a model that
        cited correctly, and the two call for different follow-up: the second
        needs nothing, the first says the request is still not asking clearly
        enough. Counts and ids only - no prose, no page content.
        """
        existing = list((run.input_summary or {}).get("screen_grounding") or [])
        run.input_summary = {
            **(run.input_summary or {}),
            "screen_grounding": [
                *existing,
                *[{**note.to_dict(), "stage": stage} for note in grounded],
            ],
        }
        logger.info("grounded %s screen(s) at %s from recorded evidence", len(grounded), stage)

    def _resumable_store(self, session: Session, run: ProcessingRun) -> Any:
        """The checkpoint store, with the run committed so batches may cite it.

        **The one commit this module makes, and the only place it is made.**
        `test_the_service_commits_only_to_make_a_batched_run_resumable` pins
        that by counting, which is what keeps an accidental commit anywhere else
        a test failure. Both batched paths — a capture too long for one call and
        a document too long for one call — need exactly this lifecycle, so they
        share it rather than each committing the session themselves. Note that
        the guard counts the literal call text in this file, docstrings
        included, so this sentence deliberately does not spell it.

        The run row has only been *flushed*: `app.api.v1.flow` commits at the
        end, on success. A checkpoint references `processing_runs.id`, so on a
        failed run that row would never have existed and every checkpoint write
        would fail the foreign key — which is the whole failure durable
        checkpointing exists to fix. Committing the run before any batch
        executes is the lifecycle change durable checkpointing needs: it is what
        gives a resumable run something to be resumed against, and what makes a
        partial run distinguishable from one that never started.

        Returns `None` when there is nothing to hang checkpoints on: no store
        configured, or a run the store's own sessions cannot see because an
        uncommitted outer transaction holds it, as a test fixture deliberately
        does. The reconstruction is still correct in that case — it simply is
        not resumable — so it proceeds without checkpointing rather than
        failing.
        """
        store = self._checkpoints()
        if store is None:
            return None
        try:
            session.commit()
        except Exception:  # pragma: no cover - defensive
            logger.warning("could not persist the run before batching", exc_info=True)
        if not store.run_is_visible(run.id):
            logger.debug("the run is not visible to the checkpoint store")
            return None
        return store

    def _document_screens_single(
        self,
        session: Session,
        *,
        scope: _LoadedScope,
        run: ProcessingRun,
        context: FlowPromptContext,
        segments: Sequence[SourceSegmentSchema],
        quotes: list[Any],
    ) -> _StageResult[FlowDraft]:
        """Pass 1 in one call: every document at or below the batch bound.

        Unchanged from before document batching existed, extracted so that the
        batched path can sit beside it rather than inside it. The floor is
        checked here per call because here the call *is* the whole document.
        """

        def finalize_screens(result: LLMResult[Any]) -> FlowDraft:
            observed = self._validated_output(
                result, DocumentFlowDraft, purpose=DOCUMENT_STAGE1_PURPOSE
            )
            quotes.extend(observed.supporting_quotes)
            # Re-validated through the base contract so the document-only
            # floor and the transient quotations never reach the artifact,
            # exactly as the capture path re-validates its narrowed draft.
            draft = FlowDraft.model_validate(without_quotes(observed))
            # The same recovery, with the weaker of its two sources: a document
            # records no visits, so a screen with no citation of its own is
            # grounded from the segments its elements and actions cite, marked
            # `inferred`. See `app.flow.screen_refs`.
            draft, grounded = self._ground_screens(draft, scope=scope)
            if grounded:
                self._record_grounding(run, grounded, stage=DOCUMENT_STAGE1_PURPOSE)
            # Building the navigation-free flow runs every `Flow` validator.
            partial = self._assembled(draft.to_flow, result=result, purpose=DOCUMENT_STAGE1_PURPOSE)
            validate_traceability(partial, scope.allowed_segment_ids, origin=Origin.AI_GENERATED)
            return draft

        prompt = build_document_screens_prompt(context, segments, max_segments=self.max_segments)
        # **Both of this path's calls are priced before the first one.** A short
        # document is two calls - screens, then navigation - and affording the
        # first while being refused the second is the same half-finished outcome
        # the batched path's preflight exists to prevent, just smaller. The
        # navigation prompt cannot be built yet (it needs the draft), so its
        # input is estimated from the catalogue it will certainly carry.
        self._preflight_document_plan(
            run,
            screen_prompts=(prompt,),
            segments=segments,
        )
        return self._run_stage(
            session,
            scope=scope,
            run=run,
            prompt=prompt,
            schema=DocumentFlowDraft,
            purpose=DOCUMENT_STAGE1_PURPOSE,
            repair_purpose=DOCUMENT_STAGE1_REPAIR_PURPOSE,
            finalize=finalize_screens,
            repair=build_document_screens_repair_prompt,
        )

    def _document_screens_batched(
        self,
        session: Session,
        *,
        scope: _LoadedScope,
        run: ProcessingRun,
        context: FlowPromptContext,
        segments: Sequence[SourceSegmentSchema],
        quotes: list[Any],
    ) -> tuple[FlowDraft, tuple[LLMResult[Any], ...], int]:
        """Pass 1 in bounded units, checkpointed, merged into one draft.

        The same three properties the capture path's batched stage 1 has, for the
        same reasons:

        **Coverage is proved before any call is paid for.** The planner owns
        every segment exactly once; this re-checks that the ownership union is
        the catalogue, so a planning defect is a refusal rather than a
        reconstruction that quietly describes nine tenths of a document.

        **Each batch is checkpointed as it completes, and each failure is
        recorded.** A document needing twelve calls used to lose all twelve when
        the twelfth failed. Now the eleven that completed are durable and
        reusable by a later run of the same project, and the one that failed is
        stored as `FAILED` — distinguishable from a batch that was never
        attempted, which is what makes "where do I resume" answerable.

        **The floor is checked once, on the merged draft, never per batch.**
        `DocumentFlowDraft` demands at least one element and one action, and its
        docstring is explicit that the floor is whole-draft rather than
        per-screen so that a screen mentioned in passing is not an invitation to
        invent a control. A window of a long document is exactly that case
        writ large — a batch may legitimately cover a page of preamble — so
        applying the floor per batch would reject a valid document and, worse,
        pressure the model into inventing controls to satisfy it. The batches
        answer the base `FlowDraft` contract and the floor judges their union.
        """
        batches = plan_document_batches(
            segments,
            max_segments=self._settings.flow_document_batch_max_segments,
            max_chars=self._settings.flow_document_batch_max_chars,
            overlap=self._settings.flow_document_batch_overlap,
        )
        self._check_planned_units(len(batches), stage=DOCUMENT_STAGE1_PURPOSE, unit="batch")
        expected = {segment.segment_id for segment in segments}
        owned: list[str] = [key for batch in batches for key in batch.own_segment_ids]
        missing = tuple(sorted(expected - set(owned)))
        if missing or len(owned) != len(expected):
            # Raised before any provider call. A plan that does not partition
            # the catalogue cannot produce a traceable reconstruction, and
            # finding that out after twelve paid calls is the failure this
            # check exists to make impossible.
            raise AppError(
                "document batch planning did not cover every source segment",
                details={
                    "stage": DOCUMENT_STAGE1_PURPOSE,
                    "segment_count": len(expected),
                    "owned_count": len(owned),
                    "missing_count": len(missing),
                    "missing_sample": list(missing[:20]),
                },
            )

        by_id = {segment.segment_id: segment for segment in segments}
        store = self._resumable_store(session, run)
        reusable = (
            store.reusable_index(scope.project.id, purpose=DOCUMENT_STAGE1_PURPOSE)
            if store is not None and self._settings.flow_resume_enabled
            else {}
        )

        # **The whole plan is priced before its first call.** This is the exact
        # shape that failed: batch 0 succeeded and was checkpointed, batch 1 was
        # refused for 5.216 against 3.80 remaining, and the run ended with a
        # third of a flow and no budget to finish it. Call-by-call admission
        # cannot see that coming, so the remaining batches and the navigation
        # call that must follow them are priced here, together, at the ceilings
        # the reservations will use - and a plan that does not fit is refused
        # before anything is spent.
        #
        # Reusable batches are deliberately **not** priced: they will not be
        # asked, so including them would refuse a resumption that is affordable
        # precisely because the earlier work survived.
        self._preflight_document_plan(
            run,
            screen_prompts=self._pending_screen_prompts(
                context=context, batches=batches, by_id=by_id, reusable=reusable
            ),
            segments=segments,
        )

        drafts: list[FlowDraft] = []
        results: list[LLMResult[Any]] = []
        attempts = 0
        reused = 0

        for batch in batches:
            batch_segments = [by_id[key] for key in batch.segment_ids if key in by_id]
            # Content, order and ids, so an edited document invalidates the
            # batches it changed rather than only the ones it renumbered.
            batch_fingerprint = fingerprint_inputs(batch_segments)
            checkpoint = reusable.get((batch.index, batch_fingerprint))
            if checkpoint is not None and checkpoint.reusable_for(
                fingerprint=batch_fingerprint,
                prompt_version=DOCUMENT_STAGE1_PROMPT_VERSION,
            ):
                # Reused rather than re-asked, and re-validated through the
                # contract so a stored answer cannot introduce a shape the
                # schema would have refused.
                drafts.append(FlowDraft.model_validate(checkpoint.output))
                reused += 1
                continue

            def finalize_batch(result: LLMResult[Any], _batch: DocumentBatch = batch) -> FlowDraft:
                returned = self._validated_output(
                    result, DocumentBatchDraft, purpose=DOCUMENT_STAGE1_PURPOSE
                )
                quotes.extend(returned.supporting_quotes)
                draft = FlowDraft.model_validate(without_quotes(returned))
                partial = self._assembled(
                    draft.to_flow, result=result, purpose=DOCUMENT_STAGE1_PURPOSE
                )
                # Scoped to what this call was actually sent — its own segments
                # plus the leading context — rather than to the whole project.
                # A batch citing a segment it never saw is an invention, and
                # checking against the project catalogue would let it through.
                validate_traceability(partial, _batch.segment_ids, origin=Origin.AI_GENERATED)
                return draft

            # A document batch whose screens do not fit one response is
            # finished in parts rather than lost. See `app.flow.continuation`.
            # No `expected_total`: prose declares no screen count, and stating
            # an invented one would be an instruction to pad the answer.
            contract, sink, resumed = self._continuation_hooks(
                store,
                run=run,
                purpose=DOCUMENT_STAGE1_PURPOSE,
                chunk_index=batch.index,
                segment_ids=batch.segment_ids,
                fingerprint=batch_fingerprint,
                prompt_version=DOCUMENT_STAGE1_PROMPT_VERSION,
            )
            try:
                stage = self._run_stage(
                    session,
                    scope=scope,
                    run=run,
                    prompt=build_document_screens_prompt(
                        context, batch_segments, max_segments=self.max_segments
                    ),
                    schema=DocumentBatchDraft,
                    purpose=DOCUMENT_STAGE1_PURPOSE,
                    repair_purpose=DOCUMENT_STAGE1_REPAIR_PURPOSE,
                    finalize=finalize_batch,
                    repair=build_document_screens_repair_prompt,
                    continuation=contract,
                    continuation_sink=sink,
                    continuation_state=resumed,
                )
            except AppError as exc:
                # The shared helper, so this path records a failure exactly as
                # every other one does — including why it stopped.
                self._record_chunk_failure(
                    store,
                    run,
                    exc,
                    purpose=DOCUMENT_STAGE1_PURPOSE,
                    chunk_index=batch.index,
                    segment_ids=batch.segment_ids,
                    fingerprint=batch_fingerprint,
                    total=len(batches),
                    completed=batch.index,
                )
                raise

            drafts.append(stage.output)
            results.append(stage.result)
            attempts += stage.attempts_used
            if store is not None:
                store.record_completed(
                    run.id,
                    purpose=DOCUMENT_STAGE1_PURPOSE,
                    chunk_index=batch.index,
                    segment_ids=batch.segment_ids,
                    output=stage.output.model_dump(mode="json"),
                    prompt_version=DOCUMENT_STAGE1_PROMPT_VERSION,
                    fingerprint=batch_fingerprint,
                )

        merged, conflicts = merge_document_drafts(drafts)

        # The floor, once, on the union. Not marked repairable: the defect is
        # that no batch described a control anywhere, which is a statement about
        # the whole document rather than about one call, so there is no single
        # batch a re-ask could sensibly be aimed at.
        try:
            DocumentFlowDraft.model_validate(merged.model_dump())
        except ValidationError as exc:
            raise LLMError(
                "the batched document reconstruction describes no elements or actions",
                details={
                    "purpose": DOCUMENT_STAGE1_PURPOSE,
                    "batch_count": len(batches),
                    "problems": _output_problems(exc),
                },
            ) from exc

        cited = {
            reference.segment_id
            for screen in merged.screens
            for reference in screen.iter_source_refs()
        }
        run.input_summary = {
            **(run.input_summary or {}),
            "document_batching": {
                "batch_count": len(batches),
                "batches_reused": reused,
                "oversized_batches": sum(1 for batch in batches if batch.oversized),
                "max_batch_segments": max(len(batch.segment_ids) for batch in batches),
                "segments_planned": len(expected),
                "segments_cited": len(cited & expected),
                # Surfaced rather than resolved: every merge decision where two
                # batches disagreed, so unresolved ambiguity reaches review
                # instead of being settled by whichever batch answered first.
                "merge_conflicts": [dict(conflict) for conflict in conflicts],
            },
        }
        return merged, tuple(results), attempts

    def _generate_batched_flow(
        self,
        session: Session,
        *,
        scope: "_LoadedScope",
        run: ProcessingRun,
        context: FlowPromptContext,
        segments: Sequence[SourceSegmentSchema],
        evidence: SourceEvidence,
        batches: Sequence[ScreenBatch],
    ) -> _Attempt:
        """Reconstruct a capture too large for one call, in bounded batches.

        The same three stages, asked in units small enough to answer:

            stage 1   once per screen batch   (was once per capture)
            stage 1b  once per screen         (unchanged, sub-batched if oversized)
            stage 2   once per movement batch (was once per capture)

        **Nothing is dropped and nothing is summarised.** Each batch answers
        about its own screens from its own evidence, and the results are
        concatenated rather than merged: a screen belongs to exactly one batch,
        so there is no duplicate entity to resolve and no judgement call about
        which of two answers to keep. The coverage ledger records which batch
        accounted for every segment and which claim ended up citing it, and the
        run fails if either is incomplete.

        **Screen identity is the capture's, not the batch's.** `primary_host` is
        computed once over every segment and threaded into each batch's
        evidence, so a batch that happens to start on another origin does not
        re-key the screens around it. Without that, two batches of one
        walkthrough would disagree about what a screen is called.

        **Completed batches are durable.** Each is checkpointed on its own
        transaction as it finishes, so a failure half way through — including
        the call ceiling being reached — leaves reusable work rather than
        nothing. No `FlowVersion` is written until the assembled flow has passed
        the same global validation a single-call reconstruction passes.
        """
        # One stage-1 call per batch and one stage-1b call per screen, both
        # known here and both planned from the capture rather than chosen. The
        # stage-2 movement batches are left to the configured allowance, which
        # on this path is a runaway stop set well above the planned range.
        self._budget.admit_plan(
            len(batches) + sum(len(batch.screen_keys) for batch in batches),
            stage=STAGE1_PURPOSE,
        )
        ledger = CoverageLedger.from_batches(batches)
        # A segment the plan never placed would be evidence silently dropped, so
        # it is refused here — before any call — rather than discovered after.
        unplanned = ledger.unplanned(evidence.observed)
        if unplanned:
            raise AppError(
                "bounded batching left recorded segments in no batch",
                details={
                    "stage": STAGE1_PURPOSE,
                    "batch_count": len(batches),
                    "unplanned_count": len(unplanned),
                    "unplanned_sample": list(unplanned[:20]),
                },
            )

        primary_host = primary_host_of(segments)
        by_id = {segment.segment_id: segment for segment in segments}
        store = self._resumable_store(session, run)
        # Scoped to the project, not to this run: a fresh request mints a new
        # run, so checkpoints looked up by run id would never be found and the
        # work would be paid for again every time. Each one is still validated
        # against this batch's own segments, planner and prompt before it is
        # used — see `Checkpoint.reusable_for`.
        reusable = (
            store.reusable_index(scope.project.id, purpose=STAGE1_PURPOSE)
            if store is not None and self._settings.flow_resume_enabled
            else {}
        )

        screens: list[Screen] = []
        results: list[Any] = []
        attempts = 0
        reused = 0
        # Draft-level claims, reconciled across batches rather than taken from
        # one of them. The name and entry screen describe the application, so
        # the first batch's answer stands — it saw the walkthrough's start. The
        # rules and the draft's own citations are claims each batch may make
        # about what it saw, so they are unioned: dropping a batch's rule would
        # lose evidence, and duplicating one would invent a second rule.
        drafts: list[FlowDraft] = []

        for batch in batches:
            batch_segments = [
                by_id[segment_id] for segment_id in batch.segment_ids if segment_id in by_id
            ]
            if len(batch_segments) > self.max_segments:
                # One screen larger than a whole call. Stage 1 describes screens
                # and what is on them, and a control's evidence is the screen
                # observation that listed it — so the interaction segments are
                # not what this call has to cite. They are stage 1b's, which
                # asks for them in bounded sub-batches, and the coverage ledger
                # still accounts for every one of them. Dropping them from *this
                # catalogue* is therefore not dropping evidence; it is sending
                # the call only what it is being asked about.
                describing = [
                    segment
                    for segment in batch_segments
                    if segment_metadata(segment).get(OBSERVATION_KIND) != ACTION_KIND
                ]
                if len(describing) > self.max_segments:
                    raise AppError(
                        "a single observed screen is too large for one call",
                        details={
                            "stage": STAGE1_PURPOSE,
                            "batch_index": batch.index,
                            "screen_keys": list(batch.screen_keys),
                            "describing_segments": len(describing),
                            "max_segments": self.max_segments,
                            "setting": "FLOW_MAX_SEGMENTS",
                        },
                    )
                batch_segments = describing
            # Rebuilt from this batch's own segments, with the capture's host, so
            # every structure in the slice is keyed consistently with every other
            # batch's.
            #
            # **The capture's screens as context, this batch's as its own work.**
            # `known_screens` lets the slice *name* a screen another batch
            # describes, which is what makes a cross-batch navigation
            # expressible; `owned_screens` is what it must *return*, which is
            # what stops two batches both answering for a screen they share and
            # producing duplicate `screen_id`s. Threaded for the same reason
            # `primary_host` is: identity belongs to the capture, not to the
            # slice that happens to be looking at it.
            batch_evidence = SourceEvidence.from_segments(
                batch_segments,
                primary_host=primary_host,
                known_screens=evidence.screens,
                owned_screens=batch.screen_keys,
            )
            requirements = [
                ScreenRequirement(*entry) for entry in batch_evidence.screen_requirements()
            ]
            screen_keys = [requirement.screen_key for requirement in requirements]

            # Content, order and ids. Ids alone could not see a re-captured
            # page whose text changed under the same segment id, which would
            # have reused an answer about the old page.
            batch_fingerprint = fingerprint_inputs(batch_segments)
            checkpoint = reusable.get((batch.index, batch_fingerprint))
            if checkpoint is not None and checkpoint.reusable_for(
                fingerprint=batch_fingerprint,
                prompt_version=STAGE1_PROMPT_VERSION,
            ):
                # Reused rather than re-asked. Validated through the base
                # contract, so a checkpoint cannot introduce a shape the schema
                # would have refused.
                restored = FlowDraft.model_validate(checkpoint.output)
                screens.extend(restored.screens)
                drafts.append(restored)
                reused += 1
                continue

            # A batch whose screens do not fit one response is finished in
            # parts rather than lost. See `app.flow.continuation`.
            contract, sink, resumed = self._continuation_hooks(
                store,
                run=run,
                purpose=STAGE1_PURPOSE,
                chunk_index=batch.index,
                segment_ids=batch.segment_ids,
                fingerprint=batch_fingerprint,
                prompt_version=STAGE1_PROMPT_VERSION,
            )
            try:
                stage = self._stage1_draft(
                    session,
                    scope=scope,
                    run=run,
                    context=context,
                    segments=batch_segments,
                    evidence=batch_evidence,
                    requirements=requirements,
                    screen_keys=screen_keys,
                    continuation=contract,
                    continuation_sink=sink,
                    continuation_state=resumed,
                )
            except AppError as exc:
                self._record_chunk_failure(
                    store,
                    run,
                    exc,
                    purpose=STAGE1_PURPOSE,
                    chunk_index=batch.index,
                    segment_ids=batch.segment_ids,
                    fingerprint=batch_fingerprint,
                    total=len(batches),
                    completed=batch.index,
                )
                raise

            draft = stage.output
            screens.extend(draft.screens)
            drafts.append(draft)
            results.append(stage.result)
            attempts += stage.attempts_used
            if store is not None:
                store.record_completed(
                    run.id,
                    purpose=STAGE1_PURPOSE,
                    chunk_index=batch.index,
                    segment_ids=batch.segment_ids,
                    output=draft.model_dump(mode="json"),
                    prompt_version=STAGE1_PROMPT_VERSION,
                    fingerprint=batch_fingerprint,
                )

        combined = _reconcile_drafts(drafts, screens)
        # Resolved against the combined draft, not the evidence's own ordering:
        # this list reaches `check_control_coverage` and
        # `check_interaction_attribution`, both of which scope a claim to the
        # screen it is about, and the concatenation of several batches is
        # exactly where position stops meaning anything.
        global_keys = self._aligned_keys(combined.screens, evidence, list(evidence.screens))

        # Stage 1b is unchanged: one call per screen, against the whole
        # capture's evidence, because a screen's actions were never a function
        # of which batch described it.
        actions = self._reconstruct_actions(
            session,
            scope=scope,
            run=run,
            draft=combined,
            evidence=evidence,
            context=context,
            store=store,
        )
        combined = attach_screen_actions(combined, actions.by_screen)

        partial = self._assembled(
            combined.to_flow,
            result=actions.results[-1] if actions.results else None,
            purpose=STAGE1B_PURPOSE,
        )
        validate_traceability(partial, scope.allowed_segment_ids, origin=Origin.AI_GENERATED)
        validate_completeness(
            combined.screens,
            evidence,
            include_navigation=False,
            stage=STAGE1B_PURPOSE,
            screen_keys=global_keys,
        )

        flow, report, nav_results, nav_attempts = self._batched_navigation(
            session,
            scope=scope,
            run=run,
            context=context,
            segments=segments,
            evidence=evidence,
            draft=combined,
            screen_keys=global_keys,
            store=store,
        )

        # The ledger is completed from the assembled flow, so a segment that was
        # sent to a batch but that no claim cites is caught too.
        for screen in flow.screens:
            for reference in screen.source_refs:
                ledger.record_claim(reference.segment_id, screen.screen_id)
            for element in screen.elements:
                for reference in element.source_refs:
                    ledger.record_claim(reference.segment_id, element.element_id)
            for action in screen.actions:
                for reference in action.source_refs:
                    ledger.record_claim(reference.segment_id, action.action_id)
        for edge in flow.navigation:
            for reference in edge.source_refs:
                ledger.record_claim(reference.segment_id, edge.from_screen_id)

        run.input_summary = {
            **(run.input_summary or {}),
            "batching": {
                "batch_count": len(batches),
                "batches_reused": reused,
                "oversized_batches": sum(1 for batch in batches if batch.oversized),
                "max_batch_segments": max(batch.segment_count for batch in batches),
                # The dimension that divided this capture, where it was the
                # element demand rather than the segment count: a run record
                # that says only "5 batches" cannot afterwards answer why.
                "max_batch_elements": max(batch.element_demand for batch in batches),
                "element_demand": sum(batch.element_demand for batch in batches),
                **ledger.to_summary(),
            },
        }

        return _Attempt(
            flow=flow,
            results=(*results, *actions.results, *nav_results),
            report=report,
            attempts_used=attempts + actions.attempts_used + nav_attempts,
        )

    def _checkpoints(self) -> Any:
        """The checkpoint store, or None when checkpointing is unavailable.

        Built lazily and on its own session factory: a checkpoint written on the
        reconstruction's session would be rolled back with it, which is the
        failure durable checkpointing exists to fix.
        """
        if self._checkpoint_store is not None:
            return self._checkpoint_store
        try:
            from app.db import SessionLocal
            from app.flow.checkpoints import CheckpointStore
        except Exception:  # pragma: no cover - defensive
            logger.debug("checkpointing is unavailable", exc_info=True)
            return None
        self._checkpoint_store = CheckpointStore(SessionLocal)
        return self._checkpoint_store

    def _batched_navigation(
        self,
        session: Session,
        *,
        scope: "_LoadedScope",
        run: ProcessingRun,
        context: FlowPromptContext,
        segments: Sequence[SourceSegmentSchema],
        evidence: SourceEvidence,
        draft: FlowDraft,
        screen_keys: Sequence[str],
        store: Any = None,
    ) -> tuple[Flow, Any, tuple[Any, ...], int]:
        """Stage 2 in bounded units: a whole number of recorded movements each.

        The movements are the checklist stage 2 answers, so they are what a unit
        is measured in. Each call is given its own movements and only the
        segments it needs to cite — the transitions themselves and the
        interactions the recorder says caused them — while the screen and action
        index stays whole, because it is a list of IDs rather than evidence and
        it is what keeps the reference set closed.

        The edges every batch returns are unioned and the assembled flow is
        validated once, by the same validators a single-call reconstruction
        uses. A batch therefore cannot smuggle a dangling reference past them:
        `Flow._check_references` and `check_navigation_coverage` see the whole
        navigation, not a batch of it.
        """
        movements = navigation_requirements(draft.screens, evidence, screen_keys=screen_keys)
        screens_to_actions = draft.actions_by_screen()
        schema = build_scoped_navigation_model(draft.screens)
        by_id = {segment.segment_id: segment for segment in segments}

        size = max(self._settings.flow_movement_batch_max_items, 1)
        groups = [movements[index : index + size] for index in range(0, len(movements), size)]
        if not groups:
            # A capture that recorded no transition has no movement to describe,
            # and `check_navigation_coverage` demands exactly one edge per
            # recorded movement — which is none. So there is nothing to ask for,
            # and asking anyway would mean sending a catalogue with no question
            # attached to it. The single-call path makes the call because prose
            # may still imply navigation it observed nothing of; a capture
            # cannot.
            flow = self._assembled(
                lambda: assemble_flow(draft, NavigationPlan(navigation=[])),
                result=None,
                purpose=STAGE2_PURPOSE,
            )
            report = validate_traceability(
                flow, scope.allowed_segment_ids, origin=Origin.AI_GENERATED
            )
            problems = check_completeness(
                flow.screens, evidence, navigation=(), screen_keys=screen_keys
            ).problems
            if problems:
                self._check(problems, evidence=evidence, stage=STAGE2_PURPOSE)
            return flow, report, (), 0

        # The store the caller already confirmed is usable. Re-acquiring one
        # here would skip the run-visibility check and fail every write on the
        # foreign key.
        reusable = (
            store.reusable_index(scope.project.id, purpose=STAGE2_PURPOSE)
            if store is not None and self._settings.flow_resume_enabled
            else {}
        )

        edges: list[NavigationEdge] = []
        results: list[Any] = []
        attempts = 0

        for index, batch in enumerate(groups):
            # The transition itself and the interaction the recorder says caused
            # it: between them, everything an edge in this batch has to cite.
            wanted: set[str] = set()
            for movement in batch:
                if isinstance(movement.movement, str):
                    wanted.add(movement.movement)
                if isinstance(movement.trigger, str):
                    wanted.add(movement.trigger)
            batch_segments = [by_id[key] for key in sorted(wanted) if key in by_id]
            if not batch_segments:  # pragma: no cover - defensive
                # Every batch here has movements, and a movement always records
                # its own segment, so this cannot be empty. Refused rather than
                # falling back to the whole catalogue, which is what put a
                # 661-segment catalogue into one call.
                raise AppError(
                    "a navigation batch covers no segment to cite",
                    details={"stage": STAGE2_PURPOSE, "batch_index": index},
                )
            covered = tuple(segment.segment_id for segment in batch_segments)

            batch_fingerprint = fingerprint_inputs(batch_segments)
            checkpoint = reusable.get((index, batch_fingerprint))
            if checkpoint is not None and checkpoint.reusable_for(
                fingerprint=batch_fingerprint, prompt_version=STAGE2_PROMPT_VERSION
            ):
                edges.extend(NavigationPlan.model_validate(checkpoint.output).navigation)
                continue

            def finalize(result: LLMResult[Any]) -> NavigationPlan:
                returned = self._validated_output(result, NavigationPlan, purpose=STAGE2_PURPOSE)
                return NavigationPlan.model_validate(returned.model_dump())

            try:
                stage = self._run_stage(
                    session,
                    scope=scope,
                    run=run,
                    prompt=build_stage2_prompt(
                        context,
                        batch_segments,
                        screens_to_actions=screens_to_actions,
                        movements=batch,
                        max_segments=self.max_segments,
                    ),
                    schema=schema,
                    purpose=STAGE2_PURPOSE,
                    repair_purpose=STAGE2_REPAIR_PURPOSE,
                    finalize=finalize,
                    repair=build_stage2_repair_prompt,
                )
            except AppError as exc:
                # Recorded for the reason stage 1 and stage 1b record theirs,
                # which this loop did not: without a `FAILED` row the batch that
                # broke is indistinguishable from one that was never attempted,
                # so "which navigation batch failed, and why" is unanswerable
                # once the run that failed it has gone — and the completed
                # batches either side look like the whole of the work.
                self._record_chunk_failure(
                    store,
                    run,
                    exc,
                    purpose=STAGE2_PURPOSE,
                    chunk_index=index,
                    segment_ids=covered,
                    fingerprint=batch_fingerprint,
                    total=len(groups),
                    completed=index,
                )
                raise
            plan = stage.output
            edges.extend(plan.navigation)
            results.append(stage.result)
            attempts += stage.attempts_used
            if store is not None:
                store.record_completed(
                    run.id,
                    purpose=STAGE2_PURPOSE,
                    chunk_index=index,
                    segment_ids=covered,
                    output=plan.model_dump(mode="json"),
                    prompt_version=STAGE2_PROMPT_VERSION,
                    fingerprint=batch_fingerprint,
                )

        # The capture settles what it can before the checks see the union, the
        # same way the single-call path does.
        resolved, _adjusted = resolve_navigation(edges, draft.screens, evidence)
        flow = self._assembled(
            lambda: assemble_flow(draft, NavigationPlan(navigation=resolved)),
            result=results[-1] if results else None,
            purpose=STAGE2_PURPOSE,
        )
        report = validate_traceability(flow, scope.allowed_segment_ids, origin=Origin.AI_GENERATED)
        problems = check_completeness(
            flow.screens, evidence, navigation=flow.navigation, screen_keys=screen_keys
        ).problems
        if problems:
            self._check(problems, evidence=evidence, stage=STAGE2_PURPOSE)
        return flow, report, tuple(results), attempts

    def _stage1_draft(
        self,
        session: Session,
        *,
        scope: "_LoadedScope",
        run: ProcessingRun,
        context: FlowPromptContext,
        segments: Sequence[SourceSegmentSchema],
        evidence: SourceEvidence,
        requirements: Sequence[ScreenRequirement],
        screen_keys: Sequence[str],
        continuation: ContinuationContract | None = None,
        continuation_sink: Callable[[ContinuationState], None] | None = None,
        continuation_state: ContinuationState | None = None,
    ) -> Any:
        """Stage 1 for one unit of work: the screens it covers, with what is on them.

        Extracted unchanged from `_generate_staged_flow` so the same code can
        answer about a whole capture or about one bounded batch of it. The
        single-batch caller passes everything, which is what keeps a capture
        that fits one call on byte-identical behaviour; a batched caller passes
        that batch's own segments, evidence slice and requirements.

        Every gate is the batch's own: `check_control_regression` and
        `check_control_coverage` are scored against the evidence slice, so a
        batch is never failed for a screen another batch is answering about.
        """
        # **The walkthrough-only normalisation guard, and the whole of it.**
        # `WalkthroughFlowDraft` rewrites route-shaped screen ids - `auth/login`
        # -> `auth-login` - before Pydantic validates them, and updates every
        # reference to a renamed screen. A real Toolshop stage-1 answer was
        # refused outright because four of its eight screen ids were URL routes,
        # while being complete (`stop_reason: STOP`, 20,080 of 32,000 tokens)
        # and correct in substance.
        #
        # This is the only place it is applied. The document path builds
        # `DocumentBatchDraft` and the transcript path its own models, both on
        # plain `FlowDraft`, so neither inherits the validator and neither
        # changes: a document that names a screen `S-01` is still held to
        # exactly the rule it was. `Identifier` itself is untouched.
        stage1_schema = (
            build_stage1_model(requirements, base=WalkthroughFlowDraft)
            if requirements
            else WalkthroughFlowDraft
        )
        # The best previous attempt, so a repair round can be judged against
        # it. A repair is asked to *add* what is missing; one that drops an
        # element the earlier answer got right has not corrected anything, and
        # accepting it would let a bounded loop swap one omission for another.
        previous_screens: list[Screen] = []

        def finalize_draft(result: LLMResult[Any]) -> FlowDraft:
            observed = self._validated_output(result, FlowDraft, purpose=STAGE1_PURPOSE)
            # Re-validated through the base contract so the per-run narrowed
            # types never reach the artifact, as `assemble_flow` does for stage 2.
            draft = FlowDraft.model_validate(observed.model_dump())
            # **A screen's own citation, where the answer left it out.** The
            # recorder wrote one segment per visit to each screen, so for a
            # capture there is a record of the screen itself to cite - which
            # is stronger evidence than anything derived, and is why the
            # observations are passed here. See `app.flow.screen_refs`; a
            # screen that already cited something is untouched, and one that
            # cannot be grounded keeps its empty list for the validator below.
            draft, grounded = self._ground_screens(
                draft, evidence=evidence, screen_keys=screen_keys, scope=scope
            )
            if grounded:
                self._record_grounding(run, grounded, stage=STAGE1_PURPOSE)
            # Building the navigation-free flow runs every `Flow` validator.
            partial = self._assembled(draft.to_flow, result=result, purpose=STAGE1_PURPOSE)
            validate_traceability(partial, scope.allowed_segment_ids, origin=Origin.AI_GENERATED)
            # Only what this stage is responsible for. Actions belong to stage
            # 1b and navigation to stage 2, so judging the draft on either here
            # would fail it for work that has not been asked for yet; the whole
            # of `validate_completeness` runs once both have answered. Controls
            # stay here, because elements are this stage's output and a repair
            # round is worth more attached to the call that produced them.
            # Both checks scope an element to the screen it is on, so both need
            # the resolved alignment rather than the prompt's ordering: with a
            # shifted list a correctly-cited element represents nothing and the
            # control is reported missing when it is in fact present.
            aligned = self._aligned_keys(draft.screens, evidence, screen_keys)
            problems = [
                *check_control_regression(
                    previous_screens, draft.screens, evidence, screen_keys=aligned
                ),
                *check_control_coverage(draft.screens, evidence, screen_keys=aligned),
            ]
            if problems:
                # Recorded before the raise, so the repair round is measured
                # against this attempt: whatever it did represent is ground the
                # next answer may not give up.
                previous_screens[:] = draft.screens
            self._check(problems, evidence=evidence, stage=STAGE1_PURPOSE)
            return draft

        return self._run_stage(
            session,
            scope=scope,
            run=run,
            prompt=build_stage1_prompt(
                context,
                segments,
                observed_screens=evidence.screen_requirements(),
                observed_interactions=evidence.interactions_by_screen(),
                observed_controls=evidence.controls_by_screen(),
                # The same observations, grouped into the facts they record, so
                # the index states the shape of the demand as well as its
                # contents. The demand itself is unchanged.
                observed_groups=evidence.interaction_groups_by_screen(),
                max_segments=self.max_segments,
            ),
            schema=stage1_schema,
            purpose=STAGE1_PURPOSE,
            repair_purpose=STAGE1_REPAIR_PURPOSE,
            finalize=finalize_draft,
            repair=build_stage1_repair_prompt,
            continuation=continuation,
            continuation_sink=continuation_sink,
            continuation_state=continuation_state,
            # The number of screens this batch actually observed, which the
            # capture states and nothing here guesses. Omitted when there are
            # no requirements - a prose batch has no observed total, and
            # inventing one would be an instruction to pad the answer.
            expected_total=len(requirements) or None,
        )

    def _reconstruct_actions(
        self,
        session: Session,
        *,
        scope: _LoadedScope,
        run: ProcessingRun,
        draft: FlowDraft,
        evidence: SourceEvidence,
        context: FlowPromptContext,
        store: Any = None,
    ) -> _ActionPass:
        """Stage 1b: one call per screen that has recorded interactions.

        The selection rule is that sentence and nothing else — no size
        threshold, no batching, no knowledge of what the application is. A
        project whose source records no interaction at all (prose, in practice)
        makes no calls here and keeps the actions stage 1 wrote, which is what
        leaves the single-pass and prose paths exactly as they were.

        Screens are matched to the recorder's screen keys **by position**, which
        is the contract `build_stage1_prompt` states in words ("Return exactly
        one screen per entry in OBSERVED SCREENS, in that order") and
        `build_stage1_model` backs with a minimum length. A model that returns
        more screens than were observed simply gets no action pass for the
        extras, and `validate_completeness` still has the last word on whether
        the result represents the source.

        Each call is bounded by `flow_repair_attempts` independently, exactly as
        the other stages are, so one screen needing a second attempt does not
        spend another screen's budget.
        """
        by_screen = evidence.interactions_by_screen()
        segments = {segment.segment_id: segment for segment in scope.segment_payloads}
        requirements = evidence.screen_requirements()

        collected: dict[str, list[Action]] = {}
        results: list[LLMResult[Any]] = []
        attempts = 0
        settled: list[ConfidenceAdjustment] = []

        # Reusable stage-1b answers, scoped to the project for the reason
        # `reusable_for_project` sets out: a resume is a new run, so a lookup by
        # run id would find nothing. Each is still validated against the screen,
        # the segments, the planner and the prompt before it is used.
        reusable = (
            store.reusable_index(scope.project.id, purpose=STAGE1B_PURPOSE)
            if store is not None and self._settings.flow_resume_enabled
            else {}
        )
        # A stage-1b batch's identity is its position in the sequence of calls
        # this stage makes, which is deterministic: the screens come from the
        # draft and the sub-batches from the planner, so the Nth call is always
        # the same work. The fingerprint and the screen key are what *validate*
        # that, so a shifted sequence cannot silently reuse the wrong answer.
        call_index = 0

        # **Which recorded screen each reconstructed screen is about, resolved
        # from evidence rather than from list position.** This loop used to be
        # `zip(draft.screens, requirements, strict=False)`, which is correct
        # only while the two lists have the same length in the same order — and
        # `build_stage1_model` deliberately permits neither, its own docstring
        # explaining that there is no `max_length` because "a model describing
        # one observed screen as two would have no way to say so". Stage 1 is
        # also batched, and this zips the concatenation of every batch's screens
        # against the *global* requirement list, so one batch answering with a
        # different count shifts every pair after it. `strict=False` then
        # truncated, and the requirements past the end got no call at all: their
        # interactions were never asked for and surfaced later as "cited by no
        # action", blaming the model for an omission it was never offered the
        # chance to avoid. See `app.flow.screen_binding`.
        binding = bind_screens(
            draft.screens,
            evidence.screens,
            screen_keys=[requirement[0] for requirement in requirements],
        )
        # A recorded screen that nothing represents, where interactions were
        # recorded on it, is unaskable evidence. Refused here, naming the screen
        # and its segments, rather than left to surface downstream as a demand
        # the model could not have met. Keys with no interactions are not a
        # problem: there is nothing to ask about.
        unaskable = [key for key in binding.unbound_keys if by_screen.get(key)]
        if unaskable:
            raise AppError(
                "no reconstructed screen could be matched to a recorded screen "
                "that has interactions",
                # Flat scalars for the keys an operator reads, because
                # `app.diagnostics` passes one level and stringifies anything
                # deeper — the same reason the continuation keys are flat. The
                # nested binding stays here too: it is withheld from the browser
                # and kept on the run's own `error_details`, where the full
                # per-screen history is worth having.
                details={
                    "stage": STAGE1B_PURPOSE,
                    "unmatched_screen_keys": unaskable,
                    "unmatched_screen_count": len(unaskable),
                    "unmatched_interaction_count": sum(
                        len(by_screen.get(key, ())) for key in unaskable
                    ),
                    "reconstructed_screens": len(draft.screens),
                    "recorded_screens": len(requirements),
                    "unmatched_interaction_counts": {
                        key: len(by_screen.get(key, ())) for key in unaskable
                    },
                    "binding": binding.to_dict(),
                },
            )

        # **Said on the run, not only when it fails.** A binding carried by
        # `position` throughout is a run where no screen cited its own
        # observation — which works, and is worth seeing, because it means the
        # evidence-based path is doing nothing and the next reordered answer
        # will be resolved by the weakest rule available. Ids, keys and counts
        # only: no page text, no source content.
        run.input_summary = {
            **(run.input_summary or {}),
            "screen_binding": binding.to_dict(),
        }

        # Driven by the *evidence* now, not by the response: every recorded
        # screen with interactions gets its call, whichever reconstructed screen
        # turns out to be about it.
        # Unpacked: `screen_key` is the only part of the requirement this loop
        # uses now, the element and action floors having been stage 1's.
        for screen_key, _min_elements, _min_actions in requirements:
            recorded = [
                segments[segment_id]
                for segment_id in by_screen.get(screen_key, ())
                if segment_id in segments
            ]
            if not recorded:
                continue
            index = binding.index_of(screen_key)
            if index is None:  # pragma: no cover - `unaskable` refused these
                continue
            screen = draft.screens[index]

            elements = [(element.element_id, element.label) for element in screen.elements]
            checklist = frozenset(segment.segment_id for segment in recorded)
            # This screen's own slice of the evidence, taken once: the request
            # below is built from it and the checks are run against it, so what
            # the model is asked for and what it is judged on cannot drift.
            # Narrowed through the evidence's own helper, so the grouped
            # requirements are sliced with the interactions rather than left
            # holding every other screen's facts.
            screen_evidence = evidence.restricted_to(checklist)

            # One screen can be larger than one call. A screen with hundreds of
            # recorded interactions built a single prompt that grew with the
            # capture — bounded by nothing, because treating a screen as atomic
            # is exactly what makes a unit unbounded. Its groups are divided
            # instead, never split: a group is one fact, and answering it from
            # part of its evidence is what the coverage check refuses.
            #
            # A screen that fits one call yields one sub-batch covering exactly
            # the segments the single call covered, so the common path is
            # untouched.
            sub_batches = plan_group_batches(
                screen_key,
                screen_evidence.interaction_groups,
                {segment.segment_id: len(segment.text) for segment in recorded},
                max_segments=self._settings.flow_group_batch_max_segments,
                max_chars=self._settings.flow_group_batch_max_chars,
            )
            # **Which action schema to send is measured, not assumed**, and
            # measured once per screen because that is what it depends on: every
            # sub-batch of one screen is asked about the same element list.
            #
            # `build_screen_actions_model` stays the default and stays the
            # preference - enumerating this screen's element ids is the only
            # thing that refuses an undeclared element at decode time, and it is
            # free. But the enum is as long as the screen is wide, and a YouTube
            # Music `watch` screen of 222 elements produced a request Vertex
            # refused outright with HTTP 400, seven stage-1 batches and two
            # stage-1b screens having already been paid for in the same run. See
            # `app.flow.action_schema` for the measurements, including the two
            # narrower screens in that run the provider accepted.
            #
            # No element is withheld to make the request smaller: the compact
            # alternative drops the *enum*, not the elements, and enforces the
            # same closed set on the parsed response.
            schema_plan = plan_screen_actions_schema(
                [element_id for element_id, _ in elements],
                model_name=self._settings.gemini_model_flow,
            )
            screen_actions: list[Action] = []
            for sub in sub_batches:
                sub_ids = frozenset(sub.segment_ids)
                sub_recorded = [segment for segment in recorded if segment.segment_id in sub_ids]
                if not sub_recorded:
                    continue
                # Each sub-batch is judged on its own groups only, so a repair is
                # told about the part of the screen it was asked for. The whole
                # screen is still judged whole afterwards, by the unchanged
                # global `validate_completeness`.
                scoped = screen_evidence.restricted_to(sub_ids)

                def finalize_actions(
                    result: LLMResult[Any],
                    *,
                    screen: Screen = screen,
                    scoped: SourceEvidence = scoped,
                ) -> list[Action]:
                    returned = self._validated_output(
                        result, ScreenActions, purpose=STAGE1B_PURPOSE
                    )
                    # Re-validated through the base contract so the per-screen
                    # narrowed types never reach the artifact.
                    plan = ScreenActions.model_validate(returned.model_dump())
                    # A reference to a segment that *records* an interaction is
                    # explicit because the segment says so, not because the model
                    # chose it; see `ground_interaction_confidence`, which touches
                    # nothing else. Done before the checks so the run is not
                    # failed for a value the evidence already decides, and
                    # recorded so the adjustment is reported rather than quiet.
                    actions, adjusted = ground_interaction_confidence(plan.actions, evidence)
                    settled.extend(adjusted)
                    filled = screen.model_copy(update={"actions": actions})
                    # The authoritative checks, against this sub-batch's own
                    # slice, so a repair is told about what it was asked for.
                    self._check(
                        check_interaction_coverage([filled], scoped)
                        + check_interaction_confidence([filled], scoped),
                        evidence=scoped,
                        stage=STAGE1B_PURPOSE,
                    )
                    return actions

                index = call_index
                call_index += 1
                sub_fingerprint = fingerprint_inputs(sub_recorded)
                checkpoint = reusable.get((index, sub_fingerprint))
                if checkpoint is not None and checkpoint.reusable_for(
                    fingerprint=sub_fingerprint,
                    prompt_version=STAGE1B_PROMPT_VERSION,
                    screen_key=screen_key,
                ):
                    # Reused rather than re-asked. Validated through the base
                    # contract, so a checkpoint cannot introduce a shape the
                    # schema would have refused — and the whole-flow
                    # `validate_completeness` still judges the result, so a
                    # reused answer is held to the same standard as a fresh one.
                    restored = ScreenActions.model_validate(checkpoint.output)
                    screen_actions.extend(restored.actions)
                    continue

                prompt = build_screen_actions_prompt(
                    context,
                    screen_id=screen.screen_id,
                    screen_name=screen.name,
                    elements=elements,
                    interactions=sub_recorded,
                    # Which recorded keys are this one screen. Without it the
                    # model is shown `[home]` above segments that read
                    # `On screen "index.html"` and left to reconcile them.
                    recorded_keys=evidence.recorded_keys.get(screen_key, ()),
                    # This sub-batch's interactions as the facts they record.
                    # The citation set is the same; what this adds is which of
                    # the listed segments are one thing repeated.
                    groups=scoped.interaction_groups,
                )

                # A screen whose actions do not fit one response is finished
                # in parts rather than lost: the actions that arrived complete
                # are kept and only the rest are asked for. See
                # `app.flow.continuation`.
                contract, sink, resumed = self._continuation_hooks(
                    store,
                    run=run,
                    purpose=STAGE1B_PURPOSE,
                    chunk_index=index,
                    segment_ids=sub.segment_ids,
                    fingerprint=sub_fingerprint,
                    prompt_version=STAGE1B_PROMPT_VERSION,
                    screen_key=screen_key,
                )
                try:
                    stage = run_with_action_schema_fallback(
                        schema_plan,
                        # `prompt` and the three continuation values are bound
                        # as defaults rather than captured: this lambda is built
                        # inside the sub-batch loop and must answer about *this*
                        # sub-batch, not whichever one the names happen to hold
                        # when it is finally called.
                        lambda actions_schema, prompt=prompt, contract=contract, sink=sink, resumed=resumed: (
                            self._run_stage(
                                session,
                                scope=scope,
                                run=run,
                                prompt=prompt,
                                schema=actions_schema,
                                purpose=STAGE1B_PURPOSE,
                                repair_purpose=STAGE1B_REPAIR_PURPOSE,
                                finalize=finalize_actions,
                                repair=build_screen_actions_repair_prompt,
                                continuation=contract,
                                continuation_sink=sink,
                                continuation_state=resumed,
                            )
                        ),
                    )
                except AppError as exc:
                    self._record_chunk_failure(
                        store,
                        run,
                        exc,
                        purpose=STAGE1B_PURPOSE,
                        chunk_index=index,
                        segment_ids=sub.segment_ids,
                        fingerprint=sub_fingerprint,
                        screen_key=screen_key,
                        total=len(sub_batches),
                        completed=index,
                    )
                    raise
                # Actions from every sub-batch of one screen belong to that
                # screen, so they are concatenated. A sub-batch answers about
                # its own groups, so two of them cannot both claim one.
                screen_actions.extend(stage.output)
                results.append(stage.result)
                attempts += stage.attempts_used
                if store is not None:
                    store.record_completed(
                        run.id,
                        purpose=STAGE1B_PURPOSE,
                        chunk_index=index,
                        segment_ids=sub.segment_ids,
                        screen_key=screen_key,
                        fingerprint=sub_fingerprint,
                        output=ScreenActions(actions=stage.output).model_dump(mode="json"),
                        prompt_version=STAGE1B_PROMPT_VERSION,
                    )

            collected[screen.screen_id] = screen_actions

        if settled:
            # Reported, not applied quietly: a changed provenance value is
            # visible in the run's own summary, with the explanation it
            # replaced, so a reader can see what the evidence settled.
            run.input_summary = {
                **(run.input_summary or {}),
                "interaction_confidence_grounded": [adjustment.to_dict() for adjustment in settled],
            }

        return _ActionPass(by_screen=collected, results=tuple(results), attempts_used=attempts)

    @staticmethod
    def _check(
        problems: Sequence[CompletenessProblem],
        *,
        evidence: SourceEvidence,
        stage: str,
    ) -> None:
        """Raise `CompletenessError` for `problems`, in the shape the loop expects.

        The same error, details and prompt-ready lines `validate_completeness`
        produces, assembled from a subset of the checks so a stage is judged on
        what it was asked for. It reuses the check functions themselves rather
        than restating any rule, so nothing here can drift from — or soften —
        the whole-artifact validation that still runs afterwards.
        """
        if not problems:
            return

        report = CompletenessReport(
            ok=False,
            problems=list(problems),
            interaction_count=len(evidence.interactions),
            control_count=len(evidence.controls),
            navigation_count=len(evidence.navigations),
            triggered_navigation_count=len(evidence.triggered_navigations()),
        )
        details = report.to_details()
        details["stage"] = stage
        raise CompletenessError(
            "the reconstructed flow leaves recorded source observations unrepresented",
            details=details,
            problems=report.problem_lines(),
        )

    # --- transcript reconstruction ---------------------------------------------

    def _mixed_transcript_enabled(self, scope: "_LoadedScope") -> bool:
        """Whether this run takes the mixed path.

        The flag and the shape, in one place, because two callers need the same
        answer: the budget sizing and the strategy branch. Asking twice with
        two spellings is how a run ends up metered as one strategy and executed
        as another.
        """
        return self._settings.flow_mixed_transcript_enabled and scope.is_mixed_transcript

    def _generate_mixed_flow(
        self, session: Session, *, scope: _LoadedScope, run: ProcessingRun
    ) -> _Attempt:
        """A conversation beside a specification or a capture.

        Neither existing route fits on its own. The transcript route builds the
        flow from findings alone — `build_transcript_flow_prompt` does not
        resend the catalogue and tells the model to cite only the IDs the
        findings name — so routing a mixed project there would make every PDF,
        text or capture segment uncitable by construction, and the flow would
        represent only the conversation while traceability still reported `ok`.
        The plain route reads every segment but asks the single-pass question
        the transcript path exists to replace, so the conversation's
        requirements get condensed.

        So the two are composed, in the order that lets each do what it is good
        at::

            all segments   -> existing shared reconstruction        -> Flow
            transcript only -> existing extraction (+ second look)  -> evidence
            Flow + evidence -> existing representation stage         -> Flow'
            Flow'           -> existing audit, traceability, gates

        **Nothing new is asked of a provider.** Every call this makes is a call
        one of the two existing pipelines already makes, with its existing
        prompt, schema and output ceiling. There is no fourth pipeline and no
        new prompt contract, which is why `PROMPT_VERSION` does not move.

        **Attribution.** Extraction's allow-list is the transcript-origin
        segment IDs, so a finding cannot cite a specification or an
        observation. The base reconstruction sees the whole catalogue, so
        static and observed claims cite their own segments. Both halves end up
        in one flow validated against `scope.allowed_segment_ids`, so every
        claim is citable and none is citable that should not be.

        **Conflicts resolve towards what was already reconstructed.**
        `merge_additions` is additive: an existing `rule_id` is skipped rather
        than overwritten, an existing screen gains only the elements and
        actions it lacks, and nothing is reordered or removed. The base
        reconstruction therefore wins, and the conversation can only add what
        the specification left out — which is the safe direction when two
        sources disagree, because the disagreement survives for a human to see
        instead of being silently resolved by whichever stage ran last.

        **Budget.** One `RunBudget` for the whole run, sized to the transcript
        pair, and every stage reserves against it before it calls. Exhaustion
        raises `BudgetExceededError`, which is not repairable, so a run that
        cannot afford to represent its evidence fails instead of returning a
        flow that looks complete.

        **Navigation is the known limitation.** `TranscriptAdditions` carries
        `rules`, `screen_patches` and `new_screens` and no edges, so the
        dedicated navigation stage does not run here. The coverage audit still
        accepts navigation-category evidence, because
        `CATEGORY_CLAIMS[NAVIGATION]` is the structural set and a screen or
        action citing the same segment represents it — so this does not fail
        the gate, but a mixed flow's edge list can be thinner than an
        all-transcript run's. Recorded rather than worked around.
        """
        context = self._context(scope)
        transcript_segments = scope.transcript_origin_segments

        # The whole-run limit, not the per-call one. Raised before any provider
        # call, and never satisfied by truncating: dropping segments would break
        # traceability silently.
        self._check_accepted_input(len(transcript_segments), stage=TRANSCRIPT_EXTRACT_PURPOSE)

        # 1. The shared reconstruction, over every segment, exactly as a
        #    static or walkthrough project gets it. Staged when configured, so
        #    a mixed project holding a capture keeps the per-screen path the
        #    capture needs.
        if self._settings.flow_staged_generation:
            base = self._generate_staged_flow(session, scope=scope, run=run)
        else:
            base = self._generate_valid_flow(
                session, scope=scope, run=run, prompt=self._build_prompt(scope)
            )

        # 2. Extraction over the conversation only. `chunk_segments` bounds
        #    each call; the allow-list bounds what a finding may cite.
        chunks = chunk_segments(transcript_segments)
        self._check_planned_units(len(chunks), stage=TRANSCRIPT_EXTRACT_PURPOSE, unit="chunk")
        # The chunks are only the extraction half; the same projection the
        # transcript-only path records covers the second looks, synthesis,
        # navigation and representation this path also runs. Same stage key,
        # so the wider figure stands. See `RunBudget.admit_plan`.
        self._budget.admit_plan(
            self._project_transcript_calls(len(chunks))["projected_calls_worst_case"],
            stage=TRANSCRIPT_EXTRACT_PURPOSE,
        )
        evidence, extraction = self._extract_transcript_evidence(
            session, scope=scope, run=run, context=context, chunks=chunks
        )

        flow = base.flow
        represent_results: tuple[LLMResult[Any], ...] = ()
        represent_attempts = 0
        coverage = None

        if evidence:
            # 3. Fold the findings into the reconstructed flow, additively.
            flow, represent_results, represent_attempts = self._represent_remaining_evidence(
                session,
                scope=scope,
                run=run,
                context=context,
                flow=flow,
                evidence=evidence,
                total_segments=len(transcript_segments),
                segment_ids=sorted(segment.segment_id for segment in transcript_segments),
            )
            # 4. The edges the conversation states, added to the flow the
            #    reconstruction built. Run *after* representation so the
            #    navigation schema is narrowed to every screen the flow ends up
            #    with, including ones representation added, and *before* the
            #    coverage audit so the edges count towards it.
            flow, navigation_results, navigation_attempts = self._add_transcript_navigation(
                session,
                scope=scope,
                run=run,
                context=context,
                flow=flow,
                evidence=evidence,
                transcript_segment_ids=frozenset(
                    segment.segment_id for segment in transcript_segments
                ),
            )
            represent_results = (*represent_results, *navigation_results)
            represent_attempts += navigation_attempts

            # 5. The audit, and the loud failure when evidence is left over.
            #    `_repair_transcript_coverage` raises `CompletenessError` once
            #    its bound is spent, so an unrepresented requirement fails the
            #    run rather than shipping quietly.
            flow, coverage, repair_results, repair_attempts = self._repair_transcript_coverage(
                session,
                scope=scope,
                run=run,
                prompt=self._build_prompt(scope),
                flow=flow,
                evidence=evidence,
                total_segments=len(transcript_segments),
            )
            represent_results = (*represent_results, *repair_results)
            represent_attempts += repair_attempts

        flow = self._carried_spans(flow, evidence, transcript_segments)

        # The shared contract, unchanged and not bypassed: validated against
        # the **whole** project scope, so a claim from either half is checked
        # against every segment the project owns.
        report = validate_traceability(flow, scope.allowed_segment_ids, origin=Origin.AI_GENERATED)
        run.input_summary = {
            **(run.input_summary or {}),
            "mixed_transcript": {
                "transcript_segments": len(transcript_segments),
                "total_segments": len(scope.segments),
                "chunks": len(chunks),
                "evidence_items": len(evidence),
            },
            **({"transcript_coverage": coverage.to_metrics()} if coverage is not None else {}),
            "run_budget": self._budget.to_metrics(),
            "project_budget": self._project_budget_metrics(),
        }

        return _Attempt(
            flow=flow,
            results=(*base.results, *extraction.results, *represent_results),
            report=report,
            attempts_used=(base.attempts_used + extraction.attempts_used + represent_attempts),
        )

    def _add_transcript_navigation(
        self,
        session: Session,
        *,
        scope: _LoadedScope,
        run: ProcessingRun,
        context: FlowPromptContext,
        flow: Flow,
        evidence: Sequence[TranscriptEvidence],
        transcript_segment_ids: frozenset[str],
    ) -> tuple[Flow, tuple[LLMResult[Any], ...], int]:
        """Add the edges the conversation states to an already-reconstructed flow.

        The mixed path's one gap. `TranscriptAdditions` carries rules, screen
        patches and new screens and no edges, so representation alone leaves a
        mixed flow's navigation graph thinner than an all-transcript run's —
        the conversation's transitions are carried, if at all, by whichever
        screen happens to cite the same segment.

        **The existing navigation stage, reused rather than reimplemented.**
        `FlowDraft` is `Flow` minus `navigation`, field for field, so the
        merged flow projects onto it losslessly and
        `_generate_transcript_navigation` can run against it unchanged. The
        schema it builds is narrowed to *this* flow's screens and each
        from-screen's own actions, which is what makes an edge to a screen that
        does not exist, or triggered by an action that screen does not declare,
        unrepresentable rather than merely rejected afterwards.

        **The projection drops nothing and the merge replaces nothing.**
        `assemble_flow` would hand back a flow whose navigation *is* the plan,
        which for a mixed run would discard the edges the base reconstruction
        established. So the stage's output is read for its edges only and
        `merge_navigation` splices them in additively — the reconstruction
        keeps everything it had, and the conversation can only add transitions
        it left out.

        **Conflicts are never resolved silently.** `navigation_conflicts`
        applies the one case the artifact cannot decide — the same trigger with
        two different conditions — and a run carrying one fails with the
        disagreement spelled out, rather than picking a side. Two edges between
        one pair of screens with *different* triggers are both legitimate and
        are simply added.

        **Citations are held to the transcript's own segments.** The shared
        `finalize_navigation` validates against the whole project scope, which
        is right for the artifact but not strict enough here: an edge produced
        from transcript evidence must rest on transcript evidence. Checked
        after the stage, so the all-transcript path keeps the validation it
        has.

        **Budget.** The call reserves against the same per-run `RunBudget` as
        every other stage. There is deliberately no "skip when low" branch: if
        the run cannot afford the edges its evidence states,
        `BudgetExceededError` propagates and nothing is persisted, which is the
        failure this is supposed to be.
        """
        relevant = navigation_evidence(evidence)
        if not relevant:
            # Nothing in the conversation describes a transition. No call, no
            # cost, and no edges to merge — not a failure.
            return flow, (), 0

        draft = FlowDraft.model_validate(
            flow.model_copy(update={"navigation": []}).model_dump(exclude={"navigation"})
        )
        stage = self._generate_transcript_navigation(
            session,
            scope=scope,
            run=run,
            context=context,
            evidence=relevant,
            draft=draft,
            segment_ids=sorted(transcript_segment_ids),
        )

        foreign = sorted(
            {
                ref.segment_id
                for edge in stage.output.navigation
                for ref in edge.source_refs
                if ref.segment_id not in transcript_segment_ids
            }
        )
        if foreign:
            raise TraceabilityError(
                "transcript navigation cites segments outside the conversation",
                details={
                    "stage": TRANSCRIPT_NAVIGATION_PURPOSE,
                    "foreign_segment_ids": foreign,
                    "transcript_segment_count": len(transcript_segment_ids),
                    "problems": [
                        f"{segment_id} is not a transcript-origin segment" for segment_id in foreign
                    ],
                },
            )

        if conflicts := navigation_conflicts(flow.navigation, stage.output.navigation):
            failure = CompletenessError(
                "transcript navigation contradicts the reconstructed flow",
                details={
                    "stage": TRANSCRIPT_NAVIGATION_PURPOSE,
                    "conflict_count": len(conflicts),
                },
                problems=conflicts,
            )
            # No capture here, deliberately. `_capture_rejected` wants the
            # prompt that caused the failure and this stage builds its own
            # internally; more to the point, a conflict needs no artifact to be
            # readable — each `problems` entry names both sides of the
            # disagreement and the screens it is between.
            raise failure

        merged = merge_navigation(flow, stage.output.navigation)
        # The shared contract on the spliced result, against the whole project
        # scope — the same call every other splice in this module makes.
        validate_traceability(merged, scope.allowed_segment_ids, origin=Origin.AI_GENERATED)
        return merged, (stage.result,), stage.attempts_used

    def _generate_transcript_flow(
        self, session: Session, *, scope: _LoadedScope, run: ProcessingRun
    ) -> _Attempt:
        """Extract the conversation's requirements, then build the flow from them.

        The single call this replaces summarised 150 segments into eleven
        screens and sixteen rules and lost most of the requirement-bearing
        detail, and traceability reported `ok` because every claim it *did*
        make was cited. Nothing was wrong with the validation; the question
        "what did the conversation establish that the flow does not say?" simply
        had nowhere to be asked.

        So it is asked here, against a canonical evidence representation::

            chunks -> evidence -> merged evidence -> Flow -> audit -> repair

        Every stage reuses what the walkthrough path already proved out: bounded
        chunking so no call is large enough to drop material, `_run_stage` for
        per-call repair, and the unchanged shared traceability validation at the
        end. The audit is the new part, and it is deliberately the only thing
        that can decide this reconstruction succeeded.
        """
        context = self._context(scope)
        segments = scope.transcript_segments
        # **The whole-run limit, which is not the per-call one.** This path
        # never builds a whole-catalogue prompt, so `app.flow.prompt`'s
        # `flow_max_segments` cap — the size of one call — never applied to it
        # and was being used here as an acceptance threshold instead. That
        # refused a 600-segment transcript although every stage below is
        # bounded, checkpointed and reconciled, and the reason given was cost
        # rather than any technical property.
        #
        # What is checked now is the input one run accepts and the number of
        # units it plans, both before any provider call and neither satisfied by
        # truncating. A transcript can still exhaust
        # `flow_max_provider_calls_per_run` part-way through; since extraction
        # is checkpointed that is a resumable stop rather than lost work.
        self._check_accepted_input(len(segments), stage=TRANSCRIPT_EXTRACT_PURPOSE)
        chunks = chunk_segments(segments)
        self._check_planned_units(len(chunks), stage=TRANSCRIPT_EXTRACT_PURPOSE, unit="chunk")

        # Recorded before the first call, so a caller reading the run knows
        # whether this input can finish in one execution or will stop resumably.
        plan = self._project_transcript_calls(len(chunks))
        run.input_summary = {**(run.input_summary or {}), "transcript_call_plan": plan}
        # The projection above is the whole transcript plan, not just its
        # chunks: two calls per chunk, synthesis, navigation, the
        # representation batches and the coverage repair. Declared under the
        # same stage key the chunk count was declared under just above, so the
        # wider of the two figures stands rather than the two adding up.
        self._budget.admit_plan(
            plan["projected_calls_worst_case"], stage=TRANSCRIPT_EXTRACT_PURPOSE
        )

        # One store for the whole run, so extraction and the global stages
        # below hang their checkpoints on the same committed row.
        store = self._resumable_store(session, run)
        evidence, extraction = self._extract_transcript_evidence(
            session, scope=scope, run=run, context=context, chunks=chunks, store=store
        )
        if not evidence:
            raise CompletenessError(
                "the transcript established no requirement-bearing evidence",
                details={
                    "stage": TRANSCRIPT_EXTRACT_PURPOSE,
                    "segment_count": len(segments),
                    "chunk_count": len(chunks),
                },
            )

        allowed = frozenset(segment.segment_id for segment in segments)
        synthesis_prompt = build_transcript_flow_prompt(
            context, evidence, segment_ids=sorted(allowed)
        )

        # **The dependency chain the global stages are keyed on.** Each link is
        # the identity of one stage's input, so an upstream change invalidates
        # exactly the stages below it and no others: edited source text changes
        # `source_digest`, and so every link; a differently merged evidence set
        # changes `evidence_digest` and below; a different draft changes
        # navigation and representation while leaving synthesis reusable.
        source_digest = fingerprint_inputs(segments)
        evidence_digest = fingerprint_dependency(
            source_digest,
            fingerprint_artifact(TranscriptEvidenceBatch(evidence=list(evidence))),
        )

        def finalize_draft(result: LLMResult[Any]) -> FlowDraft:
            """Screens, elements, actions and rules — navigation comes next.

            Traceability is checked here, on the draft assembled into a `Flow`
            with no edges, so a bad citation is still caught at the stage that
            produced it rather than after another call has been paid for.
            """
            draft = self._validated_output(result, FlowDraft, purpose=TRANSCRIPT_FLOW_PURPOSE)
            # A screen the model left uncited is attributed from its own
            # elements, actions and rules before the gate sees it. A real run
            # cited one screen of eleven while citing all 31 elements and all 18
            # rules; the citation was present in the artifact, just not on the
            # screen. Derived refs are `inferred` and name their origin, and a
            # screen with nothing beneath it is left for the gate to refuse.
            draft = draft.model_copy(update={"screens": attributed_screens(draft.screens)})
            validate_traceability(
                draft.to_flow(), scope.allowed_segment_ids, origin=Origin.AI_GENERATED
            )
            return draft

        synthesis_results: tuple[Any, ...] = ()
        synthesis_attempts = 0
        draft = self._reusable_global(
            store,
            scope,
            FlowDraft,
            purpose=TRANSCRIPT_FLOW_PURPOSE,
            fingerprint=evidence_digest,
            prompt_version=synthesis_prompt.prompt_version,
        )
        if draft is None:
            synthesis = self._run_stage(
                session,
                scope=scope,
                run=run,
                prompt=synthesis_prompt,
                schema=FlowDraft,
                purpose=TRANSCRIPT_FLOW_PURPOSE,
                repair_purpose=TRANSCRIPT_FLOW_REPAIR_PURPOSE,
                finalize=finalize_draft,
                repair=build_transcript_flow_repair_prompt,
            )
            draft = synthesis.output
            synthesis_results = (synthesis.result,)
            synthesis_attempts = synthesis.attempts_used
            self._record_global(
                store,
                run,
                draft,
                purpose=TRANSCRIPT_FLOW_PURPOSE,
                fingerprint=evidence_digest,
                segment_ids=sorted(allowed),
                prompt_version=synthesis_prompt.prompt_version,
            )
        draft_digest = fingerprint_dependency(evidence_digest, fingerprint_artifact(draft))

        navigation_results: tuple[Any, ...] = ()
        navigation_attempts = 0
        flow = self._reusable_global(
            store,
            scope,
            Flow,
            purpose=TRANSCRIPT_NAVIGATION_PURPOSE,
            fingerprint=draft_digest,
            prompt_version=TRANSCRIPT_NAVIGATION_PROMPT_VERSION,
        )
        if flow is None:
            navigation = self._generate_transcript_navigation(
                session,
                scope=scope,
                run=run,
                context=context,
                evidence=evidence,
                draft=draft,
                segment_ids=sorted(allowed),
            )
            # Assembly and traceability now happen inside the stage's
            # `finalize`, so a cross-reference rejection is captured and
            # repairable where it happened. Doing it out here meant the one
            # failure most worth reading - an edge citing another screen's
            # action - wrote no capture at all.
            flow = navigation.output
            navigation_results = (navigation.result,)
            navigation_attempts = navigation.attempts_used
            self._record_global(
                store,
                run,
                flow,
                purpose=TRANSCRIPT_NAVIGATION_PURPOSE,
                fingerprint=draft_digest,
                segment_ids=sorted(allowed),
                prompt_version=TRANSCRIPT_NAVIGATION_PROMPT_VERSION,
            )
        navigation_digest = fingerprint_dependency(draft_digest, fingerprint_artifact(flow))

        # Represent what the shape did not carry, before the gate judges it.
        # Synthesis answers "what does this application look like?" from every
        # finding at once, which is the right unit for a shape; representing 172
        # individual requirements is a different question, and asking both in
        # one call is what made a real run condense them.
        represent_results: tuple[Any, ...] = ()
        represent_attempts = 0
        represented = self._reusable_global(
            store,
            scope,
            Flow,
            purpose=TRANSCRIPT_REPRESENT_PURPOSE,
            fingerprint=navigation_digest,
            prompt_version=TRANSCRIPT_REPRESENTATION_PROMPT_VERSION,
        )
        if represented is not None:
            flow = represented
        else:
            flow, represent_results, represent_attempts = self._represent_remaining_evidence(
                session,
                scope=scope,
                run=run,
                context=context,
                flow=flow,
                evidence=evidence,
                total_segments=len(segments),
                segment_ids=sorted(allowed),
            )
            self._record_global(
                store,
                run,
                flow,
                purpose=TRANSCRIPT_REPRESENT_PURPOSE,
                fingerprint=navigation_digest,
                segment_ids=sorted(allowed),
                prompt_version=TRANSCRIPT_REPRESENTATION_PROMPT_VERSION,
            )

        flow, coverage, repair_results, repair_attempts = self._repair_transcript_coverage(
            session,
            scope=scope,
            run=run,
            prompt=synthesis_prompt,
            flow=flow,
            evidence=evidence,
            total_segments=len(segments),
        )

        # Extraction verified where in each segment the supporting words are;
        # the claims that reach the artifact were written by a later call that
        # never saw a quotation. This is where the two meet.
        flow = self._carried_spans(flow, evidence, segments)

        # The shared contract, unchanged and not bypassed: the spliced artifact
        # is validated exactly as a generated one is.
        report = validate_traceability(flow, scope.allowed_segment_ids, origin=Origin.AI_GENERATED)
        run.input_summary = {
            **(run.input_summary or {}),
            "transcript_coverage": coverage.to_metrics(),
            # Both levels, side by side: what this run spent, and what the whole
            # project has left. A per-run figure alone cannot answer "can I
            # afford the Hinglish and Tamil runs too?".
            "run_budget": self._budget.to_metrics(),
            "project_budget": self._project_budget_metrics(),
        }

        return _Attempt(
            flow=flow,
            # A reused stage contributes no call, so it contributes no result
            # either; `None` is filtered rather than passed on, because the
            # response reports the provider of the last real call.
            results=tuple(
                item
                for item in (
                    *extraction.results,
                    *synthesis_results,
                    *navigation_results,
                    *represent_results,
                    *repair_results,
                )
                if item is not None
            ),
            report=report,
            attempts_used=(
                extraction.attempts_used
                + synthesis_attempts
                + navigation_attempts
                + represent_attempts
                + repair_attempts
            ),
        )

    def _generate_transcript_navigation(
        self,
        session: Session,
        *,
        scope: _LoadedScope,
        run: ProcessingRun,
        context: FlowPromptContext,
        evidence: Sequence[TranscriptEvidence],
        draft: FlowDraft,
        segment_ids: Sequence[str],
    ) -> "_StageResult[Flow]":
        """Write the edges, against a schema narrowed to the IDs just declared.

        The fix for a real failure. The transcript path used to ask for a whole
        `Flow` — screens, actions and navigation — in one call, against the
        static `Flow` schema. In that schema `NavigationEdge.action_id` is a
        plain nullable string, because JSON Schema cannot express "must be one of
        the action IDs you declare elsewhere in this same document". So nothing
        at the provider could stop an edge naming an action that was never
        declared, and one did: an edge from `checkout-delivery` citing
        `change-address` on a screen whose action list was empty. The contract's
        cross-reference validator caught it and the whole run was rejected after
        a paid call.

        Splitting the stage moves that rule from "checked afterwards" to
        "unrepresentable": `build_navigation_model` turns the screen IDs and
        action IDs the draft actually produced into enumerations, so a reference
        the draft does not contain is not a value the model can emit. With no
        declared actions the field narrows to null *only*, which is the exact
        shape of the failing case.

        The same `build_navigation_model` the walkthrough path has always used,
        called here for the first time by the transcript path. It is reused
        unchanged — this is a new caller, not a new behaviour.
        """
        # Screen-scoped, not draft-scoped. `build_navigation_model` (the
        # walkthrough path's, unchanged) flattens action IDs across every
        # screen, which let an edge leaving one screen cite another screen's
        # action. `build_transcript_navigation_model` pins each variant's
        # `action_id` to its own from-screen's actions.
        navigation_model = build_transcript_navigation_model(draft.screens)

        def finalize_navigation(result: LLMResult[Any]) -> Flow:
            """Validate, assemble and check — all inside the stage.

            Three checks, deliberately in this order:

            1. `_validated_output` against `NavigationPlan`, the *base* class, so
               a provider that ignored the narrowed schema still lands in the
               shared rejection path rather than being trusted because the type
               name looked right.
            2. `assemble_flow`, which re-validates every edge as a plain
               `NavigationEdge` and runs `Flow`'s own cross-reference rules —
               including the per-screen `action_id` rule that the schema now also
               enforces. Kept as the second line of defence, exactly as before.
            3. `validate_traceability`, so a citation problem in the edges is
               caught by the stage that produced them.

            Doing this here rather than after the stage returns is what puts a
            rejection inside `_run_stage`: it is captured for diagnosis and, when
            repair is enabled, repairable against the prompt that caused it.
            """
            plan = self._validated_output(
                result, NavigationPlan, purpose=TRANSCRIPT_NAVIGATION_PURPOSE
            )
            flow = self._assembled(
                lambda: assemble_flow(draft, plan),
                result=result,
                purpose=TRANSCRIPT_NAVIGATION_PURPOSE,
            )
            validate_traceability(flow, scope.allowed_segment_ids, origin=Origin.AI_GENERATED)
            return flow

        return self._run_stage(
            session,
            scope=scope,
            run=run,
            prompt=build_transcript_navigation_prompt(
                context,
                # Only the findings an edge could represent. The whole index was
                # being re-sent here, immediately after synthesis had consumed
                # it, for a measured 15,409-15,614 input tokens — the call that
                # met a 429. Nothing is discarded: every finding stays in the
                # merged set, the flow and the coverage audit.
                navigation_evidence(evidence),
                screens=draft.screens,
                segment_ids=segment_ids,
            ),
            schema=navigation_model,
            purpose=TRANSCRIPT_NAVIGATION_PURPOSE,
            repair_purpose=TRANSCRIPT_NAVIGATION_REPAIR_PURPOSE,
            finalize=finalize_navigation,
            repair=build_transcript_navigation_repair_prompt,
        )

    @staticmethod
    def _document_spans(
        flow: Flow, quotes: Sequence[Any], segments: Sequence[SourceSegmentSchema]
    ) -> Flow:
        """Verify each offered quotation and attach the spans it earns.

        One quotation per segment is the usable case. Where the model offered
        two different quotations for one segment there is no single answer to
        "where in this segment is the evidence", so that segment gets no span -
        the same uniqueness rule `locate_quotation` applies within a segment,
        and the same one `_carried_spans` applies on the transcript path.

        A quotation naming a segment this run never loaded is ignored: it cannot
        be checked against anything, and an unverifiable coordinate is worse
        than none.
        """
        if not quotes:
            return flow
        texts = {segment.segment_id: segment.text for segment in segments}
        located: dict[str, set[tuple[int, int]]] = {}
        for offered in quotes:
            text = texts.get(offered.segment_id)
            if text is None:
                continue
            outcome = locate_quotation(text, offered.quote)
            if outcome.located:
                located.setdefault(offered.segment_id, set()).add(
                    (outcome.start_char, outcome.end_char)
                )
        spans = {key: next(iter(value)) for key, value in located.items() if len(value) == 1}
        if not spans:
            return flow
        return Flow.model_validate(apply_segment_spans(flow.model_dump(mode="json"), spans, texts))

    @staticmethod
    def _carried_spans(
        flow: Flow,
        evidence: Sequence[TranscriptEvidence],
        segments: Sequence[SourceSegmentSchema],
    ) -> Flow:
        """Carry extraction's verified spans onto the claims that cite the segment.

        **Why a transfer is needed at all.** The spans are verified during
        extraction, on `TranscriptEvidence`, which is never persisted. Synthesis
        then asks the model for a *fresh* `FlowDraft` citing segment ids, so the
        reference objects that reach the artifact have never seen a quotation.
        Without this step the whole mechanism would work and nothing would ever
        show a highlight.

        **The rule, and its limit.** A span is a property of (finding, segment).
        What the artifact has is (claim, segment). So a span is carried only when
        the segment has **exactly one** distinct verified span across all the
        evidence: then "where in this segment is the supporting text" has a
        single answer and attaching it is sound. Where two findings located
        different passages in one segment there is no single answer, and the
        claim stays segment-level rather than being given the first one found -
        the same uniqueness policy `locate_quotation` applies one level down.

        A reference that already carries a span keeps it, and a span that does
        not fit the stored text is not applied, both enforced by
        `apply_segment_spans`.
        """
        spans = spans_by_segment(reference for item in evidence for reference in item.source_refs)
        if not spans:
            return flow
        texts = {segment.segment_id: segment.text for segment in segments}
        return Flow.model_validate(apply_segment_spans(flow.model_dump(mode="json"), spans, texts))

    @staticmethod
    def _localise_batch(
        batch: TranscriptEvidenceBatch, segments: Sequence[SourceSegmentSchema]
    ) -> tuple[TranscriptEvidenceBatch, dict[str, str]]:
        """Turn each citation's candidate quotation into a verified span.

        **Done here because this is the only place that holds both halves.** The
        candidate came back from this call, and the canonical text of the
        segments this call was sent is in hand; one stage later the quotation is
        gone and one stage earlier there is nothing to check. `texts` is built
        from the chunk's own segments, so a quotation attributed to a segment
        that was not supplied to this call cannot be localised against anything
        - which is the behaviour wanted, not a gap.

        The candidate is cleared either way and the batch re-validated through
        its own contract, so what continues down the pipeline is a normal
        `TranscriptEvidenceBatch` carrying offsets instead of model prose.

        Returns the batch and the refusals by segment id, which the run summary
        reports: "this quotation could not be placed" is a fact about the
        extraction worth seeing, not a silent no-op.
        """
        texts = {segment.segment_id: segment.text for segment in segments}
        payload = batch.model_dump(mode="json")
        refusals: dict[str, str] = {}
        for finding in payload.get("evidence", []):
            localised, refused = localise_references(
                [
                    SourceRefSchema.model_validate(reference)
                    for reference in finding.get("source_refs", [])
                ],
                texts,
            )
            finding["source_refs"] = localised
            for segment_id, refusal in refused.items():
                refusals[segment_id] = refusal.value
        return TranscriptEvidenceBatch.model_validate(payload), refusals

    def record_failed_run(self) -> bool:
        """Give the last failed run a durable terminal state. Safe to call always.

        **Call this after the failing unit of work has been resolved**, which
        for a request means after `rollback`. `reconstruct` cannot do it itself:
        its own session holds a row lock on `processing_runs` that is only
        released when that transaction ends, so an `UPDATE` on a second
        connection — and it has to be a second connection, for the reason the
        checkpoints use one — waits for a lock the same request is holding.
        `app.api.v1.flow` is therefore the caller.

        Returns `True` when a row was actually moved to `failed`, so a caller
        or a test can tell "recorded" from "there was nothing to record".

        **Only for a run whose row has been committed.** `_checkpointing`
        commits the run before batching so checkpoints can reference it; a run
        that never reached that point is rolled back with the unit of work, so
        nothing is stranded and nothing needs writing. `run_is_visible` is the
        same question `_checkpointing` asks and it answers this one too: a row
        the store can see is exactly a row that would otherwise survive as
        `running`.

        **What is stored is what a chunk's failure stores**, plus the
        classification: `AppError.details`, which is already scrubbed at the
        provider boundary and deliberately excludes `LLMError.raw_output`
        because a stored error must not carry the model's own text; the
        `app.flow.failures` reason, so a reader can tell a refused request from
        a truncation from a budget stop without parsing a message; and
        `app.diagnostics`' own payload, so the run row answers the same
        question the 502 body answers.

        **Never raises, and never twice.** The run has already failed by the
        time this runs, and replacing its real error with a bookkeeping error
        would lose the only diagnostic there is. The pending record is cleared
        whatever happens, and `record_run_failed` is itself conditional on the
        row being non-terminal, so a second call changes nothing.
        """
        pending, self._pending_failure = self._pending_failure, None
        if pending is None:
            return False
        store = self._checkpoints()
        if store is None:
            return False
        try:
            if not store.run_is_visible(pending.run_id):
                return False
            return bool(
                store.record_run_failed(
                    pending.run_id,
                    error_message=pending.error_message,
                    error_details=pending.error_details,
                    project_id=pending.project_id,
                    restore_project_status=pending.previous_project_status,
                )
            )
        except Exception:  # never raises - see the docstring
            logger.warning(
                "could not record the terminal state of run %s",
                pending.run_id,
                exc_info=True,
            )
            return False

    def _record_chunk_failure(
        self,
        store: Any,
        run: ProcessingRun,
        exc: AppError,
        *,
        purpose: str,
        chunk_index: int,
        segment_ids: Sequence[str],
        total: int,
        completed: int,
        fingerprint: str | None = None,
        screen_key: str | None = None,
    ) -> None:
        """Record that one unit failed, and say where a resume should start.

        The shape stage 1, stage 1b and stage 2 each write inline. Factored out
        here because the transcript path needs it in two places — the extraction
        call and its second look — and a unit whose failure is recorded in only
        one of them is the defect being fixed, not a smaller version of it.

        The run still fails: the details are added to the error rather than
        swallowing it, because a partial reconstruction is never a result.
        """
        # **Why a unit stopped, not merely that it did.** A chunk refused by
        # a configured ceiling before the call was made and a chunk whose call
        # actually failed are both unfinished, and `ChunkStatus` has one value
        # for both. Rather than add a status — which would mean a migration, a
        # new native enum value and every reader updated — the distinction is
        # carried in the already-structured diagnostic, which the resume path
        # and the API can both read. A refused unit cost nothing and should be
        # retried as soon as the ceiling allows; a failed one may well fail
        # again, and a caller deciding what to do needs to know which it is.
        kind = (
            CHUNK_STOPPED_AT_CEILING
            if isinstance(exc, BudgetExceededError)
            else CHUNK_EXECUTION_FAILED
        )
        # The finer classification alongside it, additively: a truncation, a
        # provider fault and a rejected-but-billed answer are all
        # `execution_failed` to the resume path, and all call for different
        # action. See `app.flow.failures`.
        reason = failure_details(exc)
        details = {**exc.details, "failure_kind": kind, **reason}
        if store is not None:
            store.record_failed(
                run.id,
                purpose=purpose,
                chunk_index=chunk_index,
                segment_ids=segment_ids,
                error_message=exc.message,
                error_details=details,
                fingerprint=fingerprint,
                screen_key=screen_key,
            )
        # Added to the error whether or not a store was available, so a caller
        # always learns how far the run got; `resumable` stays keyed on the
        # store, because without one there is nothing to resume from.
        exc.details.update(
            {
                "failure_kind": kind,
                **reason,
                "resumable": store is not None,
                "batches_total": total,
                "batches_completed": completed,
                "resume_from_batch": chunk_index,
                "processing_run_id": str(run.id),
            }
        )

    def _extract_transcript_evidence(
        self,
        session: Session,
        *,
        scope: _LoadedScope,
        run: ProcessingRun,
        context: FlowPromptContext,
        chunks: Sequence[TranscriptChunk],
        store: Any = _UNSET,
    ) -> tuple[list[TranscriptEvidence], _ActionPass]:
        """One extraction call per chunk, checkpointed, then a deterministic merge.

        Every segment reaches exactly one chunk's own range, so nothing is
        skipped however long the transcript; overlap means a requirement
        established across a question and its answer is visible to both calls,
        and the merge collapses the duplicate while keeping both citations.

        A chunk may legitimately return nothing — a stretch of greetings
        establishes no requirement — so an empty answer is accepted here and
        the "did the transcript say anything at all" question is asked once,
        over the merged result, by the caller.

        **The second look.** Reading a whole chunk in one call is where recall
        goes: the model engages with most of it and silently passes over a
        segment whose topic a neighbour already covered, which is how a real
        conversation lost "an unsupported country can still be selected" and
        "the client receives a payment session identifier" — both subordinate
        clauses inside dense multi-turn paragraphs whose other statements were
        extracted. Nothing could notice it, because the findings that *were*
        returned cited their segments correctly.

        So when a call skips some of its chunk selectively,
        `segments_for_second_look` names what it passed over and those segments
        are read again on their own. This is the module's own chunking thesis
        one level down — fewer segments per call means more attention each —
        and the isolation does the work: the neighbour that made the statement
        look redundant is no longer in the prompt. At most one extra call per
        chunk, never a loop, and a second look that returns nothing is
        accepted, so filler stays filler and no finding is ever forced.

        **Each call is checkpointed, which it was not before.** Extraction is
        the longest and most expensive part of a transcript run — one call per
        chunk, plus a second look where recall demanded one — and every one of
        them used to be discarded by any later failure. `app.api.v1.flow`
        commits only on success, so a synthesis failure after sixty-six
        extraction calls rolled back the run row and left nothing to resume
        from, by construction. Now each call's validated answer is written to
        `processing_run_chunks` on its own transaction as it completes, under
        the same contract the capture and document paths use:

        * the chunk's **index** is its identity, and planning is deterministic,
          so the same transcript and the same bounds always produce the same
          chunk at the same index;
        * the fingerprint covers the segments the call was **sent** — own plus
          overlap — because that is what determines the answer. A re-ingested
          or reordered transcript therefore invalidates the checkpoint rather
          than mixing two eras of evidence into one flow;
        * the **prompt version** is taken from the prompt actually built, so an
          edited extraction prompt invalidates every answer it would change
          without anyone having to remember to bump a second constant;
        * the second look is a **separate purpose at the same index**, because
          it answers a different question about a subset of the chunk. The
          unique constraint is on `(run, purpose, chunk_index)`, so the two
          coexist and neither can be mistaken for the other.

        Reuse is still validated rather than trusted: a matching index is not a
        matching chunk, so `Checkpoint.reusable_for` pins the segment set and
        the prompt, and the stored answer is re-parsed through
        `TranscriptEvidenceBatch` so a checkpoint cannot introduce a shape the
        schema would have refused.
        """
        batches: list[TranscriptEvidenceBatch] = []
        results: list[LLMResult[Any]] = []
        attempts = 0
        reused = 0
        # Quotations the server could not place, by segment. Reported rather
        # than dropped: a candidate that is absent from the text or appears
        # twice in it says something about the extraction.
        quote_refusals: dict[str, str] = {}

        # The caller may already hold the store - the transcript path acquires
        # it once so extraction and the global stages below share one committed
        # run - and acquiring it twice would commit twice for nothing.
        if store is _UNSET:
            store = self._resumable_store(session, run)
        # Scoped to the project rather than this run, for the reason
        # `CheckpointStore.reusable_for_project` sets out: a resume is a new
        # request and so a new run, and a lookup by run id would never find
        # anything. Each checkpoint is still validated against this chunk's own
        # segments and prompt before it is used.
        resume = store is not None and self._settings.flow_resume_enabled
        reusable_first = (
            store.reusable_index(scope.project.id, purpose=TRANSCRIPT_EXTRACT_PURPOSE)
            if resume
            else {}
        )
        reusable_second = (
            store.reusable_index(scope.project.id, purpose=TRANSCRIPT_SECOND_LOOK_PURPOSE)
            if resume
            else {}
        )

        for chunk in chunks:
            allowed = frozenset(chunk.segment_ids)
            prompt = build_transcript_extraction_prompt(context, chunk.segments)

            # Content, not just ids: an edit under an unchanged segment id
            # has to invalidate the answer derived from the old wording.
            chunk_fingerprint = fingerprint_inputs(chunk.segments)
            checkpoint = reusable_first.get((chunk.index, chunk_fingerprint))
            if checkpoint is not None and checkpoint.reusable_for(
                fingerprint=chunk_fingerprint,
                prompt_version=prompt.prompt_version,
            ):
                first_output = TranscriptEvidenceBatch.model_validate(checkpoint.output)
                reused += 1
            else:
                try:
                    first = self._extract_one(
                        session,
                        scope=scope,
                        run=run,
                        prompt=prompt,
                        allowed=allowed,
                        schema_ids=chunk.segment_ids,
                        purpose=TRANSCRIPT_EXTRACT_PURPOSE,
                        repair_purpose=TRANSCRIPT_EXTRACT_REPAIR_PURPOSE,
                    )
                except AppError as exc:
                    self._record_chunk_failure(
                        store,
                        run,
                        exc,
                        purpose=TRANSCRIPT_EXTRACT_PURPOSE,
                        chunk_index=chunk.index,
                        segment_ids=chunk.segment_ids,
                        fingerprint=chunk_fingerprint,
                        total=len(chunks),
                        completed=chunk.index,
                    )
                    raise
                first_output, refused = self._localise_batch(first.output, chunk.segments)
                quote_refusals.update(refused)
                results.extend(first.results)
                attempts += first.attempts_used
                if store is not None:
                    store.record_completed(
                        run.id,
                        purpose=TRANSCRIPT_EXTRACT_PURPOSE,
                        chunk_index=chunk.index,
                        segment_ids=chunk.segment_ids,
                        output=first_output.model_dump(mode="json"),
                        prompt_version=prompt.prompt_version,
                        fingerprint=chunk_fingerprint,
                    )
            batches.append(first_output)

            # Derived from the chunk and the answer, so it is the same set
            # whether that answer came from a call or from a checkpoint — which
            # is what makes a resumed run ask the same second-look question.
            passed_over = segments_for_second_look(chunk, first_output.evidence)
            if not passed_over:
                continue

            second_ids = tuple(segment.segment_id for segment in passed_over)
            second_prompt = build_transcript_extraction_prompt(
                context, passed_over, second_look=True
            )
            second_fingerprint = fingerprint_inputs(passed_over)
            checkpoint = reusable_second.get((chunk.index, second_fingerprint))
            if checkpoint is not None and checkpoint.reusable_for(
                fingerprint=second_fingerprint,
                prompt_version=second_prompt.prompt_version,
            ):
                batches.append(TranscriptEvidenceBatch.model_validate(checkpoint.output))
                reused += 1
                continue

            try:
                second = self._extract_one(
                    session,
                    scope=scope,
                    run=run,
                    prompt=second_prompt,
                    # Citations are still checked against the whole chunk, not
                    # only the re-read segments: the overlap a finding may rest
                    # on is part of this chunk either way.
                    allowed=allowed,
                    schema_ids=second_ids,
                    purpose=TRANSCRIPT_SECOND_LOOK_PURPOSE,
                    repair_purpose=TRANSCRIPT_SECOND_LOOK_REPAIR_PURPOSE,
                )
            except AppError as exc:
                self._record_chunk_failure(
                    store,
                    run,
                    exc,
                    purpose=TRANSCRIPT_SECOND_LOOK_PURPOSE,
                    chunk_index=chunk.index,
                    segment_ids=second_ids,
                    fingerprint=second_fingerprint,
                    total=len(chunks),
                    completed=chunk.index,
                )
                raise
            second_output, refused = self._localise_batch(second.output, passed_over)
            quote_refusals.update(refused)
            batches.append(second_output)
            results.extend(second.results)
            attempts += second.attempts_used
            if store is not None:
                store.record_completed(
                    run.id,
                    purpose=TRANSCRIPT_SECOND_LOOK_PURPOSE,
                    chunk_index=chunk.index,
                    segment_ids=second_ids,
                    output=second_output.model_dump(mode="json"),
                    prompt_version=second_prompt.prompt_version,
                    fingerprint=second_fingerprint,
                )

        run.input_summary = {
            **(run.input_summary or {}),
            "transcript_extraction": {
                "chunk_count": len(chunks),
                "calls_reused": reused,
                "segments_planned": sum(len(chunk.own_segment_ids) for chunk in chunks),
                "checkpointing": store is not None,
                "quotations_located": sum(
                    1
                    for batch in batches
                    for finding in batch.evidence
                    for reference in finding.source_refs
                    if reference.has_span
                ),
                "quotations_unplaceable": dict(sorted(quote_refusals.items())),
            },
        }
        return merge_evidence(batches), _ActionPass(
            by_screen={}, results=tuple(results), attempts_used=attempts
        )

    def _extract_one(
        self,
        session: Session,
        *,
        scope: _LoadedScope,
        run: ProcessingRun,
        prompt: FlowPrompt,
        allowed: frozenset[str],
        schema_ids: Sequence[str],
        purpose: str,
        repair_purpose: str,
    ) -> "_EvidencePass":
        """One evidence call, with a *targeted* repair for citation defects.

        Two different failures, repaired two different ways:

        * the provider could not produce the schema at all — invalid JSON, a
          missing field. `_run_stage` handles it as it handles every other
          stage, re-asking for the whole findings list, because there is no
          partial answer to keep.
        * the batch parsed but some findings break the citation rule. That is
          what actually happened on a real run: one chunk returned about thirty
          findings of which three cited a segment as inferred without an
          `inference_reason`. Re-asking for the whole batch to fix three strings
          cost a second full-price generation and truncated the run, so instead
          the defective ids are named, only those are re-requested, and
          `splice_repaired_evidence` puts them back. Every finding that was
          already correct is kept as-is.

        The citation check runs again on the spliced batch, so a repair that
        does not fix the defect fails loudly rather than being assumed good.
        Bounded by `flow_repair_attempts` like every other repair here; with 0
        the first citation failure propagates untouched.
        """

        def finalize_shape(result: LLMResult[Any]) -> TranscriptEvidenceBatch:
            """Shape only: the citation rule is checked outside, where it can be
            repaired in place rather than by regenerating everything."""
            returned = self._validated_output(result, TranscriptEvidenceBatch, purpose=purpose)
            return TranscriptEvidenceBatch.model_validate(returned.model_dump())

        stage = self._run_stage(
            session,
            scope=scope,
            run=run,
            prompt=prompt,
            schema=build_evidence_model(schema_ids),
            purpose=purpose,
            repair_purpose=repair_purpose,
            finalize=finalize_shape,
            repair=build_transcript_evidence_retry_prompt,
        )
        batch = stage.output
        results: list[LLMResult[Any]] = [stage.result]
        attempts = stage.attempts_used

        for _ in range(self._settings.flow_repair_attempts + 1):
            try:
                self._check_evidence_citations(batch, allowed=allowed)
                return _EvidencePass(output=batch, results=tuple(results), attempts_used=attempts)
            except LLMError as exc:
                defective_ids = exc.details.get(DEFECTIVE_EVIDENCE_IDS) or []
                defective = defective_findings(batch, defective_ids)
                if attempts > self._settings.flow_repair_attempts or not defective:
                    # The bound is spent, or the defect is not attributable to
                    # named findings and so cannot be asked for in isolation.
                    self._capture_rejected(
                        scope=scope,
                        run=run,
                        prompt=prompt,
                        purpose=purpose,
                        attempt=attempts - 1,
                        exc=exc,
                        rejected=batch,
                    )
                    self._record_attempt(
                        exc,
                        attempt=attempts - 1,
                        max_repairs=self._settings.flow_repair_attempts,
                        purpose=purpose,
                    )
                    raise

                repair = self._run_stage(
                    session,
                    scope=scope,
                    run=run,
                    prompt=build_transcript_evidence_repair_prompt(
                        prompt,
                        defective=defective,
                        problems=self._problem_lines(exc),
                    ),
                    schema=build_evidence_model(schema_ids),
                    purpose=TRANSCRIPT_EVIDENCE_REPAIR_PURPOSE,
                    repair_purpose=TRANSCRIPT_EVIDENCE_REPAIR_PURPOSE,
                    finalize=finalize_shape,
                    repair=build_transcript_evidence_retry_prompt,
                )
                results.append(repair.result)
                attempts += repair.attempts_used
                batch = splice_repaired_evidence(batch, repair.output, defective_ids=defective_ids)

        # `range(n + 1)` always yields at least one iteration, and every path in
        # it either returns or raises.
        raise AssertionError("unreachable: the evidence repair loop is bounded and total")

    @staticmethod
    def _check_evidence_citations(
        batch: TranscriptEvidenceBatch, *, allowed: frozenset[str]
    ) -> None:
        """Every finding must cite segments from its own chunk, and must cite.

        The citation rule enforced where a repair can still fix it, rather than
        left to the traceability check at the end of the run. Checked
        structurally — a set of IDs against a set of IDs — so it is indifferent
        to the language of the transcript. An inferred citation still needs its
        reason, which is the same rule `SourceRef` applies, asserted here
        against the finding as a whole.

        Every problem names the `evidence_id` it belongs to, and the set of
        offending ids travels in `details` so the repair can be targeted at them
        rather than at the whole batch.
        """
        problems: list[str] = []
        defective: set[str] = set()
        for item in batch.evidence:
            if not item.source_refs:
                problems.append(
                    f"{item.evidence_id}: cites no segment; every finding needs "
                    "at least one `source_refs` entry"
                )
                defective.add(item.evidence_id)
                continue
            unknown = sorted(item.segment_ids - allowed)
            if unknown:
                problems.append(
                    f"{item.evidence_id}: cites {unknown}, which are not segments "
                    "of this chunk; copy an ID from the SEGMENTS list verbatim"
                )
                defective.add(item.evidence_id)
            # An inferred citation must be justified, and the justification
            # belongs on the citation — which is where `TRACEABILITY_RULES`
            # asks for it and where `app.artifacts.traceability` checks for it.
            #
            # This used to read `item.inference_reason` instead, the
            # finding-level field, and *only* that. So a real run was rejected
            # for output that was correct: two findings cited a question as
            # inferred support for the answer in the next segment and explained
            # exactly that, on the citation. The model had followed the
            # documented contract and the check was looking somewhere else.
            #
            # The rule is now per-citation rather than per-finding, which is
            # stricter — three inferred citations need three reasons, where one
            # finding-level reason used to cover all of them. The finding-level
            # field still satisfies it, so nothing that passed before fails now.
            for ref in item.source_refs:
                if ref.confidence is not SourceConfidence.INFERRED:
                    continue
                if not (ref.inference_reason or item.inference_reason):
                    problems.append(
                        f"{item.evidence_id}: cites {ref.segment_id} as inferred "
                        "without an `inference_reason` on the citation"
                    )
                    defective.add(item.evidence_id)

        if problems:
            raise LLMError(
                "transcript evidence did not cite its own segments",
                details={
                    "purpose": TRANSCRIPT_EXTRACT_PURPOSE,
                    REPAIRABLE_OUTPUT: True,
                    "problems": [{"detail": problem} for problem in problems],
                    # Which findings are wrong, so the repair can ask for only
                    # those. Without this the only possible repair was "send the
                    # whole batch again", which cost a full regeneration — 14,340
                    # output tokens against a 16,000 ceiling — to fix three
                    # missing strings, and truncated the run.
                    DEFECTIVE_EVIDENCE_IDS: sorted(defective),
                },
            )

    def _represent_remaining_evidence(
        self,
        session: Session,
        *,
        scope: _LoadedScope,
        run: ProcessingRun,
        context: FlowPromptContext,
        flow: Flow,
        evidence: Sequence[TranscriptEvidence],
        total_segments: int,
        segment_ids: Sequence[str],
    ) -> tuple[Flow, tuple[LLMResult[Any], ...], int]:
        """Represent the requirements synthesis did not carry, batch by batch.

        The chunking thesis one stage later. Extraction is batched because one
        call cannot *read* 150 segments; this exists because one call cannot
        *represent* 183 findings. A real run proved the second half: 172
        requirement-bearing findings in, 13 screens / 36 rules / 2 validations /
        zero actions out, at 8,212 output tokens against a 14,000 ceiling. It
        was not truncated — it condensed, which is what one bounded answer to an
        unbounded request looks like, and is the same failure the module
        docstring records for the original single-call design.

        Not a repair, and deliberately not bounded by `flow_repair_attempts`. A
        repair re-asks for output that was invalid; nothing here was invalid.
        The question was asked at the wrong granularity, and this asks it at the
        right one, so the setting that pins repairs at zero is untouched.

        Bounded three ways, which is what keeps it terminating and affordable:

        * only *unrepresented* requirement-bearing findings are batched, so a
          synthesis that carried everything costs no calls at all;
        * the audit re-runs after each splice, so a batch whose claims also
          covered later findings shrinks the remaining work;
        * `transcript_max_representation_batches` is a hard stop, and 0
          disables the stage outright.

        Every answer goes through `merge_additions`, which is additive and
        deterministic, and through `validate_traceability` — so a batch can only
        add representation, can never remove or rewrite an existing claim, and
        can never introduce a citation outside the scope. The completeness gate
        that follows is unchanged and still fails the run if anything is left.
        """
        results: list[LLMResult[Any]] = []
        attempts = 0
        max_batches = self._settings.transcript_max_representation_batches
        if max_batches <= 0:
            return flow, (), 0

        batch_size = self._settings.transcript_evidence_batch_max_items
        for _ in range(max_batches):
            coverage = audit_coverage(flow, evidence, total_segments=total_segments)
            if coverage.ok:
                break
            missing_ids = {verdict.evidence_id for verdict in coverage.unrepresented}
            # Kept in the evidence's own order, so the batches a given run makes
            # are a function of the evidence and nothing else.
            missing = [item for item in evidence if item.evidence_id in missing_ids]
            batch = batch_evidence(missing, max_items=batch_size)[0]

            # Built from *this* iteration's flow, so each batch is constrained
            # by the screens and controls that exist when it is asked. A patch
            # is pinned to one screen and can only trigger an action with that
            # screen's own elements; borrowing a sibling's is unrepresentable.
            additions_model = build_transcript_additions_model(flow)

            def finalize_additions(
                result: LLMResult[Any], current: Flow = flow
            ) -> TranscriptAdditions:
                """Parse, then check ownership against the flow being extended.

                The schema already bounds what the model can say. This is the
                deterministic second defence, and it is the layer that can see
                both sides: a patch action may be triggered by a control the
                screen already has or by one the same patch declares, and
                neither is visible from the patch alone. Problems are reported,
                never repaired — an `element_id` is not remapped to a
                similarly-named control and not quietly nulled, because either
                would invent a relationship nobody described.
                """
                additions = self._validated_output(
                    result, TranscriptAdditions, purpose=TRANSCRIPT_REPRESENT_PURPOSE
                )
                if problems := patch_ownership_problems(current, additions):
                    raise LLMError(
                        "representation additions broke screen ownership",
                        details={
                            "purpose": TRANSCRIPT_REPRESENT_PURPOSE,
                            "problems": problems,
                        },
                    )
                return additions

            stage = self._run_stage(
                session,
                scope=scope,
                run=run,
                prompt=build_transcript_representation_prompt(
                    context,
                    findings=batch,
                    screens=flow.screens,
                    rule_ids=_rule_ids(flow),
                    segment_ids=segment_ids,
                ),
                schema=additions_model,
                purpose=TRANSCRIPT_REPRESENT_PURPOSE,
                repair_purpose=TRANSCRIPT_REPRESENT_REPAIR_PURPOSE,
                finalize=finalize_additions,
                repair=build_transcript_flow_repair_prompt,
            )
            results.append(stage.result)
            attempts += stage.attempts_used

            # Bound explicitly: the splice must use *this* iteration's flow and
            # additions, not whatever the names hold when the callable runs.
            def splice(current: Flow = flow, additions: TranscriptAdditions = stage.output) -> Flow:
                return merge_additions(current, additions)

            spliced = attribute_screens(
                self._assembled(splice, result=stage.result, purpose=TRANSCRIPT_REPRESENT_PURPOSE)
            )
            validate_traceability(spliced, scope.allowed_segment_ids, origin=Origin.AI_GENERATED)
            if _rule_ids(spliced) == _rule_ids(flow) and spliced == flow:
                # The batch added nothing the splice kept. Asking again would
                # send the identical prompt and buy the identical answer, so the
                # stage stops and lets the completeness gate report the gap.
                flow = spliced
                break
            flow = spliced

        return flow, tuple(results), attempts

    def _repair_transcript_coverage(
        self,
        session: Session,
        *,
        scope: _LoadedScope,
        run: ProcessingRun,
        prompt: FlowPrompt,
        flow: Flow,
        evidence: Sequence[TranscriptEvidence],
        total_segments: int,
    ) -> tuple[Flow, CoverageReport, tuple[LLMResult[Any], ...], int]:
        """Audit the flow against the evidence and ask for what is missing.

        Bounded by `flow_repair_attempts`, like every other repair here, and
        targeted: the prompt names the unrepresented findings and the answer is
        spliced in additively, so recovering one requirement cannot cost
        another. The audit runs again after each splice, which is what makes the
        loop terminate on evidence rather than on optimism.

        A run that still has unrepresented requirement-bearing evidence when the
        bound is spent **fails**. That is the whole point: the previous
        behaviour was to succeed quietly while the requirements were missing.
        Evidence that cannot be expressed in the `Flow` contract is reported in
        the error's details rather than silently dropped, so it can be read
        and acted on.
        """
        results: list[LLMResult[Any]] = []
        attempts = 0
        coverage = audit_coverage(flow, evidence, total_segments=total_segments)

        for _ in range(self._settings.flow_repair_attempts):
            if coverage.ok:
                break
            missing_ids = {verdict.evidence_id for verdict in coverage.unrepresented}
            missing = [item for item in evidence if item.evidence_id in missing_ids]

            # The same screen-scoped additions schema the representation stage
            # uses. Both splice into an existing flow, so both had the same
            # latent defect: `FlowAdditions.screens` is a list of `Screen`, and
            # `Screen` demands self-consistency, so an action triggered by a
            # control the screen *already* has could not be expressed. This
            # path only ever runs with repairs enabled, which is why the
            # representation stage met it first.
            additions_model = build_transcript_additions_model(flow)

            def finalize_additions(
                result: LLMResult[Any], current: Flow = flow
            ) -> TranscriptAdditions:
                additions = self._validated_output(
                    result, TranscriptAdditions, purpose=TRANSCRIPT_REPAIR_PURPOSE
                )
                if problems := patch_ownership_problems(current, additions):
                    raise LLMError(
                        "coverage repair additions broke screen ownership",
                        details={
                            "purpose": TRANSCRIPT_REPAIR_PURPOSE,
                            "problems": problems,
                        },
                    )
                return additions

            stage = self._run_stage(
                session,
                scope=scope,
                run=run,
                prompt=build_transcript_additions_prompt(
                    prompt,
                    missing=missing,
                    flow_json=json.dumps(flow.model_dump(mode="json"), indent=2),
                ),
                schema=additions_model,
                purpose=TRANSCRIPT_REPAIR_PURPOSE,
                repair_purpose=TRANSCRIPT_REPAIR_PURPOSE,
                finalize=finalize_additions,
                repair=build_transcript_flow_repair_prompt,
            )
            results.append(stage.result)
            attempts += stage.attempts_used

            # Bound explicitly: the splice must use *this* iteration's flow and
            # additions, not whatever the names hold when the callable runs.
            def splice(current: Flow = flow, additions: TranscriptAdditions = stage.output) -> Flow:
                return merge_additions(current, additions)

            flow = attribute_screens(
                self._assembled(splice, result=stage.result, purpose=TRANSCRIPT_REPAIR_PURPOSE)
            )
            validate_traceability(flow, scope.allowed_segment_ids, origin=Origin.AI_GENERATED)
            coverage = audit_coverage(flow, evidence, total_segments=total_segments)

        if not coverage.ok:
            details = coverage.to_metrics()
            details["stage"] = TRANSCRIPT_REPAIR_PURPOSE
            failure = CompletenessError(
                "the reconstructed flow leaves transcript requirements unrepresented",
                details=details,
                problems=[
                    f"{verdict.evidence_id} ({verdict.category.value},"
                    f" {verdict.standing.value}): {verdict.statement}"
                    for verdict in coverage.unrepresented
                ],
            )
            # The flow is the only thing that can answer "was this requirement
            # really missing, or represented somewhere the audit would not
            # accept?". A real coverage failure left nothing behind — this raise
            # was the one path that skipped the capture — and answering that
            # question needed the previous run's unrelated capture plus a
            # database query. Keeping the artifact makes the next one readable.
            self._capture_rejected(
                scope=scope,
                run=run,
                prompt=prompt,
                purpose=TRANSCRIPT_REPAIR_PURPOSE,
                attempt=attempts,
                exc=failure,
                rejected=flow,
            )
            raise failure

        return flow, coverage, tuple(results), attempts

    @staticmethod
    def _assembled(build: Callable[[], Flow], *, result: LLMResult[Any], purpose: str) -> Flow:
        """Run an assembly step, reporting a rejection as repairable output.

        Assembling a stage's output into `Flow` re-runs the persisted
        contract's validation. When that fails it is the model's output that is
        wrong, exactly as a provider-side schema violation is, so it is
        reported in the same shape and is equally worth re-asking about.
        """
        try:
            return build()
        except ValidationError as exc:
            raise LLMError(
                "staged output did not assemble into a valid flow",
                details={
                    "provider": result.provider,
                    "model": result.model,
                    "purpose": purpose,
                    "error_type": type(exc).__name__,
                    REPAIRABLE_OUTPUT: True,
                    "output_problems": _output_problems(exc),
                },
            ) from exc

    @staticmethod
    def _record_attempt(exc: AppError, *, attempt: int, max_repairs: int, purpose: str) -> None:
        """Say which attempt failed, on the error that is about to propagate.

        Without this, a rejection on the first try and a rejection after a
        repair round look identical to a caller: `stage` names the stage, not
        the attempt, and the `ProcessingRun` and `llm_calls` rows that would
        show a `..._repair` purpose are rolled back with the failed unit of
        work. The response is then the only surviving evidence, so it has to
        carry the answer.

        Written for every propagating failure, not just a completeness one, and
        it changes nothing about what is accepted.
        """
        exc.details["failed_call_purpose"] = purpose
        exc.details["attempt"] = attempt
        exc.details["attempts_used"] = attempt + 1
        exc.details["repair_attempts_allowed"] = max_repairs
        exc.details["repair_attempted"] = attempt > 0
        # And *which kind* of failure it was, on every propagating stage failure
        # rather than only on the paths that checkpoint. The single-call document
        # path writes no chunk, so until this was here its error carried the
        # attempt counters and nothing that said whether a ceiling, a truncation
        # or a rejected answer had stopped it. See `app.flow.failures`.
        exc.details.update(
            failure_details(exc, retries_exhausted=attempt > 0 and attempt >= max_repairs)
        )

    @staticmethod
    def _is_repairable(exc: AppError) -> bool:
        """Only bad *output* is worth re-asking about.

        A traceability or completeness failure always is: both mean the model
        described the source wrongly, which is exactly what a second attempt
        can fix. An `LLMError` only when the provider marked it as an output
        problem — never an auth failure, rate limit, timeout, refusal or
        truncation.
        """
        if isinstance(exc, TraceabilityError | CompletenessError):
            return True
        if isinstance(exc, LLMError):
            return exc.details.get(REPAIRABLE_OUTPUT) is True
        return False

    def _capture_rejected(
        self,
        *,
        scope: _LoadedScope,
        run: ProcessingRun,
        prompt: FlowPrompt,
        purpose: str,
        attempt: int,
        exc: AppError,
        rejected: BaseModel | None,
    ) -> None:
        """Write the rejected artifact to the capture directory, if one is set.

        Diagnostics only, and best-effort by design: a capture explains a
        failure, so it must never replace one. Every error is swallowed and
        logged, including a directory that cannot be created or written —
        `exc` propagates untouched either way.

        Off unless `flow_debug_capture_dir` is configured. Nothing here writes
        to the session, so the rollback of a failed run is unaffected, and
        nothing reaches `error_details`.
        """
        directory = self._settings.flow_debug_capture_path
        if directory is None:
            return

        try:
            details = exc.details
            # `CompletenessError` keeps its full problem list *off* `details`,
            # because `details` is stored and capped at 50. A capture is the
            # diagnostics artifact, so it wants the whole set — and reading only
            # `details` meant the one failure where "which requirements were
            # missing?" is the entire question captured an empty list.
            # `details` first: the walkthrough path puts *structured* problems
            # there (each naming a `kind`), and those are richer than any
            # prompt-ready line. `exc.problems` is the fallback, which is what
            # `CompletenessError` carries — it keeps its full list off `details`
            # because `details` is stored and capped at 50. Reading only
            # `details` meant the one failure where "which requirements were
            # missing?" is the entire question captured an empty list.
            problems = (
                details.get("problems")
                or details.get("output_problems")
                or getattr(exc, "problems", None)
                or []
            )
            write_rejected_attempt(
                directory,
                RejectedAttempt(
                    project_id=str(scope.project.id),
                    run_id=str(run.id),
                    attempt=attempt,
                    purpose=purpose,
                    prompt_version=prompt.prompt_version,
                    segment_count=prompt.segment_count,
                    error_type=type(exc).__name__,
                    error_code=exc.code,
                    error_message=exc.message,
                    problems=_capture_problems(problems),
                    provider=_as_str(details.get("provider")),
                    model=_as_str(details.get("model")),
                    diagnostic=sanitized_diagnostic(exc),
                    raw_output=getattr(exc, "raw_output", None),
                    rejected_flow=(
                        rejected.model_dump(mode="json") if rejected is not None else None
                    ),
                ),
            )
        except Exception:
            logger.warning(
                "could not capture the rejected flow output for run %s attempt %s",
                run.id,
                attempt,
                exc_info=True,
            )

    @staticmethod
    def _previous_flow_json(rejected: BaseModel | None, exc: AppError) -> str | None:
        """The rejected artifact, so the problem paths resolve to something visible.

        Two failure shapes reach here, and only one of them produces a `Flow`.
        A traceability failure parsed cleanly, so the model is available and is
        re-serialized through the contract. A schema failure was rejected
        *inside* the provider, before any `Flow` existed — for that case the
        provider hands over the text it could not validate (`LLMError.
        raw_output`), which is the only record of what the model actually
        wrote. Without it a repair prompt lists problems against output the
        model cannot see, and "change nothing else" has nothing to refer to.

        Raw text is re-indented when it parses as JSON and passed through
        untouched when it does not — the invalid-JSON case, where the
        malformed text is precisely what needs correcting. Its size is already
        bounded by the provider's `max_output_tokens`, so no cap is applied
        here.

        Returns None when neither is available, which keeps the prompt's
        "previous attempt produced nothing usable" path intact.
        """
        if rejected is not None:
            return json.dumps(rejected.model_dump(mode="json"), indent=2)

        # `getattr`: only `LLMError` carries this, and a `TraceabilityError`
        # always arrives with a parsed flow above.
        raw = getattr(exc, "raw_output", None)
        if not isinstance(raw, str) or not raw.strip():
            return None
        try:
            return json.dumps(json.loads(raw), indent=2)
        except ValueError:
            return raw

    @staticmethod
    def _problem_lines(exc: AppError) -> list[str]:
        """Structured problems from the validator, never a scraped traceback.

        Falls back to the error's own controlled message (e.g. "provider
        returned no structured output") when neither structured list is
        present. Raw exception text never reaches the prompt.

        A `CompletenessError` carries its own complete list, because
        `details["problems"]` is a 50-item sample kept for storage and a repair
        round that is told about 50 of 140 can fix at most 50.
        """
        complete = getattr(exc, "problems", None)
        if isinstance(complete, list) and complete:
            return complete

        problems = exc.details.get("problems")
        if isinstance(problems, list) and problems:
            return [
                f"{item.get('path')}: {item.get('kind')} — {item.get('detail')}"
                for item in problems
                if isinstance(item, dict)
            ]

        output_problems = exc.details.get("output_problems")
        if isinstance(output_problems, list) and output_problems:
            return [
                f"{item.get('path')}: {item.get('type')} — {item.get('message')}"
                for item in output_problems
                if isinstance(item, dict)
            ]

        return [exc.message]

    def _call_provider(
        self,
        session: Session,
        *,
        scope: _LoadedScope,
        run: ProcessingRun,
        prompt: FlowPrompt,
        schema: type[BaseModel],
        purpose: str,
        attempt: int,
    ) -> LLMResult[Any]:
        """One provider call, budget-checked, then audited whether it succeeds.

        `schema` is what the stage asked for — `Flow` on the single-pass path,
        a `FlowDraft` or a generated navigation model on the staged one. The
        seam is unchanged: the provider still owns schema-constrained decoding
        and still returns a validated instance.

        **The budget is checked first and can refuse the call.** `reserve`
        raises `BudgetExceededError` before the provider is touched, so a run
        that has spent its ceiling stops instead of overspending it. The
        reservation is then reconciled with the call's real usage — including a
        failed call's, because a response that arrived and was rejected was
        still generated and still billed.
        """
        limits = self._limits_for(purpose)
        self._budget.reserve(purpose=purpose, max_output_tokens=limits.max_output_tokens)
        self._pace(
            purpose,
            estimated_input_tokens=estimate_text_tokens(
                prompt.system + prompt.user,
                chars_per_token=self._settings.llm_estimated_chars_per_token,
            ),
        )

        try:
            result = self.provider.generate_structured(
                schema=schema,
                prompt=prompt.user,
                system=prompt.system,
                purpose=purpose,
                max_output_tokens=limits.max_output_tokens,
                thinking_level=limits.thinking_level,
            )
        except LLMError as exc:
            self._reconcile_failed_spend(exc, reserved=limits.max_output_tokens)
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
            raise

        self._budget.record(
            reserved=limits.max_output_tokens,
            input_tokens=result.usage.input_tokens,
            output_tokens=result.usage.output_tokens,
            thinking_tokens=int(result.response_metadata.get("thoughts_token_count") or 0),
        )
        # Recorded before validation: the call itself did complete.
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
        return result

    def _pending_screen_prompts(
        self,
        *,
        context: FlowPromptContext,
        batches: "Sequence[DocumentBatch]",
        by_id: dict[str, SourceSegmentSchema],
        reusable: dict[tuple[int, str], Any],
    ) -> tuple[FlowPrompt, ...]:
        """The screen-batch prompts this run will actually send.

        Reusable batches are deliberately left out: they will not be asked, so
        pricing them would refuse a resumption that is affordable *because* the
        earlier work survived - which would make checkpointing worthless for
        budget purposes.
        """
        pending: list[FlowPrompt] = []
        for batch in batches:
            batch_segments = [by_id[key] for key in batch.segment_ids if key in by_id]
            fingerprint = fingerprint_inputs(batch_segments)
            checkpoint = reusable.get((batch.index, fingerprint))
            if checkpoint is not None and checkpoint.reusable_for(
                fingerprint=fingerprint,
                prompt_version=DOCUMENT_STAGE1_PROMPT_VERSION,
            ):
                continue
            pending.append(
                build_document_screens_prompt(
                    context, batch_segments, max_segments=self.max_segments
                )
            )
        return tuple(pending)

    def _preflight_document_plan(
        self,
        run: ProcessingRun,
        *,
        screen_prompts: "Sequence[FlowPrompt]",
        segments: "Sequence[SourceSegmentSchema]",
    ) -> None:
        """Price every screen call still to ask, plus the navigation call after.

        Input is estimated by measuring the **real prompts** with the same
        estimator the reservation uses, so each screen call is priced at exactly
        the figure admission will compute rather than at a guess. The navigation
        call cannot be built yet - its prompt needs the draft - so its input is
        estimated from the segment catalogue it will certainly carry. That
        understates it, but input is the small term: the one recorded batch spent
        0.49 of 3.78 on input and 3.29 on output, and the output side is priced
        at its exact ceiling here.

        Shared by both document paths, because the failure is the same shape at
        both sizes: affording the first call and being refused a later one leaves
        a half-built flow either way.
        """
        if not self._settings.llm_preflight_enabled:
            return
        chars_per_token = self._settings.llm_estimated_chars_per_token
        screen_limits = self._limits_for(DOCUMENT_STAGE1_PURPOSE)
        planned: list[PlannedCall] = [
            PlannedCall(
                purpose=DOCUMENT_STAGE1_PURPOSE,
                estimated_input_tokens=estimate_text_tokens(
                    prompt.system + prompt.user, chars_per_token=chars_per_token
                ),
                max_output_tokens=screen_limits.max_output_tokens,
            )
            for prompt in screen_prompts
        ]
        navigation_limits = self._limits_for(DOCUMENT_STAGE2_PURPOSE)
        planned.append(
            PlannedCall(
                purpose=DOCUMENT_STAGE2_PURPOSE,
                estimated_input_tokens=estimate_text_tokens(
                    "".join(segment.text or "" for segment in segments),
                    chars_per_token=chars_per_token,
                ),
                max_output_tokens=navigation_limits.max_output_tokens,
            )
        )
        self._preflight(planned, purpose=DOCUMENT_STAGE1_PURPOSE, run=run)

    def _source_coverage(self, scope: _LoadedScope, flow: Any) -> dict[str, Any] | None:
        """Account for every segment against the flow this run produced.

        Returned with the response and recorded on the run, so a reviewer sees
        what happened to the source *before* deciding whether to approve - which
        is the only point at which an omission is cheap to fix.

        **Advisory, never a gate.** A flow that leaves a requirement uncited is
        still persisted and still returned; what changes is that the omission is
        stated instead of hidden behind a claim-coverage percentage of 100%.
        Failing a run because a page footer went uncited would be the error this
        exists to prevent.

        Best-effort: a reporting failure must not fail a reconstruction that has
        already succeeded.
        """
        try:
            report = audit_source_coverage(scope.segment_payloads, flow)
        except Exception:  # pragma: no cover - reporting must never fail a run
            logger.warning("could not audit source coverage", exc_info=True)
            return None
        return report.to_dict(include_segments=False)

    def _budget_report(self, scope: _LoadedScope, *, envelope: Any) -> dict[str, Any] | None:
        """What this run cost and what is safely left, for the response.

        The checkpoint a caller needs before deciding whether to take the next
        paid step. Read-only and best-effort: a reporting failure must never
        fail a reconstruction that has already succeeded and been persisted.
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

    def _record_run_spend(self, run: ProcessingRun, context: Any) -> None:
        """Write this run's own money figure onto the run, win or lose.

        `RunBudget.to_metrics` already records the run's calls and tokens; this
        adds what the run's *money* ceiling saw, which is the level that did not
        previously exist. Best-effort: a reporting failure must never turn a
        completed reconstruction into an error.
        """
        envelope = getattr(context, "run", None)
        if envelope is None:
            return
        try:
            run.input_summary = {
                **(run.input_summary or {}),
                "run_cost_budget": envelope.to_metrics(),
            }
        except Exception:  # pragma: no cover - reporting must never fail a run
            logger.warning("could not record this run's spend", exc_info=True)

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

    def _preflight(
        self,
        planned: "Sequence[PlannedCall]",
        *,
        purpose: str,
        run: ProcessingRun,
    ) -> None:
        """Price a whole plan before its first call, and refuse it if it will not fit.

        **The failure this exists to prevent.** A six-batch document
        reconstruction paid for batch 1, was refused at batch 2 for 5.22 against
        3.80 remaining, and left a half-built flow with no budget to finish it.
        Call-by-call admission cannot prevent that - by construction it only ever
        knows about the call in front of it - so the whole plan is priced at its
        ceilings here, before anything is spent.

        Recorded on the run either way, because "this plan was estimated at X and
        the budget had Y" is the number an operator needs whether or not it was
        allowed to proceed. Best-effort on the reporting, never on the refusal.
        """
        try:
            estimate = self.ledger.check_plan(planned, purpose=purpose)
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

    def _project_budget_metrics(self) -> dict[str, Any]:
        """The project-wide ledger's totals, for this run's audit record.

        Best-effort and read-only: a reporting query must not fail a
        reconstruction that has already succeeded. Returns a disabled marker when
        no project ceiling is configured, so a run never *looks* guarded when it
        is not. The enforcing happens at the provider seam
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

    def _pace(self, purpose: str, *, estimated_input_tokens: int = 0) -> None:
        """Wait, if needed, so transcript calls do not burst past a rate limit.

        A 150-segment conversation is six extraction calls, up to six second
        looks, then synthesis, navigation and possibly a coverage repair. Each
        request is small — the chunker bounds it — but issued back-to-back they
        arrive as one burst, and a per-minute provider quota answers a burst
        with 429 RESOURCE_EXHAUSTED. That is not a size failure and cannot be
        fixed by making the requests smaller; smaller requests mean *more* of
        them. So the calls are spread instead.

        Only the shortfall is waited. A generation that already took longer than
        the interval — the normal case with thinking enabled — waits not at all,
        so this is close to free whenever the provider is the slow part.

        Transcript purposes only, identified by the transcript limits map, so
        the walkthrough path is untouched: one call per screen is its design and
        it is not rate-paced. The capture path's own ceiling lives in a separate
        map for exactly this reason — it must not make a walkthrough call look
        like a transcript one here.

        Deliberately *not* a retry. `llm_max_retries` stays at 0 and a 429 still
        fails the run; this reduces how often one is provoked, and does not
        quietly re-ask when it happens.
        """
        if purpose not in self._call_limits:
            return

        interval = self._settings.transcript_min_call_interval_seconds
        if interval > 0 and self._last_call_monotonic is not None:
            waited = time.monotonic() - self._last_call_monotonic
            if waited < interval:
                time.sleep(interval - waited)

        self._pace_input_tokens(estimated_input_tokens)
        self._last_call_monotonic = time.monotonic()

    def _pace_input_tokens(self, estimated: int) -> None:
        """Hold a transcript call back when the recent minute is token-heavy.

        The dimension request pacing cannot see. A 429 arrived on a call whose
        preceding 60 seconds held **one** request — the lowest rate of the whole
        run — issued two seconds after a 26,131-token synthesis returned. Spacing
        requests does nothing about that; spacing *tokens* does.

        A rolling 60-second window of estimated input tokens, and the call waits
        only until enough of the window has aged out to admit it. The estimate is
        the project's own deliberately-high characters-over-divisor figure, so it
        over-counts rather than under.

        Not a quota check. `transcript_max_input_tokens_per_minute` is a margin
        below what this pipeline has been measured producing, documented as such
        in `app.config`, and 0 disables it. A single request larger than the
        whole ceiling is issued alone rather than deadlocking, because refusing
        it would be worse and shrinking it is the caller's job — which is what
        `navigation_evidence` does for the request that met the 429.

        Transcript-only: the caller has already checked the purpose.
        """
        ceiling = self._settings.transcript_max_input_tokens_per_minute
        if ceiling <= 0 or estimated <= 0:
            return

        # Bounded by construction, never an open loop: each iteration
        # either admits the call or sleeps past the oldest entry's expiry, which
        # evicts at least one entry, so one pass per entry is always enough.
        for _ in range(len(self._input_token_window) + 1):
            now = time.monotonic()
            while self._input_token_window and (
                now - self._input_token_window[0][0] >= _TOKEN_WINDOW_SECONDS
            ):
                self._input_token_window.popleft()
            used = sum(tokens for _, tokens in self._input_token_window)
            if not self._input_token_window or used + estimated <= ceiling:
                break
            # Wait for the oldest entry to leave the window, then re-measure:
            # one eviction may be enough, and may not be.
            wait = _TOKEN_WINDOW_SECONDS - (now - self._input_token_window[0][0])
            if wait <= 0:
                break
            time.sleep(wait)

        self._input_token_window.append((time.monotonic(), estimated))

    def _repairs_allowed(self, purpose: str) -> int:
        """How many re-asks this purpose may make.

        A purpose with its own figure uses it; everything else uses
        `flow_repair_attempts`, which is this deployment's global default and is
        0 - so no existing stage's behaviour changes.
        """
        configured = self._limits_for(purpose).repair_attempts
        if configured is not None:
            return max(configured, 0)
        return self._settings.flow_repair_attempts

    def _limits_for(self, purpose: str) -> _CallLimits:
        """The ceiling and thinking level for one purpose.

        Transcript purposes have their own, and so does staged stage 1 —
        the one capture call that was observed truncating. Everything else, the
        rest of the walkthrough path included, falls back to the configured
        global ceiling and no thinking configuration, which is its existing
        behaviour.
        """
        configured = (
            self._call_limits.get(purpose)
            or self._capture_call_limits.get(purpose)
            or self._document_call_limits.get(purpose)
        )
        return configured or _CallLimits(self._settings.llm_max_output_tokens, None)

    def _reconcile_failed_spend(self, exc: LLMError, *, reserved: int) -> None:
        """Charge the budget for a failed call that the provider still billed.

        A truncation or a schema rejection means output *was* generated. The
        provider puts the counts in `details["usage"]`; when they are absent —
        an auth failure, a timeout, a refused request — the reservation is
        deliberately left standing rather than released, which is the
        conservative reading of an unknown outcome.
        """
        usage = exc.details.get("usage")
        if not isinstance(usage, dict):
            return
        thinking = exc.details.get("thoughts_token_count")
        self._budget.record(
            reserved=reserved,
            input_tokens=int(usage.get("input_tokens") or 0),
            output_tokens=int(usage.get("output_tokens") or 0),
            thinking_tokens=int(thinking or 0),
        )

    @staticmethod
    def _validated_output(
        result: LLMResult[Any], expected: type[_StageOutput], *, purpose: str
    ) -> _StageOutput:
        """The provider's contract says `parsed` is already a validated model.

        Re-checked here because the seam admits any provider, and persisting a
        non-`Flow` object would corrupt `flow_versions.artifact`. Marked
        repairable: it is the model's output that is wrong, not the transport.

        The message still names `Flow` for a `Flow`, so the single-pass path's
        error is unchanged; a staged stage names what it asked for.
        """
        parsed = result.parsed
        if not isinstance(parsed, expected):
            raise LLMError(
                f"provider returned output that is not a {expected.__name__}",
                details={
                    "provider": result.provider,
                    "model": result.model,
                    "purpose": purpose,
                    REPAIRABLE_OUTPUT: True,
                },
            )
        # **Stage provenance is recorded here because every stage comes through
        # here.** `purpose` already *is* the stage name, and fourteen call sites
        # pass it — so stamping once at this seam attributes extraction, the
        # second look, synthesis, navigation, representation, repair, both
        # document passes and all three capture stages without any of them
        # having to remember to. A per-stage call would be the kind of thing
        # that is correct on the day it is written and missing from the next
        # stage somebody adds.
        #
        # Appended, never overwritten, so a reference that genuinely passed
        # through several stages keeps the order it did. Re-validated through
        # the same contract afterwards, so a stamped payload is held to exactly
        # the standard the unstamped one was.
        stamped = stamp_stage(parsed.model_dump(mode="json"), purpose)
        return expected.model_validate(stamped)

    # --- loading ----------------------------------------------------------------

    def _load_scope(
        self,
        session: Session,
        *,
        project_id: uuid.UUID,
        document_ids: Sequence[uuid.UUID] | None,
    ) -> _LoadedScope:
        project = session.get(Project, project_id)
        if project is None:
            raise ValueError(f"project {project_id} does not exist")

        query = sa.select(Document).where(Document.project_id == project_id)
        if document_ids is not None:
            query = query.where(Document.id.in_(list(document_ids)))
        documents = list(
            session.execute(query.order_by(Document.created_at, Document.id)).scalars()
        )

        if document_ids is not None:
            missing = set(document_ids) - {document.id for document in documents}
            if missing:
                raise ValueError(
                    f"documents {sorted(str(m) for m in missing)} do not belong to "
                    f"project {project_id}"
                )

        return _LoadedScope(
            project=project,
            documents=documents,
            segments=self._load_segments(session, documents),
        )

    @staticmethod
    def _load_segments(session: Session, documents: Sequence[Document]) -> list[SourceSegment]:
        """Segments in deterministic reading order.

        Ordered by the document's ingestion time, then its id to break ties,
        then the segment's position within that document — so the same project
        always produces the same catalogue.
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

    # --- prompt ---------------------------------------------------------------------

    @staticmethod
    def _context(scope: _LoadedScope) -> FlowPromptContext:
        """The application and testing scope, shared by every prompt builder."""
        project = scope.project
        website = project.website
        return FlowPromptContext(
            project_name=project.name,
            project_description=project.description,
            website_name=website.name if website is not None else None,
            website_base_url=website.base_url if website is not None else None,
        )

    def _build_prompt(self, scope: _LoadedScope) -> FlowPrompt:
        # `build_flow_prompt` raises AppError on an empty or over-budget
        # catalogue, and re-applies its own canonical ordering.
        return build_flow_prompt(
            self._context(scope),
            [segment_payload(row) for row in scope.segments],
            max_segments=self.max_segments,
        )

    # --- persistence -----------------------------------------------------------------

    def _uses_staged_generation(self, scope: "_LoadedScope") -> bool:
        """Whether this run will reconstruct in stages.

        The strategy is decided once and read twice: by the dispatch in
        `reconstruct`, and by `_start_run`/`_prompt_versions`, which describe
        the run in `processing_runs.input_summary`. Reading the setting alone
        in the second place would label a prose run "staged" while it made one
        single-pass call, which is the audit lying about what happened.

        Observed screens are the condition, not `SourceEvidence.is_empty`: see
        the dispatch for why those are different questions.
        """
        return bool(self._settings.flow_staged_generation and scope.evidence.screens)

    def _reconstructs_a_document(self, scope: "_LoadedScope") -> bool:
        """Whether this run takes the document path.

        The complement of the three branches that come first in `reconstruct`:
        a transcript, a mixed project, and a capture. What is left records no
        browser observation at all - a PDF, a specification, a pasted
        requirement - and that absence is the selector, read from the
        project's own segments rather than from a filename or a MIME type.

        Deliberately expressed as "no observed screens", the same fact
        `_uses_staged_generation` turns on, so the two can never both be true
        and a capture can never fall through to here.

        **Gated on `flow_staged_generation`, like the capture path.** That
        setting means "reconstruct in two calls instead of one, because a
        single unrestricted response cannot constrain its own navigation
        references" - which is exactly the choice being made here, for exactly
        that reason. Turning it off returns *both* input kinds to the
        single-call path, which stays supported and unchanged.
        """
        if scope.is_transcript or self._mixed_transcript_enabled(scope):
            return False
        if not self._settings.flow_staged_generation:
            return False
        return not scope.evidence.screens

    def _prompt_versions(self, scope: _LoadedScope) -> dict[str, int]:
        """Prompt versions this run will actually use, keyed by `llm_calls.purpose`.

        The key names the namespace, which a bare integer cannot: single-pass
        and the stages version independently, and all currently sit at low
        numbers that would otherwise be indistinguishable. Keying by purpose
        also joins straight onto the per-call audit rows.

        Stage 1b appears only when the source records an interaction, because
        that is exactly when it runs. A prose project reconstructs in one
        single-pass call and is recorded under `PURPOSE` alone, so no run is
        credited with a prompt it never rendered.
        """
        if self._reconstructs_a_document(scope):
            return {
                DOCUMENT_STAGE1_PURPOSE: DOCUMENT_STAGE1_PROMPT_VERSION,
                DOCUMENT_STAGE2_PURPOSE: STAGE2_PROMPT_VERSION,
            }
        if not self._uses_staged_generation(scope):
            return {PURPOSE: PROMPT_VERSION}

        versions = {
            STAGE1_PURPOSE: STAGE1_PROMPT_VERSION,
            STAGE2_PURPOSE: STAGE2_PROMPT_VERSION,
        }
        if scope.evidence.interactions:
            versions[STAGE1B_PURPOSE] = STAGE1B_PROMPT_VERSION
        return versions

    def _start_run(self, session: Session, scope: _LoadedScope) -> ProcessingRun:
        staged = self._uses_staged_generation(scope)
        document = self._reconstructs_a_document(scope)
        summary: dict[str, Any] = {
            "document_ids": [str(document.id) for document in scope.documents],
            "document_count": len(scope.documents),
            "segment_count": len(scope.segments),
            "max_repair_attempts": self._settings.flow_repair_attempts,
            "generation": (
                "staged" if staged else "document_two_pass" if document else "single_pass"
            ),
            "prompt_versions": self._prompt_versions(scope),
        }
        if not staged and not document:
            # Kept for readers that predate `prompt_versions`. A staged run
            # omits it rather than reporting a single-pass version it never
            # used — `prompt_versions` is the truthful record for both paths.
            summary["prompt_version"] = PROMPT_VERSION

        run = ProcessingRun(
            project_id=scope.project.id,
            status=ProcessingRunStatus.RUNNING,
            started_at=datetime.now(UTC),
            input_summary=summary,
        )
        run.documents = list(scope.documents)
        session.add(run)
        session.flush()
        return run

    def _record_llm_call(
        self,
        session: Session,
        *,
        scope: _LoadedScope,
        run: ProcessingRun,
        prompt: FlowPrompt,
        result: LLMResult[Flow] | None,
        purpose: str,
        attempt: int,
        limits: _CallLimits | None = None,
    ) -> LLMCall:
        """Audit a provider call that returned.

        Deliberately records shape, not content: no prompt text, no generated
        output, no credentials. Counters the `llm_calls` table has no column
        for (cache tokens, stop reason) go into `response_metadata`.
        """

        chosen = dict(result.request_metadata)
        if limits is not None:
            chosen = {
                "max_output_tokens": limits.max_output_tokens,
                "thinking_level": limits.thinking_level,
                **chosen,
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
                "attempt": attempt,
                # Endpoint, auth mode, project, location, ceiling and thinking
                # level, as the provider actually sent them. No prompt, no key.
                # The limits this service chose are the fallback, so the ceiling
                # is recorded even for a provider that echoes nothing back.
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
        self._record_telemetry(
            scope=scope,
            run=run,
            purpose=purpose,
            attempt=attempt,
            status=LLMCallStatus.SUCCEEDED.value,
            prompt=prompt,
            request=chosen,
            provider=result.provider,
            model=result.model,
            input_tokens=result.usage.input_tokens,
            output_tokens=result.usage.output_tokens,
            thinking_tokens=result.response_metadata.get("thoughts_token_count"),
            latency_ms=result.latency_ms,
            stop_reason=result.stop_reason,
        )
        return call

    def _record_failed_call(
        self,
        session: Session,
        *,
        scope: _LoadedScope,
        run: ProcessingRun,
        prompt: FlowPrompt,
        purpose: str,
        attempt: int,
        exc: LLMError,
        limits: _CallLimits | None = None,
    ) -> LLMCall:
        """Audit a provider call that raised.

        The row records what the call *cost*, not only that it failed: a
        truncation or a schema rejection means output was generated and billed,
        and the provider reports those counts in `details["usage"]`. Without
        them the single most expensive outcome in the system — a `MAX_TOKENS`
        failure at a full ceiling — recorded zero tokens.

        It also records the request facts an operator needs to act on the
        failure: endpoint, auth mode, project, location, model, the ceiling and
        the thinking level. A truncation is a limits problem, and the limits
        were previously nowhere in the record.

        This row survives only if the reconstruction later succeeds; a run that
        fails outright is rolled back by the caller along with everything else,
        which is why `_record_telemetry` also writes the same facts outside the
        transaction. `exc.message` is the provider's own controlled string —
        never a traceback, a prompt or a credential.
        """
        # The provider's own description of the request it made. Falls back to
        # the limits this service chose, so the ceiling is recorded even when the
        # call failed before the provider could report anything.
        request = exc.details.get("request")
        if not isinstance(request, dict):
            request = {}
        if limits is not None:
            request = {
                "max_output_tokens": limits.max_output_tokens,
                "thinking_level": limits.thinking_level,
                **request,
            }
        usage = exc.details.get("usage")
        usage = usage if isinstance(usage, dict) else {}
        thinking = exc.details.get("thoughts_token_count")

        call = LLMCall(
            project_id=scope.project.id,
            processing_run_id=run.id,
            provider=str(exc.details.get("provider") or "unknown"),
            model=str(exc.details.get("model") or self._configured_model),
            purpose=purpose,
            status=LLMCallStatus.FAILED,
            request_metadata={
                "prompt_version": prompt.prompt_version,
                "segment_count": prompt.segment_count,
                "attempt": attempt,
                **request,
            },
            response_metadata={
                "repairable": self._is_repairable(exc),
                "stop_reason": exc.details.get("stop_reason"),
                "usage": usage,
                "thoughts_token_count": thinking,
            },
            input_tokens=usage.get("input_tokens"),
            output_tokens=usage.get("output_tokens"),
            error_type=str(exc.details.get("error_type") or type(exc).__name__),
            error_message=exc.message,
        )
        session.add(call)
        session.flush()
        self._record_telemetry(
            scope=scope,
            run=run,
            purpose=purpose,
            attempt=attempt,
            status=LLMCallStatus.FAILED.value,
            prompt=prompt,
            request=request,
            provider=exc.details.get("provider"),
            model=exc.details.get("model"),
            input_tokens=usage.get("input_tokens"),
            output_tokens=usage.get("output_tokens"),
            thinking_tokens=thinking,
            stop_reason=exc.details.get("stop_reason"),
            error_type=str(exc.details.get("error_type") or type(exc).__name__),
            error_code=exc.code,
        )
        return call

    @property
    def _configured_model(self) -> str:
        """The model name for the *configured* provider, for a failure's fallback.

        A failure that never reached the provider has no model to report. Naming
        the Anthropic setting in that case logged a Gemini failure under
        `claude-opus-5`, so the configured provider decides.
        """
        provider = self._settings.llm_provider
        if provider == "gemini":
            return self._settings.gemini_model_flow
        if provider == "openrouter":
            return self._settings.openrouter_model_flow or "unknown"
        return self._settings.llm_model_flow

    def _record_telemetry(
        self,
        *,
        scope: _LoadedScope,
        run: ProcessingRun,
        purpose: str,
        attempt: int,
        status: str,
        prompt: FlowPrompt,
        request: dict[str, Any],
        provider: Any = None,
        model: Any = None,
        input_tokens: Any = None,
        output_tokens: Any = None,
        thinking_tokens: Any = None,
        latency_ms: int | None = None,
        stop_reason: Any = None,
        error_type: str | None = None,
        error_code: str | None = None,
    ) -> None:
        """Append one call to the run's durable telemetry file, best-effort.

        Outside the transaction on purpose: `llm_calls` rows are rolled back
        with a failed run, so the calls that cost the most used to leave no
        trace at all. A failure here is logged and swallowed — telemetry must
        never replace the operation it was measuring.

        Carries no prompt text and no credential; see `app.flow.telemetry`.
        """
        directory = self._settings.flow_telemetry_dir
        if not directory:
            return

        def _int(value: Any) -> int | None:
            return value if isinstance(value, int) and not isinstance(value, bool) else None

        def _str(value: Any) -> str | None:
            return value if isinstance(value, str) else None

        try:
            append_call_telemetry(
                directory,
                CallTelemetry(
                    run_id=str(run.id),
                    project_id=str(scope.project.id),
                    purpose=purpose,
                    attempt=attempt,
                    status=status,
                    provider=_str(provider),
                    model=_str(model),
                    endpoint=_str(request.get("endpoint")),
                    auth=_str(request.get("auth")),
                    project=_str(request.get("project")),
                    location=_str(request.get("location")),
                    max_output_tokens=_int(request.get("max_output_tokens")),
                    thinking_level=_str(request.get("thinking_level")),
                    response_schema=_str(request.get("response_schema")),
                    response_schema_fingerprint=_str(request.get("response_schema_fingerprint")),
                    prompt_version=prompt.prompt_version,
                    segment_count=prompt.segment_count,
                    input_tokens=_int(input_tokens),
                    output_tokens=_int(output_tokens),
                    thinking_tokens=_int(thinking_tokens),
                    latency_ms=latency_ms,
                    stop_reason=_str(stop_reason),
                    error_type=error_type,
                    error_code=error_code,
                    calls_made=self._budget.calls_made,
                    run_output_tokens=self._budget.to_metrics()["output_tokens"],
                    run_estimated_cost=self._budget.estimated_cost,
                ),
            )
        except OSError:
            logger.warning("could not write call telemetry for run %s", run.id, exc_info=True)

    def _persist_version(
        self,
        session: Session,
        *,
        scope: _LoadedScope,
        flow: Flow,
        created_by: str | None,
        result: LLMResult[Flow],
    ) -> FlowVersion:
        """Write the generated flow as the next version.

        Numbering, lineage and `is_current` promotion live in
        `app.flow.versioning`, so M4's review service appends a human-edited
        version through the same code rather than a copy of it.
        """
        return append_version(
            session,
            project_id=scope.project.id,
            flow=flow,
            origin=ArtifactOrigin.AI_GENERATED,
            created_by=ai_author(created_by, result.model if result else "reused"),
        )

    @staticmethod
    def _finish_run(
        session: Session,
        *,
        run: ProcessingRun,
        version: FlowVersion,
        scope: _LoadedScope,
        attempt: _Attempt,
    ) -> None:
        run.status = ProcessingRunStatus.SUCCEEDED
        run.flow_version_id = version.id
        run.completed_at = datetime.now(UTC)
        # Rebound so the JSONB column is marked dirty.
        run.input_summary = {**run.input_summary, "provider_calls": attempt.attempts_used}
        scope.project.status = ProjectStatus.FLOW_REVIEW

    @staticmethod
    def _summary(version: FlowVersion, flow: Flow) -> FlowVersionSummary:
        return version_summary(version, flow)


def _as_str(value: Any) -> str | None:
    """A detail field as a string, or None when it is absent or not one."""
    return value if isinstance(value, str) else None


def _output_problems(exc: ValidationError, *, limit: int = 20) -> list[dict[str, Any]]:
    """Assembly problems as location/type/message only.

    The same shape a provider reports for a schema violation, so
    `_problem_lines` renders both identically into a repair prompt. Pydantic's
    `input` field is dropped for the same reason it is dropped there: it echoes
    the model's output, which does not belong in a stored error.
    """
    return [
        {
            "path": ".".join(str(part) for part in error["loc"]),
            "type": error["type"],
            "message": error["msg"],
        }
        for error in exc.errors()[:limit]
    ]


def _reconcile_drafts(drafts: Sequence[FlowDraft], screens: Sequence[Screen]) -> FlowDraft:
    """One draft from the batches that produced it.

    Screens are concatenated, never merged: a screen belongs to exactly one
    batch, so there is no duplicate entity to resolve and no judgement about
    which of two answers to keep. Order is the batch plan's, which is the
    recorder's, so chronology survives.

    The draft-level claims are reconciled rather than taken from one batch:

    * **name, description, entry screen** describe the application, so the first
      batch that answered them wins — it is the one that saw the walkthrough
      start. A later batch naming the application differently is not a second
      application.
    * **rules and the draft's own citations** are claims a batch makes about what
      it saw, so they are unioned with duplicates removed. Dropping a batch's
      rule would lose evidence; keeping two copies would invent a second rule.
    """
    name = next((draft.name for draft in drafts if draft.name), "Reconstructed flow")
    description = next((draft.description for draft in drafts if draft.description), None)
    entry = next((draft.entry_screen_id for draft in drafts if draft.entry_screen_id), None)

    rules: list[Any] = []
    seen_rules: set[str] = set()
    for draft in drafts:
        for rule in draft.rules:
            key = rule.model_dump_json()
            if key not in seen_rules:
                seen_rules.add(key)
                rules.append(rule)

    refs: list[Any] = []
    seen_refs: set[str] = set()
    for draft in drafts:
        for reference in draft.source_refs:
            key = reference.model_dump_json()
            if key not in seen_refs:
                seen_refs.add(key)
                refs.append(reference)

    # `entry_screen_id` has to name a screen the combined draft declares, so a
    # batch-local answer that does not survive reconciliation is dropped rather
    # than carried into a dangling reference.
    declared = {screen.screen_id for screen in screens}
    return FlowDraft(
        name=name,
        description=description,
        entry_screen_id=entry if entry in declared else None,
        screens=list(screens),
        rules=rules,
        source_refs=refs,
    )
