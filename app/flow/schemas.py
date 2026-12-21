"""M3 request/response envelopes for flow reconstruction.

These are **wire contracts only**. None of them is ever stored: a
`flow_versions.artifact` holds exactly the `app.schemas.Flow` dump and nothing
else, because the stored artifact is read back with `Flow.model_validate`, and
`Flow` forbids extra keys. Generation metadata therefore lives in
`processing_runs` and `llm_calls`, and these models are how it reaches the API.

The traceability types here are the *serializable* projection of the
dataclasses in `app.flow.traceability`, built with `from_report` rather than
redefined — the validator stays the single source of truth for the rules, this
module only decides how the result is transported.

Like `app.flow.prompt` and `app.flow.traceability`, this module imports no
SQLAlchemy and no vendor SDK, so closed value sets that exist only on the ORM
are mirrored here with a drift test, the way `app.schemas.enums` mirrors
`SourceType`.
"""

from datetime import datetime
from enum import StrEnum
from typing import Annotated, Any, Self
from uuid import UUID

from pydantic import Field, StringConstraints

from app.flow.traceability import ClaimKind, Origin, ProblemKind
from app.flow.traceability import SourceRefProblem as TracedProblem
from app.flow.traceability import TraceabilityReport as TracedReport
from app.llm.base import LLMUsage
from app.schemas.common import ContractModel, NonEmptyStr
from app.schemas.flow import Flow

#: Matches `flow_versions.created_by VARCHAR(255) NOT NULL`, so an over-long or
#: blank actor is rejected at the edge instead of failing the INSERT.
CreatedBy = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=255)]


class RunStatus(StrEnum):
    """Mirrors `app.models.enums.ProcessingRunStatus`.

    Importing the ORM enum would pull SQLAlchemy into this pure module; a test
    asserts the two never drift.
    """

    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


# --- requests -----------------------------------------------------------------


class ReconstructRequest(ContractModel):
    """Body of `POST /projects/{project_id}/process`."""

    document_ids: list[UUID] | None = Field(
        default=None,
        min_length=1,
        description=(
            "Documents to reconstruct from. Omit (or null) to use every document "
            "in the project. An empty list is rejected: it is indistinguishable "
            "in intent from null but would yield no segments at all."
        ),
    )
    created_by: CreatedBy | None = Field(
        default=None,
        description="Actor recorded on the resulting flow version.",
    )


# --- traceability, as transported ------------------------------------------------


class SourceRefProblem(ContractModel):
    """One traceability violation, serializable."""

    path: NonEmptyStr = Field(description="JSON path into the flow, e.g. screens[0].elements[1].")
    kind: ProblemKind
    # Deliberately a plain string, not `Identifier`: the malformed_segment_id
    # case exists precisely to report IDs that break the identifier rules, and
    # a stricter type would make the report unserializable for its own subject.
    segment_id: str | None = None
    detail: NonEmptyStr
    claim_kind: ClaimKind | None = Field(
        default=None, description="What kind of item owns the offending reference."
    )

    @classmethod
    def from_problem(cls, problem: TracedProblem) -> Self:
        return cls(
            path=problem.path,
            kind=problem.kind,
            segment_id=problem.segment_id,
            detail=problem.detail,
            claim_kind=problem.claim_kind,
        )


class TraceabilityCoverage(ContractModel):
    """How well a flow is grounded in the source available to it."""

    claim_count: int = Field(ge=0)
    claims_with_refs: int = Field(ge=0)
    claim_coverage: float = Field(ge=0.0, le=1.0)
    allowed_segment_count: int = Field(ge=0)
    cited_segment_count: int = Field(ge=0)
    segment_coverage: float = Field(ge=0.0, le=1.0)


class TraceabilityReport(ContractModel):
    """The validator's verdict, as returned by the API."""

    ok: bool
    origin: Origin
    problems: list[SourceRefProblem] = Field(default_factory=list)
    cited_segment_ids: list[str] = Field(default_factory=list)
    explicit_count: int = Field(ge=0)
    inferred_count: int = Field(ge=0)
    coverage: TraceabilityCoverage

    @classmethod
    def from_report(cls, report: TracedReport) -> Self:
        """Project the validator's dataclass report onto the wire contract."""
        return cls(
            ok=report.ok,
            origin=report.origin,
            problems=[SourceRefProblem.from_problem(p) for p in report.problems],
            cited_segment_ids=list(report.cited_segment_ids),
            explicit_count=report.explicit_count,
            inferred_count=report.inferred_count,
            coverage=TraceabilityCoverage(**report.coverage.to_dict()),
        )


# --- flow versions ----------------------------------------------------------------


class FlowVersionSummary(ContractModel):
    """One row of `flow_versions`, without the artifact itself."""

    id: UUID
    version_no: int = Field(ge=1, description="Matches the version_no >= 1 check constraint.")
    parent_version_id: UUID | None = None
    origin: Origin
    is_current: bool
    created_by: str
    created_at: datetime
    screen_count: int = Field(ge=0)
    rule_count: int = Field(ge=0)
    cited_segment_count: int = Field(ge=0)


class FlowVersionDetail(FlowVersionSummary):
    """A flow version together with its validated artifact."""

    flow: Flow


# --- reconstruction result ---------------------------------------------------------


class TokenUsage(ContractModel):
    """Token accounting for one provider call, mirroring `LLMUsage`."""

    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cache_read_input_tokens: int = Field(default=0, ge=0)
    cache_creation_input_tokens: int = Field(default=0, ge=0)

    @classmethod
    def from_usage(cls, usage: LLMUsage) -> Self:
        return cls(**usage.to_dict())


class LLMCallSummary(ContractModel):
    """What the audit log recorded about the call that produced a flow."""

    provider: str
    model: str
    tokens: TokenUsage = Field(default_factory=TokenUsage)
    latency_ms: int | None = Field(default=None, ge=0)


class ReconstructResponse(ContractModel):
    """Body of a successful `POST /projects/{project_id}/process`."""

    processing_run_id: UUID
    status: RunStatus
    flow_version: FlowVersionSummary
    traceability: TraceabilityReport
    llm: LLMCallSummary
    #: What this run cost and what is safely left, at each budget level.
    #:
    #: **The cost checkpoint between the two paid steps.** This workflow is
    #: reconstruct, review, then generate tests, and the decision in the middle
    #: is partly a money decision - so the answer travels with the step that just
    #: finished rather than requiring a second request. Additive and optional: a
    #: client written against the previous shape ignores it.
    #:
    #: Application-estimated from recorded tokens, not the provider's invoice;
    #: `cost_basis` inside says so.
    budget: dict[str, Any] | None = None
    #: What happened to every source segment: how many were cited, how many
    #: carry substantive requirements, and which of those the flow does not
    #: represent. **Four different measurements are kept apart here** - claim
    #: coverage, segment citation coverage, requirement coverage and test
    #: coverage - because a flow can cite every claim it contains and still omit
    #: a requirement, and one percentage is not a substitute for another. See
    #: `app.flow.source_coverage`.
    #:
    #: Advisory: present on a successful response, never a reason to refuse one.
    #: `GET /projects/{id}/flow/source-coverage` returns the same report, with
    #: per-segment detail, for any stored version.
    source_coverage: dict[str, Any] | None = None


def summarize_flow(flow: Flow) -> dict[str, int]:
    """The three count fields `FlowVersionSummary` needs, derived from a flow.

    Pure, so the service can fill a summary without recounting by hand. Rules
    are counted at both levels, since `Flow.rules` and `Screen.rules` are both
    business rules.
    """
    return {
        "screen_count": len(flow.screens),
        "rule_count": len(flow.rules) + sum(len(screen.rules) for screen in flow.screens),
        "cited_segment_count": len(flow.referenced_segment_ids()),
    }


# --- M4 review envelopes ---------------------------------------------------------
#
# Human review has three paths, and only the third is approval:
#
#   manual edit   -> POST /flow/versions   -> new FlowVersion(origin=human_edited)
#   regeneration  -> POST /process         -> new FlowVersion(origin=ai_generated)
#   approval      -> POST /flow/approvals  -> ApprovalRecord on one exact version
#
# Like the models above, none of these is ever stored in `flow_versions.artifact`.


class ReviewAction(StrEnum):
    """Mirrors `app.models.enums.ApprovalAction`.

    Importing the ORM enum would pull SQLAlchemy into this pure module; a test
    asserts the two never drift. `rejected` and `changes_requested` are audit
    events — `approval_records` is append-only, so neither un-approves
    anything.
    """

    APPROVED = "approved"
    REJECTED = "rejected"
    CHANGES_REQUESTED = "changes_requested"


#: Matches `approval_records.actor VARCHAR(255) NOT NULL`. Supplied in the
#: request body until authentication exists.
Actor = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=255)]


class FlowEditRequest(ContractModel):
    """Body of `POST /projects/{project_id}/flow/versions` — a manual edit.

    The whole document is submitted rather than a patch, so the edit can be
    validated as one artifact. `base_version_no` is the version the reviewer
    was editing: if it is no longer current the edit is rejected with 409
    rather than silently overwriting another reviewer's work.
    """

    flow: Flow
    base_version_no: int = Field(
        ge=1, description="The version this edit was based on. Must still be current."
    )
    created_by: CreatedBy | None = Field(
        default=None, description="Actor recorded on the resulting flow version."
    )


class FlowValidationRequest(ContractModel):
    """Body of `POST /projects/{project_id}/flow/validate` - a dry run.

    Deliberately the same two fields `FlowEditRequest` requires, minus the
    actor: validating is not an authored act, so nothing is attributed. A
    reviewer can therefore check a candidate with the body they are about to
    submit, and the verdict is the one the save would reach - the route runs
    the same `check_edit` against the same parent and the same project-owned
    segment ids.
    """

    flow: Flow
    base_version_no: int = Field(
        ge=1,
        description=(
            "The version this candidate was based on. Must still be current, "
            "for the same reason an edit must: a verdict against a superseded "
            "parent would answer the wrong question."
        ),
    )


class FlowValidationResponse(ContractModel):
    """The verdict on a candidate, with nothing written.

    **`ok: false` comes back as 200, not 422.** A dry run that finds problems
    has succeeded at its job; the request was well formed and the server did
    exactly what was asked. 422 is reserved for the *save*, where the problems
    are a refusal rather than a result. That distinction is what lets a review
    UI validate on every keystroke without treating a normal editing state as
    an error.

    `report` is the unchanged `TraceabilityReport` contract the save path's 422
    already carries, so a client parses one shape either way: each problem
    names its `kind` (the code), its `path`, the `segment_id` where there is
    one, and a human-readable `detail`.
    """

    ok: bool = Field(description="True when the candidate would be accepted by a save.")
    base_version_no: int = Field(
        ge=1, description="The version the candidate was validated against."
    )
    report: TraceabilityReport


class ApprovalRequest(ContractModel):
    """Body of `POST /projects/{project_id}/flow/approvals`.

    `version_no` is what the reviewer had on screen; approving a version that
    is no longer current is a 409, never a silent approval of the wrong
    artifact.
    """

    version_no: int = Field(ge=1, description="The exact version being acted on.")
    action: ReviewAction
    actor: Actor
    comment: str | None = None


class ApprovalRecordSummary(ContractModel):
    """One row of `approval_records`, as returned by the API."""

    id: UUID
    artifact_version_id: UUID
    action: ReviewAction
    actor: str
    comment: str | None = None
    created_at: datetime
    #: `approval_records` stores only the version's UUID; the service fills
    #: this in from the flow version it already resolved.
    version_no: int | None = Field(default=None, ge=1)


class ApprovalResponse(ContractModel):
    """Body of a successful `POST /projects/{project_id}/flow/approvals`."""

    approval: ApprovalRecordSummary
    flow_version: FlowVersionSummary


class ApprovedFlowDetail(FlowVersionDetail):
    """The approved flow, with the approval that pinned it.

    What M5 consumes. Distinct from the *current* version, which may have moved
    on through further edits or regeneration.
    """

    approval: ApprovalRecordSummary
