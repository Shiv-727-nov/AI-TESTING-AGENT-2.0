"""The response envelope for resolving a source reference to its evidence.

One shape for every source type, with the source-specific coordinates kept
rather than flattened away. A transcript turn has timestamps and no page, a PDF
paragraph has a page and no timestamps, a captured screen has a route and an
observation index: forcing those into one locator field would lose what makes
each of them findable. So `EvidenceLocation` carries them all as optionals, and
`available` names the ones this segment actually has — a client can then say
"page 4" or "00:03:12" without guessing, and never has to display a fabricated
zero.

Nothing here is model-generated. `text` is the stored segment text, byte for
byte as ingestion wrote it, and every locator comes from a column or from
observation metadata the recorder produced.
"""

from __future__ import annotations

import uuid
from typing import Literal

from pydantic import Field

from app.schemas.common import ContractModel, Identifier, NonEmptyStr
from app.schemas.enums import SourceConfidence, SourceType

#: How many references one bulk resolution will accept. A reviewer opening a
#: screen asks about its own claims, which is tens of references; a request for
#: thousands is a client bug or a scrape, and either way it should be told
#: rather than served.
MAX_BULK_SEGMENTS = 200


class EvidenceLocation(ContractModel):
    """Where a segment sits in its source. Every field optional but `ordinal`.

    `ordinal` is the only coordinate every source has: the segment's position in
    its document, which ingestion always assigns. The rest exist when the source
    type provides them.
    """

    ordinal: int = Field(ge=0, description="Position within the source document.")
    page: int | None = Field(default=None, ge=1, description="1-based page, for paged documents.")
    start_time: float | None = Field(
        default=None, ge=0, description="Seconds from the start, for timed media."
    )
    end_time: float | None = Field(default=None, ge=0)
    url: str | None = Field(
        default=None,
        description=(
            "Route or page address for a captured observation, passed through "
            "`app.ingestion.walkthrough.safe_url`: the query string, path "
            "parameters and non-route fragments are removed, because a GET form "
            "puts whatever the user typed into the query."
        ),
    )
    screen_key: str | None = Field(
        default=None, description="Canonical screen identity for a capture."
    )
    observation_index: int | None = Field(
        default=None,
        ge=0,
        description="Which recorded step this segment came from, for a capture.",
    )
    observation_kind: str | None = Field(
        default=None, description="'screen', 'action' or 'navigation'."
    )
    action: str | None = Field(
        default=None,
        description="The verb a recorded action performed, e.g. 'click', 'fill'.",
    )
    target_role: str | None = Field(
        default=None,
        description=(
            "Accessibility role of the control a recorded action acted on - "
            "'button', 'textbox', 'link'. Present for an action observation, "
            "which is the one kind that names a single control."
        ),
    )
    target_name: str | None = Field(
        default=None,
        description=(
            "Accessible name of that control. Identity only: the recorder "
            "stores the control's name, never a value typed into it."
        ),
    )
    from_screen_key: str | None = Field(
        default=None,
        description="The screen a recorded navigation left, for a navigation observation.",
    )
    trigger_index: int | None = Field(
        default=None,
        ge=0,
        description="The observation index of the action that caused a navigation.",
    )
    control_count: int | None = Field(
        default=None,
        ge=0,
        description=(
            "How many controls a recorded screen observed. A count, not a list: "
            "the controls themselves are already rendered into the segment text, "
            "and a screen observation does not single one of them out."
        ),
    )
    available: list[str] = Field(
        default_factory=list,
        description=(
            "Names of the locator fields this segment actually has. A client "
            "shows exactly these and never invents the others."
        ),
    )


class ResolvedSegment(ContractModel):
    """One source segment, as stored."""

    segment_id: Identifier
    document_id: uuid.UUID
    filename: NonEmptyStr = Field(description="The uploaded source's own name.")
    source_type: SourceType
    text: str = Field(description="The stored evidence text, verbatim. Never a summary.")
    char_count: int = Field(
        ge=0,
        description=(
            "Length of `text` in characters, which is the unit "
            "`SourceRef.start_char`/`end_char` are measured in."
        ),
    )
    location: EvidenceLocation


UnresolvedReason = Literal["not_found", "forbidden", "source_unavailable"]


class UnresolvedSegment(ContractModel):
    """A reference that could not be resolved, and which kind of failure it was.

    Three distinct answers, because they call for different action:

    * `not_found` - no segment anywhere has this id. Usually a stale artifact or
      a typo in a hand-edited flow.
    * `forbidden` - the id exists but belongs to another project. Reported as a
      distinct reason so a caller is not left debugging a phantom, and
      deliberately with no further detail: no text, no filename, no project.
    * `source_unavailable` - the segment is there but its document row is gone,
      so the evidence cannot be placed in a source.
    """

    segment_id: str
    reason: UnresolvedReason
    detail: NonEmptyStr


class EvidenceResolution(ContractModel):
    """The result of resolving a batch, in the order the caller asked.

    Resolved and unresolved are separate lists rather than a list of
    either/or: a client rendering an evidence panel iterates the ones it can
    show, and reports the rest together.
    """

    resolved: list[ResolvedSegment] = Field(default_factory=list)
    unresolved: list[UnresolvedSegment] = Field(default_factory=list)

    @property
    def is_complete(self) -> bool:
        return not self.unresolved


SpanStatus = Literal["verified", "absent", "stale"]


class ResolvedReference(ContractModel):
    """One `SourceRef`, with its evidence attached and its provenance spelled out.

    The two provenance questions are answered separately, because they are
    different questions: `confidence`/`inference_reason` say how the *claim*
    relates to the evidence, and `asserted_by` says which pipeline *stages*
    touched the reference.
    """

    segment_id: Identifier
    confidence: SourceConfidence
    inference_reason: str | None = None
    asserted_by: list[str] = Field(
        default_factory=list, description="Processing stages, oldest first."
    )
    start_char: int | None = None
    end_char: int | None = None
    span_status: SpanStatus = Field(
        description=(
            "'verified' - the span fits the stored text and `excerpt` is it; "
            "'absent' - the reference is segment-level, with no span; "
            "'stale' - a span was recorded but no longer fits the stored text, "
            "so it is reported and not applied."
        )
    )
    excerpt: str | None = Field(
        default=None,
        description="The span's text, present only when `span_status` is 'verified'.",
    )
    segment: ResolvedSegment | None = Field(
        default=None, description="None when the reference could not be resolved."
    )
    unresolved: UnresolvedSegment | None = None


class EntityEvidence(ContractModel):
    """Every reference supporting one claim in a flow, resolved."""

    path: str = Field(description="JSON path from the artifact root, e.g. `screens[0]`.")
    kind: str = Field(description="Claim kind: screen, element, action, rule, navigation…")
    identity: list[str] = Field(
        default_factory=list,
        description="Stable identity of the claim, independent of its position.",
    )
    references: list[ResolvedReference] = Field(default_factory=list)
    requires_refs: bool = True

    @property
    def is_unsupported(self) -> bool:
        """A claim that must cite evidence and cites none."""
        return self.requires_refs and not self.references


class SegmentUsage(ContractModel):
    """Which claims cite one segment — the reverse of `EntityEvidence`."""

    segment_id: Identifier
    used_by: list[str] = Field(
        default_factory=list, description="Claim identities that cite this segment."
    )


class FlowEvidenceMap(ContractModel):
    """Traceability for a whole flow version, both directions."""

    version_no: int
    entities: list[EntityEvidence] = Field(default_factory=list)
    usage: list[SegmentUsage] = Field(default_factory=list)
    unresolved: list[UnresolvedSegment] = Field(default_factory=list)
    unsupported_paths: list[str] = Field(
        default_factory=list,
        description="Claims that require evidence and cite none.",
    )
