"""Reading source evidence back out of the canonical store.

**One catalogue, not two.** Everything here reads `source_segments` joined to
`documents`, which is the row ingestion wrote and the row every `segment_id` in
every artifact refers to. No second index, no cache, no derived evidence table:
a copy would be a second answer to "what does this segment say", and the point
of the exercise is that there is exactly one.

**Scoped by join, not by filter afterwards.** The project restriction is part of
the query (`documents.project_id = :project`), so a segment belonging to another
project is never loaded, let alone returned. Knowing an id is not access.

**One query per batch.** A reviewer opening a screen asks about every reference
on it at once; resolving those one at a time would be a query per citation.

**Nothing is invented.** `text` is the stored text. A page number, a timestamp,
a route: present when the column or the recorder's metadata has it, absent
otherwise, and `EvidenceLocation.available` says which. A URL goes through
`safe_url` first, because a GET form puts whatever was typed into the query
string.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterable, Sequence

import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.evidence.spans import validate_span
from app.ingestion.walkthrough import safe_url
from app.models.document import Document
from app.models.document import SourceSegment as SourceSegmentRow
from app.schemas.enums import SourceType
from app.schemas.evidence import (
    EntityEvidence,
    EvidenceLocation,
    EvidenceResolution,
    FlowEvidenceMap,
    ResolvedReference,
    ResolvedSegment,
    SegmentUsage,
    UnresolvedSegment,
)
from app.schemas.source import SourceRef

__all__ = ["SourceEvidenceResolver"]

#: Observation metadata keys a capture's locator is built from. An explicit
#: allowlist rather than passing the metadata through: that dictionary is the
#: recorder's own record and may grow, and a locator is not the place to
#: discover new fields. Everything here is identity or position - never a value
#: the user typed.
#:
#: **Control identity was already recorded; it simply was not exposed.** An
#: action observation persists `target_role` and `target_name`, which is what
#: answers "which control is this element-level claim about", and a navigation
#: observation persists `from_screen_key` and `trigger_index`. Reading them here
#: needed no change to the recorder, the capture prompts, the selectors or the
#: evidence contract - only this list and the envelope that mirrors it.
#:
#: A *screen* observation is the honest limit: it records `controls` as a list of
#: role/name pairs and does not single one out, so only `control_count` is
#: surfaced for it. Picking one of several would be a guess, and the controls
#: themselves are already in the segment text.
_CAPTURE_KEYS = (
    "url",
    "screen_key",
    "observation_index",
    "observation_kind",
    "action",
    "target_role",
    "target_name",
    "from_screen_key",
    "trigger_index",
    "control_count",
)


class SourceEvidenceResolver:
    """Resolves segment ids and source references within one project."""

    def resolve(
        self,
        session: Session,
        *,
        project_id: uuid.UUID,
        segment_ids: Sequence[str],
    ) -> EvidenceResolution:
        """Resolve `segment_ids` within `project_id`, preserving their order.

        Duplicates in the request collapse to one lookup but are returned once
        per distinct id: a caller asking twice for the same segment gets one
        record, which is what an evidence panel wants.

        Every id that cannot be resolved appears in `unresolved` with the reason,
        so a batch is never silently short.
        """
        wanted = list(dict.fromkeys(segment_ids))
        if not wanted:
            return EvidenceResolution()

        rows = session.execute(
            sa.select(SourceSegmentRow, Document)
            .join(Document, Document.id == SourceSegmentRow.document_id)
            .where(Document.project_id == project_id)
            .where(SourceSegmentRow.segment_id.in_(wanted))
        ).all()
        found = {row.SourceSegment.segment_id: row for row in rows}

        # Which of the misses exist elsewhere. One extra query, and only for the
        # ids that actually missed, so the common case costs nothing. This is
        # what separates "no such segment" from "not yours" without ever
        # loading the other project's text.
        missing = [key for key in wanted if key not in found]
        elsewhere: set[str] = set()
        if missing:
            elsewhere = set(
                session.execute(
                    sa.select(SourceSegmentRow.segment_id).where(
                        SourceSegmentRow.segment_id.in_(missing)
                    )
                ).scalars()
            )

        resolution = EvidenceResolution()
        for key in wanted:
            row = found.get(key)
            if row is not None:
                resolution.resolved.append(self._as_segment(row.SourceSegment, row.Document))
            elif key in elsewhere:
                resolution.unresolved.append(
                    UnresolvedSegment(
                        segment_id=key,
                        reason="forbidden",
                        # Deliberately says nothing about where it does live.
                        detail="this segment does not belong to this project",
                    )
                )
            else:
                resolution.unresolved.append(
                    UnresolvedSegment(
                        segment_id=key,
                        reason="not_found",
                        detail="no source segment has this id",
                    )
                )
        return resolution

    def resolve_references(
        self,
        session: Session,
        *,
        project_id: uuid.UUID,
        references: Iterable[SourceRef],
    ) -> list[ResolvedReference]:
        """Attach evidence, a verified span and provenance to each reference.

        A span is applied only after it is checked against the text actually
        stored now. A reference created against an earlier revision of a segment
        may point past the end of it, and highlighting that would show the wrong
        words — so such a span is reported as `stale` and not used, rather than
        being clamped into something plausible.
        """
        refs = list(references)
        resolution = self.resolve(
            session,
            project_id=project_id,
            segment_ids=[ref.segment_id for ref in refs],
        )
        segments = {segment.segment_id: segment for segment in resolution.resolved}
        failures = {item.segment_id: item for item in resolution.unresolved}

        resolved: list[ResolvedReference] = []
        for ref in refs:
            segment = segments.get(ref.segment_id)
            status: str = "absent"
            excerpt: str | None = None
            if ref.has_span:
                if segment is None:
                    # Nothing to check it against, so it is not claimed verified.
                    status = "stale"
                elif validate_span(segment.text, ref.start_char, ref.end_char):
                    status = "verified"
                    excerpt = ref.excerpt_from(segment.text)
                else:
                    status = "stale"
            resolved.append(
                ResolvedReference(
                    segment_id=ref.segment_id,
                    confidence=ref.confidence,
                    inference_reason=ref.inference_reason,
                    asserted_by=list(ref.asserted_by),
                    start_char=ref.start_char,
                    end_char=ref.end_char,
                    span_status=status,
                    excerpt=excerpt,
                    segment=segment,
                    unresolved=failures.get(ref.segment_id),
                )
            )
        return resolved

    def trace_flow(
        self,
        session: Session,
        *,
        project_id: uuid.UUID,
        flow: object,
        version_no: int,
    ) -> FlowEvidenceMap:
        """Traceability for one stored flow version."""
        from app.flow.traceability import walk_claims

        return self._trace(
            session,
            project_id=project_id,
            claims=list(walk_claims(flow)),  # type: ignore[arg-type]
            version_no=version_no,
        )

    def trace_tests(
        self,
        session: Session,
        *,
        project_id: uuid.UUID,
        suite: object,
        version_no: int,
    ) -> FlowEvidenceMap:
        """The same, for one stored test-suite version.

        **The downstream half of the chain, and it needed no schema change.**
        `TestCase.source_refs` already exists and `app.testgen.traceability` already
        has its own `walk_claims`, so a test case's evidence resolves through
        exactly the machinery a screen's does — same envelope, same spans, same
        provenance. What this makes answerable is "which test cases rest on this
        segment", by the same reverse index.
        """
        from app.testgen.traceability import walk_claims

        return self._trace(
            session,
            project_id=project_id,
            claims=list(walk_claims(suite)),  # type: ignore[arg-type]
            version_no=version_no,
        )

    def _trace(
        self,
        session: Session,
        *,
        project_id: uuid.UUID,
        claims: list[object],
        version_no: int,
    ) -> FlowEvidenceMap:
        """Traceability for a whole artifact, in both directions.

        Built on the artifact's own `walk_claims`, which is the scanner the
        traceability gate itself uses — so what this reports and what
        `check_claims` enforces cannot disagree. A second scanner would
        eventually drift from the first, and the one that matters is the one the
        gate runs.

        Resolution happens once for the whole artifact rather than per claim: a
        flow of forty screens cites the same segments repeatedly, and a query
        per claim would be hundreds of round trips for one panel.
        """
        every_ref = [ref for claim in claims for ref in claim.source_refs]
        by_key = {
            (ref.segment_id, ref.start_char, ref.end_char): resolved
            for ref, resolved in zip(
                every_ref,
                self.resolve_references(session, project_id=project_id, references=every_ref),
                strict=True,
            )
        }

        entities: list[EntityEvidence] = []
        usage: dict[str, list[str]] = {}
        for claim in claims:
            references = [
                by_key[(ref.segment_id, ref.start_char, ref.end_char)] for ref in claim.source_refs
            ]
            identity = list(claim.identity)
            entities.append(
                EntityEvidence(
                    path=claim.path,
                    kind=str(claim.kind.value),
                    identity=identity,
                    references=references,
                    requires_refs=claim.requires_refs,
                )
            )
            label = ":".join(identity) or claim.path or "flow"
            for ref in claim.source_refs:
                citers = usage.setdefault(ref.segment_id, [])
                if label not in citers:
                    citers.append(label)

        unresolved = {
            item.segment_id: item
            for resolved in by_key.values()
            if (item := resolved.unresolved) is not None
        }
        return FlowEvidenceMap(
            version_no=version_no,
            entities=entities,
            usage=[
                SegmentUsage(segment_id=key, used_by=value) for key, value in sorted(usage.items())
            ],
            unresolved=list(unresolved.values()),
            unsupported_paths=[entity.path for entity in entities if entity.is_unsupported],
        )

    # --- building one record -------------------------------------------------

    @staticmethod
    def _as_segment(row: SourceSegmentRow, document: Document) -> ResolvedSegment:
        metadata = row.metadata_ or {}
        location = EvidenceLocation(
            ordinal=row.ordinal,
            page=row.page,
            start_time=row.start_time,
            end_time=row.end_time,
            url=safe_url(str(metadata["url"])) if metadata.get("url") else None,
            screen_key=_as_text(metadata.get("screen_key")),
            observation_index=_as_index(metadata.get("observation_index")),
            observation_kind=_as_text(metadata.get("observation_kind")),
            action=_as_text(metadata.get("action")),
            target_role=_as_text(metadata.get("target_role")),
            target_name=_as_text(metadata.get("target_name")),
            from_screen_key=_as_text(metadata.get("from_screen_key")),
            trigger_index=_as_index(metadata.get("trigger_index")),
            control_count=_as_index(metadata.get("control_count")),
        )
        location = location.model_copy(update={"available": _available(location)})
        return ResolvedSegment(
            segment_id=row.segment_id,
            document_id=row.document_id,
            filename=document.filename,
            source_type=SourceType(row.source_type),
            text=row.text,
            char_count=len(row.text),
            location=location,
        )


def _as_text(value: object) -> str | None:
    """A metadata value as a string, or None. Never a coerced empty string."""
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _as_index(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value >= 0 else None


def _available(location: EvidenceLocation) -> list[str]:
    """The locator fields this segment really has, in a stable order.

    `ordinal` is always there; the rest are listed only when set, so a client
    can render what exists and never has to decide whether `page: null` means
    page zero or no pages.
    """
    present = ["ordinal"]
    for name in ("page", "start_time", "end_time", *_CAPTURE_KEYS):
        if getattr(location, name) is not None:
            present.append(name)
    return present
