"""Ingestion service — the only DB-aware part of the ingestion layer.

Runs the pipeline end to end: pick an adapter, normalize, segment, mint
canonical IDs, and persist `Document` + `SourceSegment` rows.

The service flushes but never commits: the caller owns the transaction (use
`app.db.session_scope`), so a failed ingest leaves nothing behind.
"""

import uuid
from dataclasses import dataclass, field
from typing import Any

import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.core.errors import SegmentationError, TraceabilityError
from app.core.ids import (
    MAX_DOC_SHORT_ID_LENGTH,
    MIN_DOC_SHORT_ID_LENGTH,
    doc_short_id,
    make_segment_id,
)
from app.ingestion.audio import (
    normalized_document_from_transcription,
    require_audio_media_type,
)
from app.ingestion.base import InputAdapter, NormalizedDocument, RawInput
from app.ingestion.limits import check_audio_duration
from app.ingestion.registry import AdapterRegistry, default_registry
from app.ingestion.segmentation import (
    MAX_SEGMENT_CHARS,
    MAX_SEGMENT_SENTENCES,
    MIN_SEGMENT_CHARS,
    SegmentDraft,
    segment_document,
)
from app.models.document import Document, SourceSegment
from app.models.enums import SourceType as ORMSourceType
from app.transcription.base import AudioTranscriber
from app.transcription.models import LanguageHint


@dataclass(frozen=True)
class IngestionResult:
    """What one ingest produced."""

    document_id: uuid.UUID
    filename: str
    source_type: str
    adapter: str
    segment_count: int
    segment_ids: list[str] = field(default_factory=list)
    doc_short_id_length: int = MIN_DOC_SHORT_ID_LENGTH


class IngestionService:
    """Input -> adapter -> normalization -> segments -> database."""

    def __init__(
        self,
        registry: AdapterRegistry | None = None,
        *,
        min_chars: int = MIN_SEGMENT_CHARS,
        max_chars: int = MAX_SEGMENT_CHARS,
        max_sentences: int = MAX_SEGMENT_SENTENCES,
    ) -> None:
        self.registry = registry if registry is not None else default_registry()
        self.min_chars = min_chars
        self.max_chars = max_chars
        self.max_sentences = max_sentences

    # --- pipeline without the database -------------------------------------

    def normalize(self, raw: RawInput) -> tuple[InputAdapter, NormalizedDocument]:
        """Select an adapter and normalize. Raises `AdapterError`."""
        adapter = self.registry.select(raw)
        return adapter, adapter.normalize(raw)

    def preview(self, raw: RawInput) -> list[SegmentDraft]:
        """Segment `raw` without touching the database."""
        _, normalized = self.normalize(raw)
        return self._segment(normalized)

    def _segment(self, normalized: NormalizedDocument) -> list[SegmentDraft]:
        return segment_document(
            normalized,
            min_chars=self.min_chars,
            max_chars=self.max_chars,
            max_sentences=self.max_sentences,
        )

    # --- persistence --------------------------------------------------------

    def ingest(
        self,
        session: Session,
        *,
        project_id: uuid.UUID,
        raw: RawInput,
        storage_path: str | None = None,
        document_id: uuid.UUID | None = None,
    ) -> IngestionResult:
        """Ingest `raw` into `project_id`, replacing `document_id` if given.

        Adapter and segmentation failures are raised before anything is
        written.
        """
        adapter, normalized = self.normalize(raw)
        return self.persist(
            session,
            project_id=project_id,
            normalized=normalized,
            adapter_name=adapter.name,
            storage_path=storage_path,
            document_id=document_id,
        )

    def ingest_audio(
        self,
        session: Session,
        *,
        project_id: uuid.UUID,
        raw: RawInput,
        transcriber: AudioTranscriber,
        language_hint: LanguageHint = LanguageHint.AUTO,
        storage_path: str | None = None,
        document_id: uuid.UUID | None = None,
    ) -> IngestionResult:
        """Transcribe `raw` and ingest the transcript.

        Audio has no adapter, because transcribing is a network call and
        adapters are pure. The transcriber is injected as a Protocol, so this
        module still imports no vendor SDK and tests drive it with a fake.

        Transcription runs *before* anything is written, so a failure leaves
        nothing behind. The spoken wording is persisted verbatim — see
        `app.ingestion.audio`.
        """
        media_type = require_audio_media_type(raw)
        content = raw.content
        audio = content if isinstance(content, bytes) else content.encode("utf-8")
        # R-06: an over-long recording is refused before it is sent and billed.
        check_audio_duration(audio, media_type, filename=raw.name)

        # R-11: transcription is metered against this project's budget, like
        # every other call the project makes, not only the deployment's.
        from app.config import get_settings
        from app.llm.context import budget_context

        with budget_context(
            settings=get_settings(), project_id=project_id, stage="transcription"
        ):
            result = transcriber.transcribe(
                audio=audio,
                media_type=media_type,
                language_hint=language_hint,
                filename=raw.name,
            )
        normalized = normalized_document_from_transcription(
            result,
            filename=raw.name,
            metadata={"media_type": media_type, **raw.metadata},
        )
        return self.persist(
            session,
            project_id=project_id,
            normalized=normalized,
            adapter_name="audio",
            storage_path=storage_path,
            document_id=document_id,
        )

    def persist(
        self,
        session: Session,
        *,
        project_id: uuid.UUID,
        normalized: NormalizedDocument,
        adapter_name: str,
        storage_path: str | None = None,
        document_id: uuid.UUID | None = None,
    ) -> IngestionResult:
        """Segment an already-normalized document and write it.

        The half of `ingest` that follows normalization, shared with the audio
        path — which produces its `NormalizedDocument` from a transcript rather
        than from an adapter.
        """
        drafts = self._segment(normalized)

        document = self._upsert_document(
            session,
            project_id=project_id,
            document_id=document_id,
            normalized=normalized,
            adapter_name=adapter_name,
            storage_path=storage_path,
            segment_count=len(drafts),
        )
        length = self._resolve_short_id_length(session, document.id)

        segment_ids: list[str] = []
        seen: set[str] = set()
        for draft in drafts:
            try:
                segment_id = make_segment_id(document.id, draft.ordinal, length=length)
            except (TypeError, ValueError) as exc:
                raise SegmentationError(
                    "could not mint a canonical segment id",
                    details={"ordinal": draft.ordinal, "reason": str(exc)},
                ) from exc
            if segment_id in seen:
                raise TraceabilityError(
                    "duplicate segment id generated for one document",
                    details={"segment_id": segment_id, "document_id": str(document.id)},
                )
            seen.add(segment_id)
            segment_ids.append(segment_id)

            session.add(
                SourceSegment(
                    document_id=document.id,
                    segment_id=segment_id,
                    text=draft.text,
                    source_type=ORMSourceType(draft.source_type.value),
                    page=draft.page,
                    start_time=draft.start_time,
                    end_time=draft.end_time,
                    ordinal=draft.ordinal,
                    metadata_=draft.metadata,
                )
            )

        session.flush()
        return IngestionResult(
            document_id=document.id,
            filename=document.filename,
            source_type=normalized.source_type.value,
            adapter=adapter_name,
            segment_count=len(segment_ids),
            segment_ids=segment_ids,
            doc_short_id_length=length,
        )

    def _upsert_document(
        self,
        session: Session,
        *,
        project_id: uuid.UUID,
        document_id: uuid.UUID | None,
        normalized: NormalizedDocument,
        adapter_name: str,
        storage_path: str | None,
        segment_count: int,
    ) -> Document:
        metadata: dict[str, Any] = {
            **normalized.metadata,
            "adapter": adapter_name,
            "block_count": len(normalized.blocks),
            "segment_count": segment_count,
        }
        source_type = ORMSourceType(normalized.source_type.value)
        path = storage_path or f"inline://{adapter_name}/{normalized.filename}"

        if document_id is None:
            document = Document(
                project_id=project_id,
                filename=normalized.filename,
                source_type=source_type,
                storage_path=path,
                metadata_=metadata,
            )
            session.add(document)
            session.flush()
            return document

        document = session.get(Document, document_id)
        if document is None:
            raise ValueError(f"document {document_id} does not exist")
        if document.project_id != project_id:
            raise ValueError(
                f"document {document_id} belongs to project {document.project_id}, not {project_id}"
            )

        # Re-ingesting replaces the previous segments wholesale.
        session.execute(sa.delete(SourceSegment).where(SourceSegment.document_id == document.id))
        document.filename = normalized.filename
        document.source_type = source_type
        document.storage_path = path
        document.metadata_ = metadata
        session.flush()
        return document

    @staticmethod
    def _resolve_short_id_length(session: Session, document_id: uuid.UUID) -> int:
        """Shortest doc-short-id length no other document is already using.

        `source_segments.segment_id` is globally unique, so two documents whose
        UUIDs share a hex prefix would otherwise collide.
        """
        for length in range(MIN_DOC_SHORT_ID_LENGTH, MAX_DOC_SHORT_ID_LENGTH + 1):
            prefix = f"seg_{doc_short_id(document_id, length=length)}_"
            # "_" is a LIKE wildcard; escape it so the prefix matches literally.
            pattern = prefix.replace("\\", "\\\\").replace("_", r"\_").replace("%", r"\%") + "%"
            owner = session.execute(
                sa.select(SourceSegment.document_id)
                .where(SourceSegment.segment_id.like(pattern, escape="\\"))
                .where(SourceSegment.document_id != document_id)
                .limit(1)
            ).scalar_one_or_none()
            if owner is None:
                return length

        raise TraceabilityError(
            "could not derive a collision-free segment id prefix for this document",
            details={"document_id": str(document_id)},
        )
