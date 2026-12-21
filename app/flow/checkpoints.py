"""Durable per-batch checkpoints for a long reconstruction (F2).

A capture needing two hundred provider calls used to start from nothing after
any interruption. `app.api.v1.flow` commits only on success, so a failure rolled
back the `processing_runs` row and every `llm_calls` record with it: there was no
partial state to resume from, by construction.

This module is the seam that fixes that, and the shape of it matters:

**Checkpoints are written on their own transaction.** The reconstruction's
session is the one the router rolls back, so a checkpoint written on it would be
rolled back too — which is exactly the failure being fixed. Writes here use a
separate session against the same database, committed as each batch completes,
so a completed batch survives the failure of the batch after it.

**Reuse is gated, never assumed.** A checkpoint carries a digest of its own
segment IDs and the planner version it was produced under. It is reused only
when both still match what the current run planned, so a re-ingested capture, a
changed bound or a changed planner invalidates it rather than silently mixing
two eras of output into one flow.

**Idempotent by constraint.** `(processing_run_id, purpose, chunk_index)` is
unique, so recording a batch twice updates one row rather than leaving two
answers for one batch. A retry and a resume are therefore the same operation.

**Partial work is never approved.** A checkpoint is reusable output, not a
result: no `FlowVersion` is written until the whole flow has passed global
reconciliation and validation. A run that ends part-way leaves checkpoints and
no artifact, which is what distinguishes a resumable run from a completed one.

**No prompt and no page content is stored.** `output` is the validated
structured artifact a stage returned — the same shape that reaches a
`FlowVersion`. Raw model text and raw prompts are deliberately absent, for the
reason `LLMError.raw_output` is kept out of `processing_runs.error_details`.
"""

import hashlib
import uuid
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.models.enums import ChunkStatus, ProcessingRunStatus, ProjectStatus
from app.models.processing import ProcessingRun, ProcessingRunChunk
from app.models.project import Project

__all__ = [
    "CONTINUATION_OUTPUT_KEY",
    "FINGERPRINT_VERSION",
    "PLANNER_VERSION",
    "Checkpoint",
    "CheckpointStore",
    "fingerprint_artifact",
    "fingerprint_dependency",
    "fingerprint_inputs",
    "fingerprint_segments",
]

#: The batching contract's version. Bumped whenever `app.flow.batching` changes
#: how it divides a capture, so checkpoints produced under the old rules are
#: invalidated rather than mixed with new ones. A bound changing in
#: configuration is covered by the fingerprint instead, because that changes
#: which segments a batch holds.
#:
#: 1 - screen-keyed stage-1 batches, group-keyed stage-1b sub-batches for an
#:     oversized screen, movement-keyed stage-2 batches.
PLANNER_VERSION = 1

#: The key a continuation envelope sits under inside a `PENDING` chunk's
#: `output`. Namespaced rather than stored bare so the column's contents say
#: what they are: a completed chunk's `output` *is* the stage artifact, and a
#: reader must never have to guess which of the two it is holding.
CONTINUATION_OUTPUT_KEY = "continuation"


#: Folded into every digest below, so a change to how identity is computed
#: cannot be mistaken for a match. Bumped whenever the *inputs* to a
#: fingerprint change rather than the inputs themselves.
#:
#: 1 - segment ids only.
#: 2 - segment ids plus ordinal and text, so an edit under an unchanged id
#:     invalidates. Every checkpoint written under 1 therefore stops matching,
#:     which is the intended narrow invalidation: those rows were produced under
#:     an identity rule that could not see a content change.
FINGERPRINT_VERSION = 2


def fingerprint_segments(segment_ids: Iterable[str]) -> str:
    """A stable digest of *which* segments a unit covers.

    Order-independent by sorting first, so a plan that happens to emit the same
    set in a different order still matches — what this answers is which
    evidence a unit was about, not the order it was listed in.

    **Identity by id alone, which is not enough on its own.** Segment ids are
    derived from `(document_id, ordinal)`, so they say nothing about content: an
    edit applied under an unchanged id produced an identical digest and an
    obsolete answer could be reused. `fingerprint_inputs` is what call sites
    use now; this remains for the places that genuinely only have ids, and for
    reading older rows.
    """
    joined = "\n".join(sorted(segment_ids))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:64]


def fingerprint_inputs(segments: Iterable[Any]) -> str:
    """A digest of the segments a unit was actually sent, content included.

    **What the stage's answer depends on, not merely what it was named.** Three
    things go in, in the order the call received them:

    * the segment id, which ties the digest to the evidence;
    * the ordinal, so a reordered conversation is a different input even when
      the same ids are present — order is what chunk membership and chronology
      rest on;
    * the text, so an edit under an unchanged id invalidates the answer derived
      from the old wording. This is the gap `fingerprint_segments` could not
      close, and the reason this function exists.

    Order is preserved rather than sorted, unlike `fingerprint_segments`:
    position is part of the input here, because a chunk is a window and the
    model reads it in sequence.

    Only the content the stage was given is digested — no prompt text, no page
    content from elsewhere, no credentials. The digest is one-way and 64 hex
    characters wide, matching the column.
    """
    hasher = hashlib.sha256()
    hasher.update(f"v{FINGERPRINT_VERSION}\n".encode())
    for segment in segments:
        identifier = getattr(segment, "segment_id", "")
        ordinal = getattr(segment, "ordinal", "")
        text = getattr(segment, "text", "")
        hasher.update(f"{identifier}\x1f{ordinal}\x1f{text}\x1e".encode())
    return hasher.hexdigest()[:64]


def fingerprint_artifact(model: Any) -> str:
    """A digest of one structured artifact, as a dependency for a later stage.

    Synthesis produces a draft, navigation consumes that draft and produces a
    flow, representation consumes that flow. Each is the next stage's input, so
    each needs an identity — and the artifact's own canonical JSON is exactly
    that: two runs that produced the same draft are interchangeable to the stage
    after it, and a draft that differs anywhere is not.
    """
    payload = model.model_dump_json() if hasattr(model, "model_dump_json") else str(model)
    hasher = hashlib.sha256()
    hasher.update(f"v{FINGERPRINT_VERSION}\n".encode())
    hasher.update(payload.encode("utf-8"))
    return hasher.hexdigest()[:64]


def fingerprint_dependency(*parts: str) -> str:
    """A digest of what a *global* stage depends on.

    Synthesis, navigation and representation each produce one combined artifact
    rather than a result per chunk, so their reusability is not a question about
    a segment range — it is a question about whether everything upstream is
    still the same. That is what this expresses: the caller passes the digests
    of the stage's inputs, in a fixed order, and the result identifies the whole
    dependency chain.

    Chaining rather than one flat digest is deliberate. It means a changed
    extraction invalidates synthesis, navigation and representation, while a
    changed navigation prompt invalidates navigation and representation and
    leaves synthesis reusable — the smallest correct invalidation rather than
    all-or-nothing.
    """
    hasher = hashlib.sha256()
    hasher.update(f"v{FINGERPRINT_VERSION}\n".encode())
    for part in parts:
        hasher.update(f"{part}\x1e".encode())
    return hasher.hexdigest()[:64]


@dataclass(frozen=True)
class Checkpoint:
    """One batch's durable record, as the service reads it back."""

    purpose: str
    chunk_index: int
    status: ChunkStatus
    segment_ids: tuple[str, ...]
    input_fingerprint: str
    planner_version: int
    output: dict[str, Any] | None = None
    prompt_version: int | None = None
    #: The screen a stage-1b batch answered about. `None` for a stage-1 or
    #: stage-2 batch, which answer about several.
    screen_key: str | None = None

    def reusable_for(
        self,
        *,
        segment_ids: Sequence[str] | None = None,
        fingerprint: str | None = None,
        planner_version: int = PLANNER_VERSION,
        prompt_version: int | None = None,
        screen_key: str | None = None,
    ) -> bool:
        """Whether this checkpoint may stand in for processing that unit again.

        Everything must hold: it completed, it carries output, it was produced
        by the planner now in force, it was produced by the prompt now in force,
        it answers about the screen asked about, and its recorded fingerprint
        matches what the current unit computes. Anything else — a failure, a
        changed capture, edited source text, a changed bound, a changed planner,
        an edited prompt — means the unit is reprocessed.

        **Either an explicit `fingerprint` or `segment_ids`.** A per-chunk stage
        passes the digest of the inputs it was sent (`fingerprint_inputs`), and
        a global stage passes its dependency digest (`fingerprint_dependency`);
        both arrive here as `fingerprint`. `segment_ids` remains for callers
        that have only ids, and is the weaker check — it cannot see a content
        edit — so it is no longer what the chunked paths use.

        Conservative on purpose, in every direction: reusing output derived from
        different evidence, or from a different question, would be a silent
        correctness failure, and recomputing is merely slow. A checkpoint that
        recorded no prompt version is refused when one is asked for, rather than
        assumed to match. Passing neither identity is a caller bug, not a
        licence to reuse anything.
        """
        if self.status is not ChunkStatus.COMPLETED or self.output is None:
            return False
        if self.planner_version != planner_version:
            return False
        if prompt_version is not None and self.prompt_version != prompt_version:
            return False
        if screen_key is not None and self.screen_key != screen_key:
            # A stage-1b answer is about one screen. The fingerprint already
            # implies it — two screens cannot share an interaction segment — so
            # this is a second, independent condition rather than the only one.
            return False
        if fingerprint is not None:
            return self.input_fingerprint == fingerprint
        if segment_ids is None:
            raise ValueError("reusable_for needs either fingerprint or segment_ids")
        return self.input_fingerprint == fingerprint_segments(segment_ids)


class CheckpointStore:
    """Reads and writes `processing_run_chunks`, on its own transaction.

    `session_factory` is injected so the service does not reach for a global,
    and so a test can drive the store against the same connection its other
    assertions use. Each write opens a session, commits, and closes it, which is
    what makes a completed batch survive the rollback of the run that produced
    it.
    """

    def __init__(self, session_factory: Any) -> None:
        self._session_factory = session_factory

    # --- reading ---------------------------------------------------------------

    def load(self, run_id: uuid.UUID, *, purpose: str | None = None) -> list[Checkpoint]:
        """Every checkpoint of one run, in batch order."""
        with self._session_factory() as session:
            return self._load(session, run_id, purpose=purpose)

    @staticmethod
    def _load(
        session: Session, run_id: uuid.UUID, *, purpose: str | None = None
    ) -> list[Checkpoint]:
        query = sa.select(ProcessingRunChunk).where(ProcessingRunChunk.processing_run_id == run_id)
        if purpose is not None:
            query = query.where(ProcessingRunChunk.purpose == purpose)
        rows = session.execute(
            query.order_by(ProcessingRunChunk.purpose, ProcessingRunChunk.chunk_index)
        ).scalars()
        return [
            Checkpoint(
                purpose=row.purpose,
                chunk_index=row.chunk_index,
                status=row.status,
                segment_ids=tuple(row.segment_ids or ()),
                input_fingerprint=row.input_fingerprint,
                planner_version=row.planner_version,
                output=row.output,
                prompt_version=row.prompt_version,
                screen_key=row.screen_key,
            )
            for row in rows
        ]

    # --- writing ---------------------------------------------------------------

    def record_completed(
        self,
        run_id: uuid.UUID,
        *,
        purpose: str,
        chunk_index: int,
        segment_ids: Sequence[str],
        output: dict[str, Any],
        prompt_version: int | None = None,
        planner_version: int = PLANNER_VERSION,
        screen_key: str | None = None,
        fingerprint: str | None = None,
    ) -> None:
        """Save one unit's reusable output, durably and idempotently.

        `fingerprint` is the identity the unit will be matched on when it is
        read back. A per-chunk stage passes `fingerprint_inputs` over the
        segments the call was sent; a global stage passes
        `fingerprint_dependency` over its upstream digests. Omitting it falls
        back to the id-only digest, which cannot see an edit under an unchanged
        id — so the chunked paths always pass one.
        """
        self._upsert(
            run_id,
            purpose=purpose,
            chunk_index=chunk_index,
            segment_ids=segment_ids,
            status=ChunkStatus.COMPLETED,
            output=output,
            prompt_version=prompt_version,
            planner_version=planner_version,
            screen_key=screen_key,
            fingerprint=fingerprint,
        )

    def record_continuation(
        self,
        run_id: uuid.UUID,
        *,
        purpose: str,
        chunk_index: int,
        segment_ids: Sequence[str],
        envelope: dict[str, Any],
        fingerprint: str,
        planner_version: int = PLANNER_VERSION,
        prompt_version: int | None = None,
        screen_key: str | None = None,
    ) -> None:
        """Save a part-way continuation, so an interruption costs one part.

        **The row is `PENDING`, and that is the whole safety argument.** A
        continuation envelope is scaffolding, not a result: it holds items that
        validated individually and have *not* been merged, validated as a whole
        or judged by the completeness rules. Every reader that restores work —
        `reusable`, `reusable_index`, `reusable_for_project` — filters on
        `status == COMPLETED`, so none of them can see this row, and no partial
        collection can be mistaken for a finished batch. Only
        `continuation_for` reads it, and only against a matching fingerprint.

        Written on this store's own transaction like every other checkpoint,
        because the run's session is the one a failure rolls back.

        **Superseded rather than cleaned up.** When the continuation finishes,
        `record_completed` upserts the same `(run, purpose, chunk_index)` row to
        `COMPLETED` with the real artifact, so the envelope is replaced by the
        result it was building. There is no window in which both exist and no
        second row to garbage-collect.
        """
        self._upsert(
            run_id,
            purpose=purpose,
            chunk_index=chunk_index,
            segment_ids=segment_ids,
            status=ChunkStatus.PENDING,
            output={CONTINUATION_OUTPUT_KEY: envelope},
            prompt_version=prompt_version,
            planner_version=planner_version,
            screen_key=screen_key,
            fingerprint=fingerprint,
        )

    def continuation_for(
        self,
        run_id: uuid.UUID,
        *,
        purpose: str,
        chunk_index: int,
        fingerprint: str,
        planner_version: int = PLANNER_VERSION,
    ) -> dict[str, Any] | None:
        """The stored continuation envelope for one unit, or `None`.

        **Gated on the fingerprint, not merely on position.** The same
        `(run, purpose, index)` can describe a different question after a
        re-ingestion, a changed bound or a changed prompt, and continuing an
        answer to a different question is worse than starting over. This is the
        same rule `Checkpoint.reusable_for` applies; `app.flow.continuation`
        then applies its own envelope-shape gate on top, so a stored part has to
        pass both to be used.
        """
        with self._session_factory() as session:
            row = session.execute(
                sa.select(ProcessingRunChunk).where(
                    ProcessingRunChunk.processing_run_id == run_id,
                    ProcessingRunChunk.purpose == purpose,
                    ProcessingRunChunk.chunk_index == chunk_index,
                    ProcessingRunChunk.status == ChunkStatus.PENDING,
                    ProcessingRunChunk.planner_version == planner_version,
                    ProcessingRunChunk.input_fingerprint == fingerprint,
                )
            ).scalar_one_or_none()
        if row is None or not isinstance(row.output, dict):
            return None
        envelope = row.output.get(CONTINUATION_OUTPUT_KEY)
        return envelope if isinstance(envelope, dict) else None

    def record_failed(
        self,
        run_id: uuid.UUID,
        *,
        purpose: str,
        chunk_index: int,
        segment_ids: Sequence[str],
        error_message: str,
        error_details: dict[str, Any] | None = None,
        planner_version: int = PLANNER_VERSION,
        screen_key: str | None = None,
        fingerprint: str | None = None,
    ) -> None:
        """Save that one batch failed, with a scrubbed diagnostic.

        `error_details` is the already-scrubbed `AppError.details` shape — paths,
        kinds and counts — which is what is safe to store. The model's own output
        is never written here.
        """
        self._upsert(
            run_id,
            purpose=purpose,
            chunk_index=chunk_index,
            segment_ids=segment_ids,
            status=ChunkStatus.FAILED,
            output=None,
            error_message=error_message,
            error_details=error_details,
            planner_version=planner_version,
            screen_key=screen_key,
            fingerprint=fingerprint,
        )

    def _upsert(
        self,
        run_id: uuid.UUID,
        *,
        purpose: str,
        chunk_index: int,
        segment_ids: Sequence[str],
        status: ChunkStatus,
        output: dict[str, Any] | None,
        error_message: str | None = None,
        error_details: dict[str, Any] | None = None,
        prompt_version: int | None = None,
        planner_version: int = PLANNER_VERSION,
        screen_key: str | None = None,
        fingerprint: str | None = None,
    ) -> None:
        """One row per batch, written on a session of its own and committed.

        Idempotent through the unique constraint: a second record for the same
        batch updates the first rather than adding to it, so a retry leaves one
        answer and a resume of an already-finished batch is a no-op in effect.
        """
        values = {
            "processing_run_id": run_id,
            "purpose": purpose,
            "chunk_index": chunk_index,
            "status": status,
            "segment_ids": list(segment_ids),
            "input_fingerprint": fingerprint
            if fingerprint is not None
            else fingerprint_segments(segment_ids),
            "planner_version": planner_version,
            "prompt_version": prompt_version,
            "output": output,
            "error_message": error_message,
            "error_details": error_details,
            "screen_key": screen_key,
        }
        statement = sa.dialects.postgresql.insert(ProcessingRunChunk).values(**values)
        statement = statement.on_conflict_do_update(
            constraint="uq_processing_run_chunks_run_purpose_index",
            set_={
                "status": statement.excluded.status,
                "segment_ids": statement.excluded.segment_ids,
                "input_fingerprint": statement.excluded.input_fingerprint,
                "planner_version": statement.excluded.planner_version,
                "prompt_version": statement.excluded.prompt_version,
                "output": statement.excluded.output,
                "error_message": statement.excluded.error_message,
                "error_details": statement.excluded.error_details,
                "screen_key": statement.excluded.screen_key,
                "updated_at": sa.func.now(),
            },
        )
        with self._session_factory() as session:
            session.execute(statement)
            session.commit()

    def reusable(
        self,
        run_id: uuid.UUID,
        *,
        purpose: str,
        planner_version: int = PLANNER_VERSION,
    ) -> dict[int, Checkpoint]:
        """Completed checkpoints of one stage, by batch index.

        Only the ones the current planner produced; a caller still checks each
        against its own batch's segments through `Checkpoint.reusable_for`,
        because a matching index is not a matching batch.
        """
        return {
            checkpoint.chunk_index: checkpoint
            for checkpoint in self.load(run_id, purpose=purpose)
            if checkpoint.status is ChunkStatus.COMPLETED
            and checkpoint.output is not None
            and checkpoint.planner_version == planner_version
        }

    def record_run_failed(
        self,
        run_id: uuid.UUID,
        *,
        error_message: str,
        error_details: dict[str, Any] | None = None,
        project_id: uuid.UUID | None = None,
        restore_project_status: str | None = None,
    ) -> bool:
        """Give a committed run a terminal state, on this store's own transaction.

        **The gap this closes.** Committing the run row before batching is what
        makes a long reconstruction resumable, and it had a consequence nobody
        wrote down: the row now *survives* the failure it used to be rolled back
        with. `app.api.v1.flow` commits only on success, so a failed staged run
        left `processing_runs.status = 'running'`, `error_message` null,
        `completed_at` null — for ever. That is not a missing nicety. It is the
        processing status the API reports, and a run that has stopped reporting
        itself as still going is the difference between "this failed, here is
        why" and a project that appears to be working half an hour later.

        YTM run `e9a9ca5d` is the case: refused by the provider at 10:38 on
        2026-10-30, still `running` with no error recorded when it was examined,
        its ten chunk checkpoints the only evidence that anything had happened.

        **Written where the checkpoints are written, for the same reason.** The
        reconstruction's session is the one the router rolls back, so this uses
        the store's own session and commits it.

        **Conditional, so it is safe and idempotent.** The run is moved only
        from `running` or `queued`: a re-entry, a retry, or a crossing with
        some other writer cannot overwrite a run that already reached
        `succeeded`, `failed` or `cancelled`. Calling it twice is therefore a
        no-op the second time, and the return value says which happened.

        **The project is restored, not failed.** `ProjectStatus` has no failure
        value, and inventing one would mean a native-enum migration plus every
        reader deciding what it means. A failed reconstruction instead returns
        the project to the status it held before the run set
        `flow_generating` — so the project is where it actually is, the run
        carries the failure, and nothing downstream has to learn a new state.
        Also conditional: the status is restored only while it is still
        `flow_generating`, so a project a later run has already moved on is
        left alone.
        """
        updated = False
        with self._session_factory() as session:
            result = session.execute(
                sa.update(ProcessingRun)
                .where(
                    ProcessingRun.id == run_id,
                    ProcessingRun.status.in_(
                        [ProcessingRunStatus.RUNNING, ProcessingRunStatus.QUEUED]
                    ),
                )
                .values(
                    status=ProcessingRunStatus.FAILED,
                    error_message=error_message,
                    error_details=error_details,
                    completed_at=datetime.now(UTC),
                    updated_at=sa.func.now(),
                )
            )
            updated = bool(result.rowcount)
            if project_id is not None and restore_project_status is not None:
                session.execute(
                    sa.update(Project)
                    .where(
                        Project.id == project_id,
                        Project.status == ProjectStatus.FLOW_GENERATING,
                    )
                    .values(status=restore_project_status, updated_at=sa.func.now())
                )
            session.commit()
        return updated

    def run_is_visible(self, run_id: uuid.UUID) -> bool:
        """Whether the run row is committed and visible to this store's sessions.

        A checkpoint references `processing_runs.id`, and the reconstruction's
        own session only *flushes* that row — the router commits it at the end,
        on success. So the run has to be committed before its batches execute,
        and this is how the service confirms it was: a store whose sessions
        cannot see the run would fail every write on the foreign key.

        Deliberately a question rather than an insert. Inserting the row here
        would race the reconstruction's own session, which still owns that row
        and will commit it — two inserts of one primary key is a worse failure
        than no checkpointing.
        """
        with self._session_factory() as session:
            return session.get(ProcessingRun, run_id) is not None

    def reusable_for_project(
        self,
        project_id: uuid.UUID,
        *,
        purpose: str,
        planner_version: int = PLANNER_VERSION,
    ) -> dict[int, Checkpoint]:
        """Completed checkpoints of one stage for a project, by batch index.

        **Keyed on the project rather than the run, because that is what a
        resume actually needs.** A fresh request mints a new `ProcessingRun`, so
        checkpoints looked up by run id would never be found and nothing would
        ever be reused — the work would be paid for again every time. What a
        checkpoint means is "this batch of this evidence produced this output",
        and the run it happened in is bookkeeping.

        Safe because the run is not what validates reuse: `reusable_for` pins
        the exact segment set, the planner and the prompt. A checkpoint from
        another run of the same project is reused only if it answers the same
        question about the same evidence.

        The most recent completed checkpoint wins where a batch was processed
        more than once, so a later correct answer supersedes an earlier one.
        """
        from app.models.processing import ProcessingRun

        with self._session_factory() as session:
            rows = session.execute(
                sa.select(ProcessingRunChunk)
                .join(ProcessingRun, ProcessingRun.id == ProcessingRunChunk.processing_run_id)
                .where(ProcessingRun.project_id == project_id)
                .where(ProcessingRunChunk.purpose == purpose)
                .where(ProcessingRunChunk.status == ChunkStatus.COMPLETED)
                .where(ProcessingRunChunk.planner_version == planner_version)
                .order_by(ProcessingRunChunk.chunk_index, ProcessingRunChunk.updated_at)
            ).scalars()
            found: dict[int, Checkpoint] = {}
            for row in rows:
                if row.output is None:
                    continue
                found[row.chunk_index] = Checkpoint(
                    purpose=row.purpose,
                    chunk_index=row.chunk_index,
                    status=row.status,
                    segment_ids=tuple(row.segment_ids or ()),
                    input_fingerprint=row.input_fingerprint,
                    planner_version=row.planner_version,
                    output=row.output,
                    prompt_version=row.prompt_version,
                    screen_key=row.screen_key,
                )
        return found

    def reusable_index(
        self,
        project_id: uuid.UUID,
        *,
        purpose: str,
        planner_version: int = PLANNER_VERSION,
    ) -> dict[tuple[int, str], Checkpoint]:
        """Completed checkpoints of one stage, keyed by `(index, fingerprint)`.

        **Why not by index alone.** `reusable_for_project` collapses to one row
        per `chunk_index`, taking the most recent. That is correct when a
        project has one run in flight and wrong as soon as it has two: a project
        with two documents processes each separately, both plan a chunk 0, and
        both store it under the same project. Keyed by index, the second run's
        row *shadows* the first's — so the first could never resume its own
        work, however intact that work was. The fingerprint already stopped it
        being reused *incorrectly*; what it could not do is stop it being
        hidden.

        Keying on identity as well as position fixes that without a schema
        change: both rows are returned, each under its own fingerprint, and a
        caller finds the one that answers its question. Where one unit really
        was processed twice with the same inputs, the most recent wins, which is
        the behaviour that was wanted all along.

        One query per stage, so a forty-chunk run still makes one round trip.
        """
        from app.models.processing import ProcessingRun

        with self._session_factory() as session:
            rows = session.execute(
                sa.select(ProcessingRunChunk)
                .join(ProcessingRun, ProcessingRun.id == ProcessingRunChunk.processing_run_id)
                .where(ProcessingRun.project_id == project_id)
                .where(ProcessingRunChunk.purpose == purpose)
                .where(ProcessingRunChunk.status == ChunkStatus.COMPLETED)
                .where(ProcessingRunChunk.planner_version == planner_version)
                .order_by(ProcessingRunChunk.chunk_index, ProcessingRunChunk.updated_at)
            ).scalars()
            found: dict[tuple[int, str], Checkpoint] = {}
            for row in rows:
                if row.output is None:
                    continue
                found[(row.chunk_index, row.input_fingerprint)] = Checkpoint(
                    purpose=row.purpose,
                    chunk_index=row.chunk_index,
                    status=row.status,
                    segment_ids=tuple(row.segment_ids or ()),
                    input_fingerprint=row.input_fingerprint,
                    planner_version=row.planner_version,
                    output=row.output,
                    prompt_version=row.prompt_version,
                    screen_key=row.screen_key,
                )
        return found

    def load_for_project(self, project_id: uuid.UUID) -> list[Checkpoint]:
        """Every checkpoint of every run of one project, in batch order.

        For diagnostics rather than for reuse: a failed batch is here too, which
        is what makes "which batch failed, and why" answerable after the run
        that failed it has gone.
        """
        from app.models.processing import ProcessingRun

        with self._session_factory() as session:
            rows = session.execute(
                sa.select(ProcessingRunChunk)
                .join(ProcessingRun, ProcessingRun.id == ProcessingRunChunk.processing_run_id)
                .where(ProcessingRun.project_id == project_id)
                .order_by(ProcessingRunChunk.purpose, ProcessingRunChunk.chunk_index)
            ).scalars()
            return [
                Checkpoint(
                    purpose=row.purpose,
                    chunk_index=row.chunk_index,
                    status=row.status,
                    segment_ids=tuple(row.segment_ids or ()),
                    input_fingerprint=row.input_fingerprint,
                    planner_version=row.planner_version,
                    output=row.output,
                    prompt_version=row.prompt_version,
                    screen_key=row.screen_key,
                )
                for row in rows
            ]
