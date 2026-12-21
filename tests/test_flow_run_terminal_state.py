"""A failed run says it failed, and a flow that already existed survives it.

Two findings from the YTM reconstruction of 2026-10-30, which are separate
things that looked like one:

**1. The run had no terminal state.** `app.api.v1.flow` commits only on
success, and the comment in `reconstruct` said the `processing_runs` row is
therefore rolled back with the unit of work. That stopped being true when
durable checkpointing began committing the run *before* batching, so that
checkpoints would have something to reference. The row now survives a failure —
and nothing finished it off. Run `e9a9ca5d` was refused by the provider at
10:38 and was still `status = 'running'`, `error_message` null, `completed_at`
null when it was examined, with its project still reading `flow_generating`.
A run that has stopped but goes on reporting itself as in progress is not a
missing nicety; it is the processing status the API serves.

**2. The `404` was honest, and had to be checked anyway.** `GET
.../flow` 404s because `flow_versions` held no `is_current` row for that
project — it held no row at all, the run having failed before writing one. That
is the right answer. But "a failed run leaves no flow" and "a failed run can
*hide* the flow that was already there" are different claims, and only the
second is a defect. It is pinned in `test_flow_api.py`, beside the other
version-history tests and the fixtures they need — see
`test_a_failed_run_does_not_hide_the_flow_that_was_already_current`.

**Where the write happens, and why it is not in the service.** The terminal
state is written on the checkpoint store's own session, because the
reconstruction's session is the one that gets rolled back. But that session
still holds the `processing_runs` row lock until it ends, so writing from inside
`reconstruct` makes the request wait on a lock it is holding itself — which was
tried, and hangs. The router rolls back first and then calls
`record_failed_run`. `test_the_write_does_not_wait_on_the_reconstruction_s_own_lock`
is what keeps that ordering.

Offline: no provider is constructed and nothing is sent. The failures are
`AppError`s raised directly, because what is under test is the bookkeeping
after a failure rather than any particular cause of one.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session, sessionmaker

from app.flow.checkpoints import CheckpointStore
from app.models.enums import ProcessingRunStatus, ProjectStatus
from app.models.processing import ProcessingRun


@pytest.fixture
def factory(db_engine: sa.Engine) -> sessionmaker[Session]:
    """Sessions on the test engine, as the store makes its own."""
    return sessionmaker(bind=db_engine, expire_on_commit=False)


@pytest.fixture
def store(factory: sessionmaker[Session]) -> CheckpointStore:
    return CheckpointStore(factory)


@pytest.fixture
def committed(factory: sessionmaker[Session]) -> Iterator[tuple[uuid.UUID, uuid.UUID]]:
    """A committed project and a running run, as a staged reconstruction leaves.

    Committed rather than rolled back, because that *is* the condition: a run
    the store can see is exactly a run that outlives the request, and so
    exactly the run that needs finishing off. Cleaned up afterwards.
    """
    from app.models import Project, Website

    marker = f"terminal {uuid.uuid4().hex[:8]}"
    with factory() as session:
        website = Website(name=marker, base_url="https://e.test")
        project = Project(
            website=website, name="terminal state", status=ProjectStatus.FLOW_GENERATING
        )
        session.add(project)
        session.flush()
        run = ProcessingRun(project_id=project.id, status=ProcessingRunStatus.RUNNING)
        session.add(run)
        session.commit()
        ids = (run.id, project.id)
    try:
        yield ids
    finally:
        with factory() as session:
            session.execute(sa.delete(Project).where(Project.id == ids[1]))
            session.execute(sa.delete(Website).where(Website.name == marker))
            session.commit()


def _read(factory: sessionmaker[Session], run_id: uuid.UUID) -> ProcessingRun:
    with factory() as session:
        return session.execute(
            sa.select(ProcessingRun).where(ProcessingRun.id == run_id)
        ).scalar_one()


def _project_status(factory: sessionmaker[Session], project_id: uuid.UUID) -> ProjectStatus:
    from app.models import Project

    with factory() as session:
        return session.execute(
            sa.select(Project.status).where(Project.id == project_id)
        ).scalar_one()


# --- 1. the run gets a terminal state -----------------------------------------


def test_a_failed_run_stops_reporting_itself_as_running(
    store: CheckpointStore,
    factory: sessionmaker[Session],
    committed: tuple[uuid.UUID, uuid.UUID],
) -> None:
    """The YTM finding, as the smallest test of it."""
    run_id, project_id = committed

    assert _read(factory, run_id).status is ProcessingRunStatus.RUNNING

    recorded = store.record_run_failed(
        run_id,
        error_message="provider rejected the request (400)",
        error_details={"status_code": 400, "failure_reason": "provider_error"},
        project_id=project_id,
        restore_project_status=ProjectStatus.INPUTS_READY,
    )

    assert recorded is True
    row = _read(factory, run_id)
    assert row.status is ProcessingRunStatus.FAILED
    assert row.error_message == "provider rejected the request (400)"
    assert row.error_details["status_code"] == 400
    assert row.error_details["failure_reason"] == "provider_error"
    assert row.completed_at is not None


def test_the_project_is_restored_rather_than_left_mid_generation(
    store: CheckpointStore,
    factory: sessionmaker[Session],
    committed: tuple[uuid.UUID, uuid.UUID],
) -> None:
    """`ProjectStatus` has no failure value, so the project goes back.

    Inventing one would mean a native-enum migration and every reader deciding
    what it means. The run carries the failure; the project goes back to where
    it actually is, which for YTM is `inputs_ready` — a project with ingested
    documents and no flow.
    """
    run_id, project_id = committed
    assert _project_status(factory, project_id) is ProjectStatus.FLOW_GENERATING

    store.record_run_failed(
        run_id,
        error_message="refused",
        error_details={},
        project_id=project_id,
        restore_project_status=ProjectStatus.INPUTS_READY,
    )

    assert _project_status(factory, project_id) is ProjectStatus.INPUTS_READY


def test_a_project_a_later_run_has_moved_on_is_left_alone(
    store: CheckpointStore,
    factory: sessionmaker[Session],
    committed: tuple[uuid.UUID, uuid.UUID],
) -> None:
    """The restore is conditional, so a slow failure cannot undo a fast success.

    Two runs can overlap. If the second has already carried the project to
    `flow_review`, the first one's late failure must not drag it back.
    """
    from app.models import Project

    run_id, project_id = committed
    with factory() as session:
        session.execute(
            sa.update(Project)
            .where(Project.id == project_id)
            .values(status=ProjectStatus.FLOW_REVIEW)
        )
        session.commit()

    store.record_run_failed(
        run_id,
        error_message="refused",
        error_details={},
        project_id=project_id,
        restore_project_status=ProjectStatus.INPUTS_READY,
    )

    assert _project_status(factory, project_id) is ProjectStatus.FLOW_REVIEW
    # The run itself is still finished off: it is the project that is shared.
    assert _read(factory, run_id).status is ProcessingRunStatus.FAILED


# --- 2. idempotent, and never a downgrade --------------------------------------


def test_recording_the_same_failure_twice_changes_nothing(
    store: CheckpointStore,
    factory: sessionmaker[Session],
    committed: tuple[uuid.UUID, uuid.UUID],
) -> None:
    """A retry and a re-entry are the same operation, as for a checkpoint."""
    run_id, project_id = committed

    assert store.record_run_failed(
        run_id,
        error_message="first",
        error_details={"n": 1},
        project_id=project_id,
        restore_project_status=ProjectStatus.INPUTS_READY,
    )
    first = _read(factory, run_id).completed_at

    assert not store.record_run_failed(
        run_id,
        error_message="second",
        error_details={"n": 2},
        project_id=project_id,
        restore_project_status=ProjectStatus.DRAFT,
    )

    row = _read(factory, run_id)
    assert row.error_message == "first", "the first diagnostic is the real one"
    assert row.error_details == {"n": 1}
    assert row.completed_at == first


@pytest.mark.parametrize(
    "terminal",
    [ProcessingRunStatus.SUCCEEDED, ProcessingRunStatus.FAILED, ProcessingRunStatus.CANCELLED],
)
def test_a_run_that_already_finished_is_never_overwritten(
    store: CheckpointStore,
    factory: sessionmaker[Session],
    committed: tuple[uuid.UUID, uuid.UUID],
    terminal: ProcessingRunStatus,
) -> None:
    """Especially `succeeded`: calling a successful run failed is the worst case."""
    run_id, project_id = committed
    with factory() as session:
        session.execute(
            sa.update(ProcessingRun).where(ProcessingRun.id == run_id).values(status=terminal)
        )
        session.commit()

    assert not store.record_run_failed(
        run_id,
        error_message="late",
        error_details={},
        project_id=project_id,
        restore_project_status=ProjectStatus.INPUTS_READY,
    )

    row = _read(factory, run_id)
    assert row.status is terminal
    assert row.error_message is None


def test_a_queued_run_is_also_finishable(
    store: CheckpointStore,
    factory: sessionmaker[Session],
    committed: tuple[uuid.UUID, uuid.UUID],
) -> None:
    """A run that failed before it started is stranded in the same way."""
    run_id, project_id = committed
    with factory() as session:
        session.execute(
            sa.update(ProcessingRun)
            .where(ProcessingRun.id == run_id)
            .values(status=ProcessingRunStatus.QUEUED)
        )
        session.commit()

    assert store.record_run_failed(
        run_id,
        error_message="refused before any call",
        error_details={},
        project_id=project_id,
        restore_project_status=ProjectStatus.INPUTS_READY,
    )
    assert _read(factory, run_id).status is ProcessingRunStatus.FAILED


# --- 3. the service seam -------------------------------------------------------


def test_the_service_records_nothing_when_no_run_failed(factory: sessionmaker[Session]) -> None:
    """`record_failed_run` is called on every failure path, including none."""
    from app.flow.service import FlowReconstructionService

    service = FlowReconstructionService(checkpoint_store=CheckpointStore(factory))

    assert service.record_failed_run() is False


def test_the_service_records_the_pending_failure_once(
    factory: sessionmaker[Session],
    committed: tuple[uuid.UUID, uuid.UUID],
) -> None:
    """The parked record is consumed, so a second call cannot re-record it."""
    from app.flow.service import FlowReconstructionService, _FailedRun

    run_id, project_id = committed
    service = FlowReconstructionService(checkpoint_store=CheckpointStore(factory))
    service._pending_failure = _FailedRun(
        run_id=run_id,
        project_id=project_id,
        previous_project_status=ProjectStatus.INPUTS_READY,
        error_message="provider rejected the request (400)",
        error_details={"status_code": 400},
    )

    assert service.record_failed_run() is True
    assert service._pending_failure is None
    assert service.record_failed_run() is False
    assert _read(factory, run_id).status is ProcessingRunStatus.FAILED


def test_a_bookkeeping_failure_never_replaces_the_real_diagnostic(
    committed: tuple[uuid.UUID, uuid.UUID],
) -> None:
    """The run has already failed; losing its error to a second one is worse.

    Driven with a store whose write raises, which is the shape of a database
    that has gone away between the failure and the bookkeeping.
    """
    from app.flow.service import FlowReconstructionService, _FailedRun

    class Broken:
        def run_is_visible(self, _run_id: uuid.UUID) -> bool:
            return True

        def record_run_failed(self, *_args: object, **_kwargs: object) -> bool:
            raise RuntimeError("the database went away")

    run_id, project_id = committed
    service = FlowReconstructionService(checkpoint_store=Broken())
    service._pending_failure = _FailedRun(
        run_id=run_id,
        project_id=project_id,
        previous_project_status=ProjectStatus.INPUTS_READY,
        error_message="the real failure",
        error_details={},
    )

    assert service.record_failed_run() is False


def test_the_write_does_not_wait_on_the_reconstruction_s_own_lock(
    factory: sessionmaker[Session],
    committed: tuple[uuid.UUID, uuid.UUID],
) -> None:
    """The ordering the router depends on, asserted as a lock fact.

    While a session holds the `processing_runs` row, a second connection's
    `UPDATE` of it blocks — which is why `reconstruct` parks the record instead
    of writing it, and why the router rolls back first. `lock_timeout` turns
    that wait into an error here rather than a hang, so the test states the
    hazard instead of demonstrating it by never finishing.
    """
    run_id, project_id = committed
    store = CheckpointStore(factory)

    with factory() as holder:
        holder.execute(
            sa.update(ProcessingRun)
            .where(ProcessingRun.id == run_id)
            .values(error_message="held by the reconstruction")
        )
        # Not committed: the lock is held, exactly as inside `reconstruct`.
        with factory() as other:
            other.execute(sa.text("SET LOCAL lock_timeout = '750ms'"))
            with pytest.raises(sa.exc.OperationalError):
                other.execute(
                    sa.update(ProcessingRun)
                    .where(ProcessingRun.id == run_id)
                    .values(status=ProcessingRunStatus.FAILED)
                )
            other.rollback()
        holder.rollback()

    # Released, so the write the router makes after `rollback` goes straight
    # through.
    assert store.record_run_failed(
        run_id,
        error_message="refused",
        error_details={},
        project_id=project_id,
        restore_project_status=ProjectStatus.INPUTS_READY,
    )
