"""A refused draft survives the run that produced it, and is repaired later (F5).

**The failure this is written from.** A live ParcelPilot generation on
2026-10-25 (run `1259b43c-bc9c-4cbe-b927-78d1343f78f6`) made its first call,
got a complete 110-case suite back, parsed it against the request's own
contract, and was held at the quality gate by nine repairable problems. The
bounded repair went out to fix those nine and its connection dropped —
`ReadError`, classified `retryable_provider`. The run rolled back whole and
33,942 generated output tokens went with it; the next request would have paid
for the entire suite again to rediscover the same nine defects.

Nothing was wrong with the draft, the schema, the gates or the repair. What
was missing was durability: `app.flow.checkpoints` has kept reconstruction
batches across exactly this kind of interruption since M3, and the generation
stage had no equivalent.

These tests pin the behaviour end to end, against a committed project, because
surviving a rollback is the property under test and a rolled-back session
cannot demonstrate it. Every provider is a `FakeProvider`; nothing here
reaches a network.
"""

import uuid
from typing import Any

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings
from app.core.errors import LLMError, TraceabilityError
from app.flow.checkpoints import CheckpointStore
from app.models.artifact import TestCaseVersion as SuiteVersionRow
from app.testgen.drafts import (
    DRAFT_PURPOSE,
    draft_fingerprint,
    load_resumable_draft,
    save_rejected_draft,
)
from app.testgen.service import PURPOSE, REPAIR_PURPOSE, TestGenerationService
from tests.fakes import FakeProvider
from tests.test_flow_long_walkthrough import purge_project
from tests.testgen_fixtures import (
    seed_unapproved,
    suite_with_an_unsourced_case,
    valid_suite_payload,
)


def settings_for(**overrides: Any) -> Settings:
    return Settings(_env_file=None, testgen_max_gap_fill_passes=0, **overrides)


def transport_failure() -> LLMError:
    """The shape the real interruption had: no response, nothing repairable."""
    return LLMError(
        "could not connect to the provider",
        details={"provider": "gemini", "error_type": "ReadError"},
    )


def calls_of(service: TestGenerationService) -> list[Any]:
    return service.provider.calls  # type: ignore[attr-defined]


def purposes_of(service: TestGenerationService) -> list[str]:
    return [getattr(c, "purpose", "") for c in calls_of(service)]


class _StubApprovals:
    """The approval gate, answered from the committed flow version.

    **Why a stub rather than a real approval row.** `approval_records` is an
    append-only audit log enforced by a database trigger, so a committed
    approval can never be deleted and these tests would leave permanent rows
    in the shared database. The gate's *answer* is what generation depends on,
    not the row, so the row is not written: `FlowApprovalService` keeps its own
    coverage in `tests/test_flow_approval_service.py`, and nothing here is a
    claim about it.
    """

    def __init__(self, version_id: uuid.UUID, version_no: int, flow: Any) -> None:
        self._version_id = version_id
        self._version_no = version_no
        self._flow = flow

    def approved_flow(self, session: Session, *, project_id: uuid.UUID) -> Any:
        from types import SimpleNamespace

        return SimpleNamespace(
            id=self._version_id,
            version_no=self._version_no,
            flow=self._flow,
            artifact=self._flow.model_dump(mode="json"),
            approval=SimpleNamespace(id=uuid.uuid4()),
        )


@pytest.fixture
def committed(db_engine: Any):
    """A committed project with a flow, and the factory its store will use.

    The `db_session` fixture holds an open transaction on purpose, so a store
    writing on another session could not see anything it wrote — and durability
    across a rollback is exactly what these tests are about, so this commits.
    """
    factory = sessionmaker(bind=db_engine, expire_on_commit=False)
    with factory() as session:
        # Unapproved on purpose: the flow version is committed, and the gate
        # is answered by `_StubApprovals` so no append-only approval row is
        # written. See that class for why.
        seeded = seed_unapproved(session)
        session.commit()
    try:
        yield seeded, factory
    finally:
        _purge_chunks(factory, seeded.project_id)
        purge_project(factory, seeded.project_id)


def _purge_chunks(factory: Any, project_id: uuid.UUID) -> None:
    """Draft rows reference `processing_runs`, so they go first.

    `purge_project` deletes runs without knowing this stage writes chunks
    against them, so the foreign key would stop it. Nothing here touches
    `approval_records`: see `_StubApprovals` for why none is written.
    """
    from app.models.processing import ProcessingRun, ProcessingRunChunk

    with factory() as session:
        runs = list(
            session.execute(
                sa.select(ProcessingRun.id).where(ProcessingRun.project_id == project_id)
            ).scalars()
        )
        if runs:
            session.execute(
                sa.delete(ProcessingRunChunk).where(ProcessingRunChunk.processing_run_id.in_(runs))
            )
        session.commit()


def service_with_store(
    factory: Any, *responses: Any, seeded: Any = None, **overrides: Any
) -> TestGenerationService:
    service = TestGenerationService(
        provider=FakeProvider(*responses),
        settings=settings_for(**overrides),
        approvals=_StubApprovals(
            seeded.approved_version_id, seeded.approved_version_no, seeded.flow
        )
        if seeded is not None
        else None,
    )
    # The store the service would build from `app.db.SessionLocal`, pointed at
    # this test's engine instead. Same class, same transactions.
    service._checkpoint_store = CheckpointStore(factory)
    return service


def drafts_of(factory: Any, project_id: uuid.UUID) -> list[Any]:
    from app.models.processing import ProcessingRun, ProcessingRunChunk

    with factory() as session:
        return list(
            session.execute(
                sa.select(ProcessingRunChunk)
                .join(ProcessingRun, ProcessingRun.id == ProcessingRunChunk.processing_run_id)
                .where(ProcessingRun.project_id == project_id)
                .where(ProcessingRunChunk.purpose == DRAFT_PURPOSE)
            ).scalars()
        )


# --- 1. the draft survives the interruption ------------------------------------


def test_a_gate_rejection_saves_the_parsed_draft(committed: Any) -> None:
    seeded, factory = committed
    service = service_with_store(
        factory,
        suite_with_an_unsourced_case(seeded),
        transport_failure(),
        seeded=seeded,
    )

    with factory() as session, pytest.raises(LLMError, match="could not connect"):
        service.generate(session, project_id=seeded.project_id)

    rows = drafts_of(factory, seeded.project_id)
    assert len(rows) == 1, "the draft outlived the run that produced it"
    output = rows[0].output
    assert output["suite"]["qa"], "the whole parsed suite is kept"
    assert output["problems"], "and the problems that refused it"


def test_nothing_is_saved_when_no_draft_ever_parsed(committed: Any) -> None:
    """A response the provider refused produces no suite, so there is none to keep."""
    seeded, factory = committed
    service = service_with_store(factory, {"qa": "not a list"}, {"qa": "not a list"}, seeded=seeded)

    with factory() as session, pytest.raises(LLMError):
        service.generate(session, project_id=seeded.project_id)

    assert drafts_of(factory, seeded.project_id) == []


def test_an_interrupted_run_persists_no_suite(committed: Any) -> None:
    seeded, factory = committed
    service = service_with_store(
        factory, suite_with_an_unsourced_case(seeded), transport_failure(), seeded=seeded
    )

    with factory() as session, pytest.raises(LLMError):
        service.generate(session, project_id=seeded.project_id)

    with factory() as session:
        assert (
            session.execute(
                sa.select(sa.func.count())
                .select_from(SuiteVersionRow)
                .where(SuiteVersionRow.project_id == seeded.project_id)
            ).scalar_one()
            == 0
        ), "an interrupted repair leaves nothing falsely successful"


# --- 2. the next request repairs it instead of regenerating --------------------


def test_the_next_request_repairs_the_saved_draft(committed: Any) -> None:
    """The headline: one call, not two, and the initial generation is skipped."""
    seeded, factory = committed
    interrupted = service_with_store(
        factory, suite_with_an_unsourced_case(seeded), transport_failure(), seeded=seeded
    )
    with factory() as session, pytest.raises(LLMError):
        interrupted.generate(session, project_id=seeded.project_id)

    resumed = service_with_store(factory, valid_suite_payload(seeded), seeded=seeded)
    with factory() as session:
        response = resumed.generate(session, project_id=seeded.project_id)
        session.commit()

    assert purposes_of(resumed) == [REPAIR_PURPOSE], "straight to the repair"
    assert response.test_suite_version.version_no == 1
    with factory() as session:
        assert (
            session.execute(
                sa.select(sa.func.count())
                .select_from(SuiteVersionRow)
                .where(SuiteVersionRow.project_id == seeded.project_id)
            ).scalar_one()
            == 1
        )


def test_the_resumed_repair_is_told_what_was_wrong(committed: Any) -> None:
    seeded, factory = committed
    interrupted = service_with_store(
        factory, suite_with_an_unsourced_case(seeded), transport_failure(), seeded=seeded
    )
    with factory() as session, pytest.raises(LLMError):
        interrupted.generate(session, project_id=seeded.project_id)

    resumed = service_with_store(factory, valid_suite_payload(seeded), seeded=seeded)
    with factory() as session:
        resumed.generate(session, project_id=seeded.project_id)

    prompt = calls_of(resumed)[0].prompt
    assert "PREVIOUS ATTEMPT WAS REJECTED" in prompt
    assert "This is the test suite you returned last time" in prompt
    assert "missing_refs" in prompt or "source_refs" in prompt


def test_a_resumed_run_records_that_it_resumed(committed: Any) -> None:
    seeded, factory = committed
    interrupted = service_with_store(
        factory, suite_with_an_unsourced_case(seeded), transport_failure(), seeded=seeded
    )
    with factory() as session, pytest.raises(LLMError):
        interrupted.generate(session, project_id=seeded.project_id)

    resumed = service_with_store(factory, valid_suite_payload(seeded), seeded=seeded)
    with factory() as session:
        response = resumed.generate(session, project_id=seeded.project_id)
        session.commit()
        from app.models.processing import ProcessingRun

        run = session.get(ProcessingRun, response.processing_run_id)
        summary = run.input_summary or {}

    assert summary.get("resumed_from_draft") is True
    assert summary.get("draft_case_count", 0) > 0


def test_a_resumed_repair_that_fails_still_stops_at_the_bound(
    committed: Any,
) -> None:
    """Resuming spends the repair, it does not add one."""
    seeded, factory = committed
    interrupted = service_with_store(
        factory, suite_with_an_unsourced_case(seeded), transport_failure(), seeded=seeded
    )
    with factory() as session, pytest.raises(LLMError):
        interrupted.generate(session, project_id=seeded.project_id)

    resumed = service_with_store(factory, suite_with_an_unsourced_case(seeded), seeded=seeded)
    with factory() as session, pytest.raises(TraceabilityError):
        resumed.generate(session, project_id=seeded.project_id)

    assert len(calls_of(resumed)) == 1, "one call, then it stops"


# --- 3. a draft is never reused where it would answer a different question -----


def test_a_project_that_already_has_a_suite_does_not_resume(
    committed: Any,
) -> None:
    """A second request means "generate another version", not "repair the last"."""
    seeded, factory = committed
    first = service_with_store(factory, valid_suite_payload(seeded), seeded=seeded)
    with factory() as session:
        first.generate(session, project_id=seeded.project_id)
        session.commit()

    interrupted = service_with_store(
        factory, suite_with_an_unsourced_case(seeded), transport_failure(), seeded=seeded
    )
    with factory() as session, pytest.raises(LLMError):
        interrupted.generate(session, project_id=seeded.project_id)

    again = service_with_store(factory, valid_suite_payload(seeded), seeded=seeded)
    with factory() as session:
        again.generate(session, project_id=seeded.project_id)
        session.commit()

    assert purposes_of(again) == [PURPOSE], "a fresh generation, not a repair"


def test_resume_is_off_when_the_setting_is_off(committed: Any) -> None:
    seeded, factory = committed
    interrupted = service_with_store(
        factory,
        suite_with_an_unsourced_case(seeded),
        transport_failure(),
        seeded=seeded,
        testgen_resume_enabled=False,
    )
    with factory() as session, pytest.raises(LLMError):
        interrupted.generate(session, project_id=seeded.project_id)

    assert drafts_of(factory, seeded.project_id) == [], "nothing was even saved"

    after = service_with_store(
        factory,
        valid_suite_payload(seeded),
        seeded=seeded,
        testgen_resume_enabled=False,
    )
    with factory() as session:
        after.generate(session, project_id=seeded.project_id)
        session.commit()
    assert purposes_of(after) == [PURPOSE]


def test_a_saved_draft_is_not_resumed_when_repair_is_disabled(committed: Any) -> None:
    """R-R8: resuming is a repair call, so "no repair" means a fresh generation."""
    seeded, factory = committed
    interrupted = service_with_store(
        factory, suite_with_an_unsourced_case(seeded), transport_failure(), seeded=seeded
    )
    with factory() as session, pytest.raises(LLMError):
        interrupted.generate(session, project_id=seeded.project_id)
    assert drafts_of(factory, seeded.project_id), "a draft was saved"

    single = service_with_store(
        factory,
        valid_suite_payload(seeded),
        seeded=seeded,
        testgen_max_provider_calls_per_run=1,
        testgen_max_output_tokens_per_run=16_000,
    )
    with factory() as session:
        single.generate(session, project_id=seeded.project_id)
        session.commit()
    assert purposes_of(single) == [PURPOSE], "the initial call, not a repair"


# --- 4. the fingerprint, which decides all of the above ------------------------


def test_the_fingerprint_changes_with_every_fact_it_covers() -> None:
    base = {
        "flow_version_id": uuid.UUID("11111111-1111-1111-1111-111111111111"),
        "prompt_version": 22,
        "schema_fingerprint": "0e674dbe5ea4",
        "segment_ids": ["seg_a_0001", "seg_a_0002"],
    }
    original = draft_fingerprint(**base)

    assert draft_fingerprint(**base) == original, "stable for the same request"
    assert draft_fingerprint(**{**base, "prompt_version": 23}) != original
    assert draft_fingerprint(**{**base, "schema_fingerprint": "deadbeef0000"}) != original
    assert draft_fingerprint(**{**base, "segment_ids": ["seg_a_0001"]}) != original
    assert (
        draft_fingerprint(
            **{**base, "flow_version_id": uuid.UUID("22222222-2222-2222-2222-222222222222")}
        )
        != original
    )
    # Order and duplicates are not part of the question a catalogue asks.
    assert (
        draft_fingerprint(**{**base, "segment_ids": ["seg_a_0002", "seg_a_0001", "seg_a_0001"]})
        == original
    )


def test_a_draft_is_not_reused_under_another_fingerprint(committed: Any) -> None:
    seeded, factory = committed
    store = CheckpointStore(factory)
    with factory() as session:
        from app.models.processing import ProcessingRun

        run = ProcessingRun(project_id=seeded.project_id, status="failed")
        session.add(run)
        session.commit()
        run_id = run.id

    save_rejected_draft(
        store,
        run_id,
        fingerprint="aaaaaaaaaaaaaaaa",
        suite={"qa": [{"test_id": "QA-001"}], "developer": []},
        problems=["qa[0]: something"],
        segment_ids=list(seeded.segment_ids),
        prompt_version=22,
    )

    assert (
        load_resumable_draft(
            store, seeded.project_id, fingerprint="aaaaaaaaaaaaaaaa", prompt_version=22
        )
        is not None
    )
    assert (
        load_resumable_draft(
            store, seeded.project_id, fingerprint="bbbbbbbbbbbbbbbb", prompt_version=22
        )
        is None
    ), "a different request does not reuse it"
    assert (
        load_resumable_draft(
            store, seeded.project_id, fingerprint="aaaaaaaaaaaaaaaa", prompt_version=23
        )
        is None
    ), "nor does a different prompt version"


def test_a_draft_with_no_problems_is_not_resumable(committed: Any) -> None:
    """A repair prompt needs something to fix; a draft without findings is not one."""
    seeded, factory = committed
    store = CheckpointStore(factory)
    with factory() as session:
        from app.models.processing import ProcessingRun

        run = ProcessingRun(project_id=seeded.project_id, status="failed")
        session.add(run)
        session.commit()
        run_id = run.id

    save_rejected_draft(
        store,
        run_id,
        fingerprint="cccccccccccccccc",
        suite={"qa": [{"test_id": "QA-001"}], "developer": []},
        problems=[],
        segment_ids=list(seeded.segment_ids),
        prompt_version=22,
    )

    assert (
        load_resumable_draft(
            store, seeded.project_id, fingerprint="cccccccccccccccc", prompt_version=22
        )
        is None
    )


def test_saving_a_draft_never_raises() -> None:
    """Best-effort by contract: a diagnostic must not replace the failure."""

    class Broken:
        def record_completed(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("no database today")

    assert (
        save_rejected_draft(
            Broken(),
            uuid.uuid4(),
            fingerprint="d" * 16,
            suite={"qa": [{"test_id": "QA-001"}]},
            problems=["x"],
            segment_ids=["seg_a_0001"],
        )
        is False
    )
