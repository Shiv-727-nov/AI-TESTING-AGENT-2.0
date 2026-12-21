"""Flow reconstruction service tests (M3, step 6).

DB-backed: they run against the throwaway `<database>_test` database and roll
back after every test (see `tests/conftest.py`).

The provider seam is always a `FakeProvider`, so no API key, no network and no
vendor SDK import is involved — `tests/test_llm_base.py` asserts session-wide
that `anthropic` never reaches `sys.modules`.
"""

import json
import uuid
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.config import Settings
from app.core.errors import AppError, LLMError, TraceabilityError
from app.flow import service as flow_service_module
from app.flow.capture import CAPTURE_VERSION, RejectedAttempt, capture_filename
from app.flow.prompt import PROMPT_VERSION
from app.flow.schemas import ReconstructResponse, RunStatus
from app.flow.service import PURPOSE, REPAIR_PURPOSE, FlowReconstructionService
from app.flow.traceability import Origin
from app.llm.base import REPAIRABLE_OUTPUT
from app.models import (
    Document,
    FlowVersion,
    LLMCall,
    ProcessingRun,
    Project,
    SourceSegment,
)
from app.models.enums import (
    ArtifactOrigin,
    LLMCallStatus,
    ProcessingRunStatus,
    ProjectStatus,
)
from app.schemas.flow import Flow
from tests.fakes import FakeProvider
from tests.flow_fixtures import (
    ALLOWED_SEGMENT_IDS,
    DISTINCT_CITED,
    canonical_flow,
    flow_malformed_ref,
    flow_missing_refs,
    flow_unknown_ref,
    ingested_segments,
    segment_id,
    without_stage_provenance,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

#: Hex prefix is 7f3a91, matching the canonical fixture segment IDs.
DOC_ID = uuid.UUID("7f3a91cd-0000-4000-8000-000000000001")
SECOND_DOC_ID = uuid.UUID("a2b8c4ef-0000-4000-8000-000000000002")


def seed_document(
    session: Session,
    project_id: uuid.UUID,
    *,
    document_id: uuid.UUID = DOC_ID,
    doc_short_id: str = "7f3a91",
    filename: str = "login.txt",
) -> Document:
    """A document plus the segments the canonical flow cites."""
    document = Document(
        id=document_id,
        project_id=project_id,
        filename=filename,
        source_type="text",
        storage_path=f"inline://test/{filename}",
        metadata_={},
    )
    session.add(document)
    session.flush()

    for segment in ingested_segments(doc_short_id):
        session.add(
            SourceSegment(
                document_id=document.id,
                segment_id=segment.segment_id,
                text=segment.text,
                source_type=segment.source_type.value,
                page=segment.page,
                start_time=segment.start_time,
                end_time=segment.end_time,
                ordinal=segment.ordinal,
                metadata_=segment.metadata,
            )
        )
    session.flush()
    return document


@pytest.fixture(autouse=True)
def single_pass_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """This module is the **single-call** path's own suite, so it pins that path.

    `flow_staged_generation` now defaults to true: a single unrestricted
    response cannot constrain its own navigation references, and a live run was
    lost to exactly that. The single-call path is unchanged and still supported,
    and these tests are what hold it to its contract — `call.schema is Flow`,
    one provider call, one repair round — none of which describes a staged run.

    Pinned here, once, rather than at the eleven construction sites: a test that
    passes its own `Settings` still wins, and nothing about what this module
    asserts changes.
    """
    monkeypatch.setattr(
        flow_service_module,
        "get_settings",
        lambda: Settings(_env_file=None, flow_staged_generation=False),
    )


@pytest.fixture
def seeded(db_session: Session, project_id: uuid.UUID) -> uuid.UUID:
    seed_document(db_session, project_id)
    return project_id


def service(*responses: object, **kwargs: object) -> FlowReconstructionService:
    provider = (
        FakeProvider.always(responses[0]) if len(responses) == 1 else FakeProvider(*responses)
    )
    return FlowReconstructionService(provider=provider, **kwargs)  # type: ignore[arg-type]


def versions_of(session: Session, project_id: uuid.UUID) -> list[FlowVersion]:
    return list(
        session.execute(
            sa.select(FlowVersion)
            .where(FlowVersion.project_id == project_id)
            .order_by(FlowVersion.version_no)
        ).scalars()
    )


# --- 1. successful reconstruction --------------------------------------------------


def test_successful_reconstruction_returns_the_response_schema(
    db_session: Session, seeded: uuid.UUID
) -> None:
    result = service(canonical_flow()).reconstruct(db_session, project_id=seeded)

    assert isinstance(result, ReconstructResponse)
    assert result.status is RunStatus.SUCCEEDED
    assert result.flow_version.version_no == 1
    assert result.flow_version.is_current is True
    assert result.flow_version.origin is Origin.AI_GENERATED
    assert result.traceability.ok is True
    assert result.flow_version.screen_count == 2
    assert result.flow_version.cited_segment_count == DISTINCT_CITED


def test_reconstruction_persists_exactly_one_version(
    db_session: Session, seeded: uuid.UUID
) -> None:
    service(canonical_flow()).reconstruct(db_session, project_id=seeded)
    assert len(versions_of(db_session, seeded)) == 1


def test_response_exposes_no_orm_objects(db_session: Session, seeded: uuid.UUID) -> None:
    result = service(canonical_flow()).reconstruct(db_session, project_id=seeded)
    dumped = result.model_dump(mode="json")
    assert isinstance(dumped["flow_version"]["id"], str)
    assert isinstance(dumped["processing_run_id"], str)


# --- 2. segment ordering ------------------------------------------------------------


def test_segments_reach_the_prompt_in_deterministic_reading_order(
    db_session: Session, seeded: uuid.UUID
) -> None:
    provider = FakeProvider.always(canonical_flow())
    FlowReconstructionService(provider=provider).reconstruct(db_session, project_id=seeded)

    prompt = provider.calls[0].prompt
    positions = [prompt.index(f"[{segment_id(i)}]") for i in range(8)]
    assert positions == sorted(positions), "segments must appear in ordinal order"


def test_second_document_is_ordered_after_the_first(
    db_session: Session, project_id: uuid.UUID
) -> None:
    seed_document(db_session, project_id)
    seed_document(
        db_session,
        project_id,
        document_id=SECOND_DOC_ID,
        doc_short_id="a2b8c4",
        filename="checkout.txt",
    )
    provider = FakeProvider.always(canonical_flow())
    FlowReconstructionService(provider=provider).reconstruct(db_session, project_id=project_id)

    prompt = provider.calls[0].prompt
    assert prompt.index(f"[{segment_id(7)}]") < prompt.index(f"[{segment_id(0, 'a2b8c4')}]")


def test_documents_can_be_restricted_to_a_subset(
    db_session: Session, project_id: uuid.UUID
) -> None:
    seed_document(db_session, project_id)
    seed_document(
        db_session,
        project_id,
        document_id=SECOND_DOC_ID,
        doc_short_id="a2b8c4",
        filename="checkout.txt",
    )
    provider = FakeProvider.always(canonical_flow())
    FlowReconstructionService(provider=provider).reconstruct(
        db_session, project_id=project_id, document_ids=[DOC_ID]
    )

    prompt = provider.calls[0].prompt
    assert f"[{segment_id(0, 'a2b8c4')}]" not in prompt


# --- 3. provider invocation ------------------------------------------------------------


def test_provider_is_called_once_with_the_flow_schema(
    db_session: Session, seeded: uuid.UUID
) -> None:
    provider = FakeProvider.always(canonical_flow())
    FlowReconstructionService(provider=provider).reconstruct(db_session, project_id=seeded)

    assert provider.call_count == 1
    call = provider.calls[0]
    assert call.schema is Flow
    assert call.purpose == PURPOSE
    assert call.system is not None and "source_refs" in call.system


def test_prompt_carries_the_project_and_website_context(
    db_session: Session, seeded: uuid.UUID
) -> None:
    provider = FakeProvider.always(canonical_flow())
    FlowReconstructionService(provider=provider).reconstruct(db_session, project_id=seeded)

    project = db_session.get(Project, seeded)
    assert project is not None
    assert project.name in provider.calls[0].prompt


# --- 4/5. Flow and traceability validation ------------------------------------------------


def test_non_flow_output_is_rejected(db_session: Session, seeded: uuid.UUID) -> None:
    from pydantic import BaseModel

    class NotAFlow(BaseModel):
        value: str

    with pytest.raises(LLMError, match="not a Flow"):
        service(NotAFlow(value="x")).reconstruct(db_session, project_id=seeded)


def test_traceability_is_validated_against_the_projects_segments(
    db_session: Session, seeded: uuid.UUID
) -> None:
    result = service(canonical_flow()).reconstruct(db_session, project_id=seeded)
    assert set(result.traceability.cited_segment_ids) == set(ALLOWED_SEGMENT_IDS)
    assert result.traceability.coverage.segment_coverage == 1.0


# --- 6. invalid traceability does not persist ------------------------------------------------


@pytest.mark.parametrize("builder", [flow_missing_refs, flow_unknown_ref])
def test_traceability_failure_persists_no_flow_version(
    db_session: Session, seeded: uuid.UUID, builder: object
) -> None:
    with pytest.raises(TraceabilityError) as exc:
        service(builder()).reconstruct(db_session, project_id=seeded)  # type: ignore[operator]

    assert versions_of(db_session, seeded) == []
    assert exc.value.details["problem_count"] >= 1


def test_traceability_failure_preserves_diagnostics(db_session: Session, seeded: uuid.UUID) -> None:
    with pytest.raises(TraceabilityError) as exc:
        service(flow_missing_refs()).reconstruct(db_session, project_id=seeded)

    problem = exc.value.details["problems"][0]
    assert problem["kind"] == "missing_refs"
    assert problem["path"] == "screens[0].elements[1]"


def test_a_flow_citing_another_projects_segments_is_rejected(
    db_session: Session, seeded: uuid.UUID
) -> None:
    with pytest.raises(TraceabilityError):
        service(flow_unknown_ref(ordinal=99)).reconstruct(db_session, project_id=seeded)
    assert versions_of(db_session, seeded) == []


# --- 7/8. the stored artifact -------------------------------------------------------------------


def test_artifact_is_exactly_the_flow_dump(db_session: Session, seeded: uuid.UUID) -> None:
    flow = canonical_flow()
    result = service(flow).reconstruct(db_session, project_id=seeded)

    row = db_session.get(FlowVersion, result.flow_version.id)
    assert row is not None
    # Exactly the dump, apart from the stage history the run records on each
    # citation — persistence itself still adds no envelope and no metadata.
    assert without_stage_provenance(row.artifact) == without_stage_provenance(flow.model_dump())
    assert set(row.artifact) == set(flow.model_dump()), "no extra top-level keys"


def test_artifact_stores_no_envelope_or_metadata(db_session: Session, seeded: uuid.UUID) -> None:
    result = service(canonical_flow()).reconstruct(db_session, project_id=seeded)
    artifact = db_session.get(FlowVersion, result.flow_version.id).artifact

    assert set(artifact) == set(Flow.model_fields)
    for forbidden in ("flow", "traceability", "metadata", "llm", "usage", "processing_run"):
        assert forbidden not in artifact


def test_artifact_round_trips_through_the_flow_contract(
    db_session: Session, seeded: uuid.UUID
) -> None:
    result = service(canonical_flow()).reconstruct(db_session, project_id=seeded)
    artifact = db_session.get(FlowVersion, result.flow_version.id).artifact
    # Round-trips exactly: re-parsing and re-dumping is a fixed point, which is
    # the property this test is about. Equality with the fixture holds once the
    # run's own stage history is set aside.
    assert Flow.model_validate(artifact).model_dump() == artifact
    assert Flow.model_validate(without_stage_provenance(artifact)) == canonical_flow()


# --- 9/10/11. version numbering and promotion ------------------------------------------------------


def test_version_numbers_increment_and_chain(db_session: Session, seeded: uuid.UUID) -> None:
    reconstruct = service(canonical_flow()).reconstruct
    first = reconstruct(db_session, project_id=seeded)
    second = reconstruct(db_session, project_id=seeded)

    assert (first.flow_version.version_no, second.flow_version.version_no) == (1, 2)
    assert first.flow_version.parent_version_id is None
    assert second.flow_version.parent_version_id == first.flow_version.id


def test_only_the_newest_version_is_current(db_session: Session, seeded: uuid.UUID) -> None:
    reconstruct = service(canonical_flow()).reconstruct
    first = reconstruct(db_session, project_id=seeded)
    second = reconstruct(db_session, project_id=seeded)

    rows = {row.id: row for row in versions_of(db_session, seeded)}
    assert rows[first.flow_version.id].is_current is False
    assert rows[second.flow_version.id].is_current is True
    assert sum(row.is_current for row in rows.values()) == 1


def test_promotion_respects_the_partial_unique_index(
    db_session: Session, seeded: uuid.UUID
) -> None:
    """Three runs in a row must never leave two current rows behind."""
    reconstruct = service(canonical_flow()).reconstruct
    for _ in range(3):
        reconstruct(db_session, project_id=seeded)

    current = db_session.execute(
        sa.select(sa.func.count())
        .select_from(FlowVersion.__table__)
        .where(FlowVersion.project_id == seeded, FlowVersion.is_current)
    ).scalar_one()
    assert current == 1


def test_origin_and_created_by_are_recorded(db_session: Session, seeded: uuid.UUID) -> None:
    result = service(canonical_flow()).reconstruct(db_session, project_id=seeded)
    row = db_session.get(FlowVersion, result.flow_version.id)

    assert row.origin is ArtifactOrigin.AI_GENERATED
    assert row.created_by.startswith("ai:")
    assert row.created_at is not None


def test_created_by_can_be_supplied(db_session: Session, seeded: uuid.UUID) -> None:
    result = service(canonical_flow()).reconstruct(
        db_session, project_id=seeded, created_by="reviewer@example.com"
    )
    # R-27: the model is the author; the person who asked is kept beside it.
    expected = "ai:" + result.flow_version.created_by.split(":", 1)[1]
    assert result.flow_version.created_by == expected
    assert expected.endswith("(requested by reviewer@example.com)")
    row = db_session.get(FlowVersion, result.flow_version.id)
    assert row.created_by == expected


# --- 12. the service never commits ---------------------------------------------------------------


def test_service_does_not_commit(db_session: Session, seeded: uuid.UUID) -> None:
    def boom() -> None:
        raise AssertionError("the service must not commit; the caller owns the transaction")

    db_session.commit = boom  # type: ignore[method-assign]
    service(canonical_flow()).reconstruct(db_session, project_id=seeded)


def test_the_service_commits_only_to_make_a_batched_run_resumable() -> None:
    """The caller owns the transaction, with exactly one documented exception.

    The rule was "the service never commits", and for every path that produces
    a flow in one pass it still is: `test_the_service_never_commits` above
    replaces `commit` with a raise and reconstructs successfully.

    The exception is a batched path, for a source too long for one call. Its
    per-batch checkpoints live in `processing_run_chunks`, which references
    `processing_runs.id`, and they are written on a session of their own —
    because a checkpoint written on the reconstruction's session would be rolled
    back with it, which is the whole failure durable checkpointing exists to
    fix. So the run row has to be committed before its batches execute, and that
    is the one commit this module is allowed to make.

    There are now two such paths — a long capture and a long document — and they
    share the one commit through `_resumable_store` rather than each making
    their own, which is what keeps the count at one.

    Pinned by *count* rather than forbidden outright, so an accidental commit
    anywhere else in the module still fails this test. The count is over the
    literal call text, docstrings included, so prose here and in the service
    avoids spelling it.
    """
    source = (PROJECT_ROOT / "app" / "flow" / "service.py").read_text(encoding="utf-8")

    assert source.count(".commit()") == 1, "exactly one commit, and it is the documented one"
    assert source.count("session.commit()") == 1
    # And it is the one in the batched path, next to the reason for it.
    before = source.split("session.commit()")[0]
    assert "_generate_batched_flow" in before, "the commit is inside the batched path"
    assert "durable checkpointing needs" in before, "and its reason is recorded there"


# --- 13/14. failure propagation ---------------------------------------------------------------------


def test_llm_failure_propagates_and_persists_nothing(
    db_session: Session, seeded: uuid.UUID
) -> None:
    with pytest.raises(LLMError, match="upstream exploded"):
        service(LLMError("upstream exploded")).reconstruct(db_session, project_id=seeded)
    assert versions_of(db_session, seeded) == []


def test_unvalidatable_provider_output_propagates_as_llm_error(
    db_session: Session, seeded: uuid.UUID
) -> None:
    """A dict that is not a Flow fails at the provider boundary."""
    with pytest.raises(LLMError, match="did not validate"):
        service({"not": "a flow"}).reconstruct(db_session, project_id=seeded)
    assert versions_of(db_session, seeded) == []


def test_project_without_segments_raises_before_calling_the_provider(
    db_session: Session, project_id: uuid.UUID
) -> None:
    provider = FakeProvider.always(canonical_flow())
    with pytest.raises(AppError, match="no source segments"):
        FlowReconstructionService(provider=provider).reconstruct(db_session, project_id=project_id)
    assert provider.call_count == 0


def test_unknown_project_is_rejected(db_session: Session) -> None:
    with pytest.raises(ValueError, match="does not exist"):
        service(canonical_flow()).reconstruct(db_session, project_id=uuid.uuid4())


def test_document_from_another_project_is_rejected(db_session: Session, seeded: uuid.UUID) -> None:
    with pytest.raises(ValueError, match="do not belong to project"):
        service(canonical_flow()).reconstruct(
            db_session, project_id=seeded, document_ids=[uuid.uuid4()]
        )


def test_over_budget_catalogue_fails_loudly(db_session: Session, seeded: uuid.UUID) -> None:
    provider = FakeProvider.always(canonical_flow())
    with pytest.raises(AppError, match="too many source segments"):
        FlowReconstructionService(provider=provider, max_segments=3).reconstruct(
            db_session, project_id=seeded
        )
    assert provider.call_count == 0


# --- 16. processing run and llm_calls metadata ----------------------------------------------------------


def test_processing_run_records_the_reconstruction(db_session: Session, seeded: uuid.UUID) -> None:
    result = service(canonical_flow()).reconstruct(db_session, project_id=seeded)

    run = db_session.get(ProcessingRun, result.processing_run_id)
    assert run is not None
    assert run.status is ProcessingRunStatus.SUCCEEDED
    assert run.flow_version_id == result.flow_version.id
    assert run.started_at is not None and run.completed_at is not None
    assert run.input_summary["segment_count"] == 8
    assert run.input_summary["document_count"] == 1


def test_processing_run_links_its_documents(db_session: Session, seeded: uuid.UUID) -> None:
    result = service(canonical_flow()).reconstruct(db_session, project_id=seeded)
    run = db_session.get(ProcessingRun, result.processing_run_id)
    assert [document.id for document in run.documents] == [DOC_ID]


def test_project_status_moves_to_flow_review(db_session: Session, seeded: uuid.UUID) -> None:
    service(canonical_flow()).reconstruct(db_session, project_id=seeded)
    assert db_session.get(Project, seeded).status is ProjectStatus.FLOW_REVIEW


def test_llm_call_is_audited_without_prompt_or_output(
    db_session: Session, seeded: uuid.UUID
) -> None:
    result = service(canonical_flow()).reconstruct(db_session, project_id=seeded)

    call = db_session.execute(
        sa.select(LLMCall).where(LLMCall.processing_run_id == result.processing_run_id)
    ).scalar_one()

    assert call.provider == "fake" and call.purpose == PURPOSE
    assert call.input_tokens == 1200 and call.output_tokens == 850
    assert call.latency_ms == 42
    assert call.response_metadata["usage"]["cache_read_input_tokens"] == 64
    assert call.request_metadata["prompt_version"] == PROMPT_VERSION

    serialized = f"{call.request_metadata}{call.response_metadata}"
    assert "Login Screen" not in serialized, "source text must not reach the audit log"
    assert "SOURCE SEGMENTS" not in serialized, "the prompt must not reach the audit log"


def test_llm_metadata_is_not_duplicated_in_the_artifact(
    db_session: Session, seeded: uuid.UUID
) -> None:
    result = service(canonical_flow()).reconstruct(db_session, project_id=seeded)
    artifact = db_session.get(FlowVersion, result.flow_version.id).artifact
    assert "usage" not in artifact and "provider" not in artifact


# --- 17. version conflicts surface from the database -------------------------------------------------------


def test_duplicate_version_number_is_rejected_by_the_database(
    db_session: Session, seeded: uuid.UUID
) -> None:
    """Concurrency is left to the existing constraint, by design."""
    result = service(canonical_flow()).reconstruct(db_session, project_id=seeded)
    row = db_session.get(FlowVersion, result.flow_version.id)

    # Confined to a SAVEPOINT so the expected IntegrityError does not poison
    # the surrounding transaction the fixture still has to roll back.
    savepoint = db_session.begin_nested()
    db_session.add(
        FlowVersion(
            project_id=seeded,
            version_no=row.version_no,
            origin=ArtifactOrigin.AI_GENERATED,
            artifact=canonical_flow().model_dump(mode="json"),
            created_by="ai:duplicate",
            is_current=False,
        )
    )
    with pytest.raises(IntegrityError):
        db_session.flush()
    savepoint.rollback()


# --- bounded repair (step 9) --------------------------------------------------------


def repair_service(*responses: object, attempts: int = 1) -> FlowReconstructionService:
    """A service with a strictly-scripted provider and a repair bound.

    `FakeProvider(*responses)` raises on an unscripted call, so "exactly N
    provider calls" is enforced by the fake rather than merely asserted.
    """
    return FlowReconstructionService(
        provider=FakeProvider(*responses),
        settings=Settings(
            _env_file=None,
            flow_repair_attempts=attempts,
            flow_staged_generation=False,
        ),
    )


def bad_output(
    message: str = "provider output did not match the requested schema",
    *,
    raw_output: str | None = None,
) -> LLMError:
    """An LLMError the provider marked as the model's fault.

    `raw_output` mirrors what a real provider attaches when the *output* was
    rejected — deliberately outside `details`, so it never reaches storage.
    """
    return LLMError(
        message,
        details={
            "provider": "fake",
            "model": "fake-model-1",
            REPAIRABLE_OUTPUT: True,
            "output_problems": [
                {"path": "screens.0.screen_id", "type": "missing", "message": "Field required"}
            ],
        },
        raw_output=raw_output,
    )


def infrastructure_failure() -> LLMError:
    """An LLMError with no repairable marker, as _as_llm_error produces."""
    return LLMError(
        "provider rate limit exceeded",
        details={"provider": "fake", "model": "fake-model-1", "status_code": 429},
    )


def calls_of(service: FlowReconstructionService) -> list[object]:
    return service.provider.calls  # type: ignore[attr-defined]


# 1 / 14 / 15. repair disabled


def test_repair_disabled_makes_exactly_one_call(db_session: Session, seeded: uuid.UUID) -> None:
    service = repair_service(flow_missing_refs(), attempts=0)
    with pytest.raises(TraceabilityError):
        service.reconstruct(db_session, project_id=seeded)

    assert len(calls_of(service)) == 1
    assert versions_of(db_session, seeded) == []


def test_repair_disabled_propagates_bad_output(db_session: Session, seeded: uuid.UUID) -> None:
    service = repair_service(bad_output(), attempts=0)
    with pytest.raises(LLMError, match="did not match the requested schema"):
        service.reconstruct(db_session, project_id=seeded)

    assert len(calls_of(service)) == 1
    assert versions_of(db_session, seeded) == []


def test_single_pass_success_is_unchanged_when_repair_is_disabled(
    db_session: Session, seeded: uuid.UUID
) -> None:
    service = repair_service(canonical_flow(), attempts=0)
    result = service.reconstruct(db_session, project_id=seeded)

    assert len(calls_of(service)) == 1
    assert result.flow_version.version_no == 1
    assert result.traceability.ok is True


# 2 / 3. one repair allowed, traceability failure repaired


def test_repair_after_traceability_failure_succeeds(db_session: Session, seeded: uuid.UUID) -> None:
    service = repair_service(flow_missing_refs(), canonical_flow(), attempts=1)
    result = service.reconstruct(db_session, project_id=seeded)

    assert len(calls_of(service)) == 2
    assert result.traceability.ok is True
    assert result.flow_version.is_current is True

    rows = versions_of(db_session, seeded)
    assert len(rows) == 1
    # Equal apart from the stage history a real run records and a fixture
    # cannot. The run's own provenance is asserted separately.
    assert without_stage_provenance(rows[0].artifact) == without_stage_provenance(
        canonical_flow().model_dump()
    )
    assert all(
        ref["asserted_by"] == [PURPOSE]
        for screen in rows[0].artifact["screens"]
        for ref in screen["source_refs"]
    ), "the single-pass stage asserted every citation"


# 4. repair after a provider-side output validation failure


def test_repair_after_invalid_output_succeeds(db_session: Session, seeded: uuid.UUID) -> None:
    service = repair_service(bad_output(), canonical_flow(), attempts=1)
    result = service.reconstruct(db_session, project_id=seeded)

    assert len(calls_of(service)) == 2
    assert result.flow_version.version_no == 1


def test_repair_after_non_flow_output_succeeds(db_session: Session, seeded: uuid.UUID) -> None:
    """The service's own defensive check is an output problem too."""
    from pydantic import BaseModel

    class NotAFlow(BaseModel):
        value: str

    service = repair_service(NotAFlow(value="x"), canonical_flow(), attempts=1)
    assert service.reconstruct(db_session, project_id=seeded).traceability.ok is True
    assert len(calls_of(service)) == 2


# 5 / 10 / 13. repair still fails


def test_repair_exhausted_raises_and_persists_nothing(
    db_session: Session, seeded: uuid.UUID
) -> None:
    service = repair_service(flow_missing_refs(), flow_unknown_ref(), attempts=1)
    with pytest.raises(TraceabilityError) as exc:
        service.reconstruct(db_session, project_id=seeded)

    assert len(calls_of(service)) == 2, "never more than attempts + 1"
    assert versions_of(db_session, seeded) == []
    assert exc.value.details["problems"][0]["kind"] == "unknown_segment"


def test_attempt_bound_is_honoured_for_larger_values(
    db_session: Session, seeded: uuid.UUID
) -> None:
    service = repair_service(
        flow_missing_refs(), flow_missing_refs(), flow_missing_refs(), attempts=2
    )
    with pytest.raises(TraceabilityError):
        service.reconstruct(db_session, project_id=seeded)
    assert len(calls_of(service)) == 3


def test_repair_can_succeed_on_the_last_allowed_attempt(
    db_session: Session, seeded: uuid.UUID
) -> None:
    service = repair_service(flow_missing_refs(), flow_unknown_ref(), canonical_flow(), attempts=2)
    assert service.reconstruct(db_session, project_id=seeded).traceability.ok is True
    assert len(calls_of(service)) == 3


# 6. infrastructure failures are never repaired


def test_infrastructure_failure_does_not_trigger_repair(
    db_session: Session, seeded: uuid.UUID
) -> None:
    service = repair_service(infrastructure_failure(), canonical_flow(), attempts=1)
    with pytest.raises(LLMError, match="rate limit"):
        service.reconstruct(db_session, project_id=seeded)

    assert len(calls_of(service)) == 1, "a rate limit must not be re-asked"
    assert versions_of(db_session, seeded) == []


@pytest.mark.parametrize("stop_reason", ["refusal", "max_tokens"])
def test_refusal_and_truncation_are_not_repaired(
    db_session: Session, seeded: uuid.UUID, stop_reason: str
) -> None:
    failure = LLMError(
        f"provider {stop_reason}", details={"provider": "fake", "stop_reason": stop_reason}
    )
    service = repair_service(failure, canonical_flow(), attempts=1)
    with pytest.raises(LLMError):
        service.reconstruct(db_session, project_id=seeded)
    assert len(calls_of(service)) == 1


# 7 / 8. the repair prompt


def test_repair_prompt_carries_the_structured_problems(
    db_session: Session, seeded: uuid.UUID
) -> None:
    service = repair_service(flow_missing_refs(), canonical_flow(), attempts=1)
    service.reconstruct(db_session, project_id=seeded)

    repair_prompt = calls_of(service)[1].prompt  # type: ignore[attr-defined]
    assert "PREVIOUS ATTEMPT WAS REJECTED" in repair_prompt
    assert "screens[0].elements[1]: missing_refs" in repair_prompt
    assert "CORRECT IT" in repair_prompt


def test_repair_prompt_includes_the_rejected_flow(db_session: Session, seeded: uuid.UUID) -> None:
    service = repair_service(flow_missing_refs(), canonical_flow(), attempts=1)
    service.reconstruct(db_session, project_id=seeded)

    repair_prompt = calls_of(service)[1].prompt  # type: ignore[attr-defined]
    assert '"screen_id": "login"' in repair_prompt, "paths must resolve to a visible artifact"


def test_repair_prompt_omits_the_flow_when_none_was_produced(
    db_session: Session, seeded: uuid.UUID
) -> None:
    service = repair_service(bad_output(), canonical_flow(), attempts=1)
    service.reconstruct(db_session, project_id=seeded)

    repair_prompt = calls_of(service)[1].prompt  # type: ignore[attr-defined]
    assert "This is the flow you returned last time" not in repair_prompt
    assert "screens.0.screen_id: missing — Field required" in repair_prompt


# 7b. a schema failure produces no Flow, so the provider's rejected text stands in.
# These exercise `_previous_flow_json` directly: pure, no database, no provider.

DANGLING = json.dumps(
    {
        "name": "Checkout",
        "screens": [{"screen_id": "login-screen", "name": "Login"}],
        "navigation": [{"from_screen_id": "login-screen", "action_id": "click-login"}],
    }
)


def previous_json(rejected: object, exc: object) -> str | None:
    return FlowReconstructionService._previous_flow_json(rejected, exc)  # type: ignore[arg-type]


def test_a_schema_failure_falls_back_to_the_providers_rejected_text() -> None:
    rendered = previous_json(None, bad_output(raw_output=DANGLING))
    assert rendered is not None
    assert '"action_id": "click-login"' in rendered
    assert '"screen_id": "login-screen"' in rendered


def test_the_rejected_text_is_reindented_for_the_prompt() -> None:
    rendered = previous_json(None, bad_output(raw_output=DANGLING))
    assert rendered is not None and rendered.startswith("{\n  ")


def test_unparseable_rejected_text_is_passed_through_verbatim() -> None:
    """The invalid-JSON case: the malformed text is what needs correcting."""
    assert previous_json(None, bad_output(raw_output='{"value": ')) == '{"value": '


def test_a_parsed_flow_still_wins_over_the_rejected_text() -> None:
    """Traceability failures are unchanged: they always had an artifact."""
    rendered = previous_json(canonical_flow(), bad_output(raw_output=DANGLING))
    assert rendered is not None
    assert '"screen_id": "login"' in rendered
    assert "click-login" not in rendered


def test_no_flow_and_no_rejected_text_stays_none() -> None:
    assert previous_json(None, bad_output()) is None
    assert previous_json(None, bad_output(raw_output="   ")) is None


def test_a_traceability_error_has_no_rejected_text_attribute() -> None:
    """`getattr` guards the one error type that never carries output."""
    assert previous_json(None, TraceabilityError("nope", details={})) is None


def test_repair_prompt_includes_the_rejected_text_end_to_end(
    db_session: Session, seeded: uuid.UUID
) -> None:
    """The regression this change exists for: a dangling action_id, repaired."""
    service = repair_service(bad_output(raw_output=DANGLING), canonical_flow(), attempts=1)
    service.reconstruct(db_session, project_id=seeded)

    repair_prompt = calls_of(service)[1].prompt  # type: ignore[attr-defined]
    assert "This is the flow you returned last time" in repair_prompt
    assert '"action_id": "click-login"' in repair_prompt
    assert "CORRECT IT" in repair_prompt


def test_the_rejected_text_is_never_audited(db_session: Session, seeded: uuid.UUID) -> None:
    """It reaches the prompt and nothing else — not llm_calls, not the run."""
    marker = json.dumps({"screens": [{"screen_id": "marker-7b21e4"}]})
    service = repair_service(bad_output(raw_output=marker), canonical_flow(), attempts=1)
    result = service.reconstruct(db_session, project_id=seeded)

    rows = list(
        db_session.execute(
            sa.select(LLMCall).where(LLMCall.processing_run_id == result.processing_run_id)
        ).scalars()
    )
    for row in rows:
        assert "marker-7b21e4" not in json.dumps(row.request_metadata)
        assert "marker-7b21e4" not in json.dumps(row.response_metadata)
        assert "marker-7b21e4" not in (row.error_message or "")

    run = db_session.get(ProcessingRun, result.processing_run_id)
    assert run is not None
    assert "marker-7b21e4" not in json.dumps(run.input_summary)
    assert "marker-7b21e4" not in json.dumps(run.error_details or {})


def test_repair_prompt_leaks_no_secrets_or_tracebacks(
    db_session: Session, seeded: uuid.UUID
) -> None:
    service = repair_service(flow_missing_refs(), canonical_flow(), attempts=1)
    service.reconstruct(db_session, project_id=seeded)

    repair_prompt = calls_of(service)[1].prompt  # type: ignore[attr-defined]
    assert "sk-ant" not in repair_prompt
    assert "Traceback" not in repair_prompt
    assert "LLMError(" not in repair_prompt


def test_repair_prompt_keeps_the_catalogue_and_system_rules(
    db_session: Session, seeded: uuid.UUID
) -> None:
    service = repair_service(flow_missing_refs(), canonical_flow(), attempts=1)
    service.reconstruct(db_session, project_id=seeded)

    repair_call = calls_of(service)[1]
    assert f"[{segment_id(0)}]" in repair_call.prompt  # type: ignore[attr-defined]
    assert repair_call.system == calls_of(service)[0].system  # type: ignore[attr-defined]


def test_repair_call_uses_the_repair_purpose(db_session: Session, seeded: uuid.UUID) -> None:
    service = repair_service(flow_missing_refs(), canonical_flow(), attempts=1)
    service.reconstruct(db_session, project_id=seeded)

    purposes = [call.purpose for call in calls_of(service)]  # type: ignore[attr-defined]
    assert purposes == [PURPOSE, REPAIR_PURPOSE]


# 9. the repaired output goes through the same pipeline


def test_repaired_output_is_revalidated(db_session: Session, seeded: uuid.UUID) -> None:
    """A second invalid flow is rejected exactly like the first."""
    service = repair_service(flow_missing_refs(), flow_malformed_ref(), attempts=1)
    with pytest.raises(TraceabilityError) as exc:
        service.reconstruct(db_session, project_id=seeded)
    assert exc.value.details["problems"][0]["kind"] == "malformed_segment_id"


# 11 / 12. transactions and audit


def test_repair_does_not_commit(db_session: Session, seeded: uuid.UUID) -> None:
    def boom() -> None:
        raise AssertionError("the service must not commit, even while repairing")

    db_session.commit = boom  # type: ignore[method-assign]
    repair_service(flow_missing_refs(), canonical_flow(), attempts=1).reconstruct(
        db_session, project_id=seeded
    )


def test_both_provider_calls_are_audited(db_session: Session, seeded: uuid.UUID) -> None:
    result = repair_service(flow_missing_refs(), canonical_flow(), attempts=1).reconstruct(
        db_session, project_id=seeded
    )

    calls = list(
        db_session.execute(
            sa.select(LLMCall)
            .where(LLMCall.processing_run_id == result.processing_run_id)
            .order_by(LLMCall.created_at, LLMCall.purpose)
        ).scalars()
    )
    assert {call.purpose for call in calls} == {PURPOSE, REPAIR_PURPOSE}
    assert all(call.status is LLMCallStatus.SUCCEEDED for call in calls)
    assert {call.request_metadata["attempt"] for call in calls} == {0, 1}


def test_a_failed_provider_call_is_audited_as_failed(
    db_session: Session, seeded: uuid.UUID
) -> None:
    result = repair_service(bad_output(), canonical_flow(), attempts=1).reconstruct(
        db_session, project_id=seeded
    )

    failed = db_session.execute(
        sa.select(LLMCall).where(
            LLMCall.processing_run_id == result.processing_run_id,
            LLMCall.status == LLMCallStatus.FAILED,
        )
    ).scalar_one()
    assert failed.purpose == PURPOSE
    assert failed.error_message == "provider output did not match the requested schema"
    assert "Traceback" not in (failed.error_message or "")


def test_run_records_how_many_provider_calls_were_made(
    db_session: Session, seeded: uuid.UUID
) -> None:
    result = repair_service(flow_missing_refs(), canonical_flow(), attempts=1).reconstruct(
        db_session, project_id=seeded
    )
    run = db_session.get(ProcessingRun, result.processing_run_id)
    assert run.input_summary["provider_calls"] == 2
    assert run.input_summary["max_repair_attempts"] == 1


def test_repair_metadata_never_reaches_the_artifact(db_session: Session, seeded: uuid.UUID) -> None:
    result = repair_service(flow_missing_refs(), canonical_flow(), attempts=1).reconstruct(
        db_session, project_id=seeded
    )
    artifact = db_session.get(FlowVersion, result.flow_version.id).artifact

    assert set(artifact) == set(Flow.model_fields)
    for forbidden in ("repair", "attempt", "problems", "traceability"):
        assert forbidden not in artifact


# --- rejected-output capture (diagnostics) ------------------------------------------
#
# Off by default. When a capture directory is configured, every rejected
# attempt is written to a local file so a failure can be diagnosed from the
# artifact rather than from its exception message. Nothing here may reach the
# database, and a capture that fails must never replace the original error.


def capture_service(
    *responses: object, capture_dir: Path | None, attempts: int = 0
) -> FlowReconstructionService:
    return FlowReconstructionService(
        provider=FakeProvider(*responses),
        settings=Settings(
            _env_file=None,
            flow_staged_generation=False,
            flow_repair_attempts=attempts,
            flow_debug_capture_dir=str(capture_dir) if capture_dir else None,
        ),
    )


def captures_in(directory: Path) -> list[dict[str, Any]]:
    return [
        json.loads(path.read_text(encoding="utf-8")) for path in sorted(directory.glob("*.json"))
    ]


def test_capture_is_off_by_default() -> None:
    assert Settings(_env_file=None).flow_debug_capture_dir is None
    assert Settings(_env_file=None).flow_debug_capture_path is None


def test_disabled_capture_writes_no_file(
    db_session: Session, seeded: uuid.UUID, tmp_path: Path
) -> None:
    service = capture_service(flow_missing_refs(), capture_dir=None)
    with pytest.raises(TraceabilityError):
        service.reconstruct(db_session, project_id=seeded)

    assert list(tmp_path.iterdir()) == []


def test_a_traceability_failure_captures_the_rejected_flow(
    db_session: Session, seeded: uuid.UUID, tmp_path: Path
) -> None:
    service = capture_service(flow_missing_refs(), capture_dir=tmp_path)
    with pytest.raises(TraceabilityError):
        service.reconstruct(db_session, project_id=seeded)

    written = captures_in(tmp_path)
    assert len(written) == 1
    assert written[0]["rejected_flow"]["screens"][0]["screen_id"] == "login"
    assert written[0]["error"]["type"] == "TraceabilityError"
    assert written[0]["error"]["problems"][0]["kind"] == "missing_refs"


def test_a_schema_failure_captures_the_raw_output(
    db_session: Session, seeded: uuid.UUID, tmp_path: Path
) -> None:
    """The case with no parsed artifact — the whole reason capture exists."""
    raw = json.dumps({"navigation": [{"action_id": "click-login"}]})
    service = capture_service(bad_output(raw_output=raw), capture_dir=tmp_path)
    with pytest.raises(LLMError):
        service.reconstruct(db_session, project_id=seeded)

    written = captures_in(tmp_path)
    assert len(written) == 1
    assert written[0]["raw_output"] == raw
    assert written[0]["rejected_flow"] is None
    assert written[0]["error"]["problems"][0]["path"] == "screens.0.screen_id"


def test_capture_identifies_the_attempt_and_model(
    db_session: Session, seeded: uuid.UUID, tmp_path: Path
) -> None:
    service = capture_service(flow_missing_refs(), capture_dir=tmp_path)
    with pytest.raises(TraceabilityError):
        service.reconstruct(db_session, project_id=seeded)

    document = captures_in(tmp_path)[0]
    assert document["project_id"] == str(seeded)
    assert uuid.UUID(document["run_id"])
    assert document["attempt"] == 0
    assert document["purpose"] == PURPOSE
    assert document["prompt_version"] == PROMPT_VERSION
    assert document["capture_version"] == CAPTURE_VERSION
    assert document["captured_at"]


def test_every_attempt_of_a_repair_round_is_captured(
    db_session: Session, seeded: uuid.UUID, tmp_path: Path
) -> None:
    """Including the final one, which is the attempt that actually propagates."""
    service = capture_service(
        flow_missing_refs(), flow_unknown_ref(), capture_dir=tmp_path, attempts=1
    )
    with pytest.raises(TraceabilityError):
        service.reconstruct(db_session, project_id=seeded)

    written = captures_in(tmp_path)
    assert [d["attempt"] for d in written] == [0, 1]
    assert [d["purpose"] for d in written] == [PURPOSE, REPAIR_PURPOSE]


def test_a_successful_reconstruction_captures_nothing(
    db_session: Session, seeded: uuid.UUID, tmp_path: Path
) -> None:
    service = capture_service(canonical_flow(), capture_dir=tmp_path)
    service.reconstruct(db_session, project_id=seeded)
    assert captures_in(tmp_path) == []


def test_only_the_failed_attempt_of_a_repaired_run_is_captured(
    db_session: Session, seeded: uuid.UUID, tmp_path: Path
) -> None:
    service = capture_service(
        flow_missing_refs(), canonical_flow(), capture_dir=tmp_path, attempts=1
    )
    service.reconstruct(db_session, project_id=seeded)

    written = captures_in(tmp_path)
    assert [d["attempt"] for d in written] == [0]


# a failing capture must not mask the reconstruction error


def test_an_unwritable_capture_directory_does_not_mask_the_error(
    db_session: Session, seeded: uuid.UUID, tmp_path: Path
) -> None:
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("this is a file, so mkdir underneath it must fail", encoding="utf-8")
    service = capture_service(flow_missing_refs(), capture_dir=blocker / "captures")

    with pytest.raises(TraceabilityError) as exc:
        service.reconstruct(db_session, project_id=seeded)
    assert exc.value.details["problems"][0]["kind"] == "missing_refs"


def test_a_raising_capture_does_not_mask_the_error(
    db_session: Session, seeded: uuid.UUID, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Any failure inside capture is swallowed, not just filesystem ones."""

    def boom(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("capture exploded")

    monkeypatch.setattr("app.flow.service.write_rejected_attempt", boom)
    service = capture_service(flow_missing_refs(), capture_dir=tmp_path)

    with pytest.raises(TraceabilityError):
        service.reconstruct(db_session, project_id=seeded)
    assert captures_in(tmp_path) == []


def test_a_failing_capture_still_persists_nothing(
    db_session: Session, seeded: uuid.UUID, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*args: Any, **kwargs: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("app.flow.service.write_rejected_attempt", boom)
    service = capture_service(flow_missing_refs(), capture_dir=tmp_path)
    with pytest.raises(TraceabilityError):
        service.reconstruct(db_session, project_id=seeded)

    assert versions_of(db_session, seeded) == []


# credentials and settings never reach a capture


def test_no_credentials_or_settings_reach_the_capture_file(
    db_session: Session, seeded: uuid.UUID, tmp_path: Path
) -> None:
    secret = "sk-ant-super-secret-value"
    service = FlowReconstructionService(
        provider=FakeProvider(flow_missing_refs()),
        settings=Settings(
            _env_file=None,
            flow_staged_generation=False,
            flow_repair_attempts=0,
            flow_debug_capture_dir=str(tmp_path),
            llm_api_key=secret,
            gemini_api_key=secret,
            openrouter_api_key=secret,
            database_url=f"postgresql+psycopg://user:{secret}@localhost:5432/db",
        ),
    )
    with pytest.raises(TraceabilityError):
        service.reconstruct(db_session, project_id=seeded)

    written = list(tmp_path.glob("*.json"))
    assert written, "the capture must actually have been written"
    for path in written:
        text = path.read_text(encoding="utf-8")
        assert secret not in text
        assert "api_key" not in text
        assert "database_url" not in text
        assert "postgresql" not in text


def test_the_capture_document_has_only_allowlisted_keys() -> None:
    """A new field can only be captured by being added on purpose."""
    attempt = RejectedAttempt(
        project_id="p",
        run_id="r",
        attempt=0,
        purpose=PURPOSE,
        prompt_version=PROMPT_VERSION,
        segment_count=5,
        error_type="LLMError",
        error_code="llm_error",
        error_message="nope",
        problems=[],
        raw_output="{}",
    )
    assert set(attempt.to_document()) == {
        "capture_version",
        "captured_at",
        "project_id",
        "run_id",
        "attempt",
        "purpose",
        "prompt_version",
        "segment_count",
        "provider",
        "model",
        "error",
        "raw_output",
        "rejected_flow",
    }


def sample_attempt(**overrides: Any) -> RejectedAttempt:
    base: dict[str, Any] = {
        "project_id": "p",
        "run_id": "r",
        "attempt": 0,
        "purpose": PURPOSE,
        "prompt_version": PROMPT_VERSION,
        "segment_count": 5,
        "error_type": "LLMError",
        "error_code": "llm_error",
        "error_message": "nope",
        "problems": [],
    }
    return RejectedAttempt(**(base | overrides))


def test_capture_filenames_are_unique_per_attempt() -> None:
    attempt = sample_attempt()
    assert len({capture_filename(attempt) for _ in range(50)}) == 50


def test_a_hostile_run_id_cannot_escape_the_capture_directory() -> None:
    name = capture_filename(sample_attempt(run_id="../../etc/passwd"))
    assert "/" not in name
    assert "\\" not in name
    assert ".." not in name


def test_capture_writes_nothing_to_the_database(
    db_session: Session, seeded: uuid.UUID, tmp_path: Path
) -> None:
    """Captures are files; error_details and the audit rows are unchanged."""
    raw = json.dumps({"marker": "capture-only-4d19"})
    service = capture_service(bad_output(raw_output=raw), capture_dir=tmp_path)
    with pytest.raises(LLMError) as exc:
        service.reconstruct(db_session, project_id=seeded)

    assert "capture-only-4d19" not in json.dumps(exc.value.to_dict())
    assert "capture-only-4d19" in captures_in(tmp_path)[0]["raw_output"]


# --- run-level prompt-version audit (single-pass) -----------------------------


def test_a_single_pass_run_records_the_prompt_version_it_used(
    db_session: Session, seeded: uuid.UUID
) -> None:
    result = service(canonical_flow()).reconstruct(db_session, project_id=seeded)
    summary = db_session.get(ProcessingRun, result.processing_run_id).input_summary

    assert summary["generation"] == "single_pass"
    assert summary["prompt_versions"] == {PURPOSE: PROMPT_VERSION}


def test_the_single_pass_scalar_prompt_version_is_kept(
    db_session: Session, seeded: uuid.UUID
) -> None:
    """Retained for readers that predate `prompt_versions`."""
    result = service(canonical_flow()).reconstruct(db_session, project_id=seeded)
    summary = db_session.get(ProcessingRun, result.processing_run_id).input_summary

    assert summary["prompt_version"] == PROMPT_VERSION
    assert summary["prompt_version"] == summary["prompt_versions"][PURPOSE]
