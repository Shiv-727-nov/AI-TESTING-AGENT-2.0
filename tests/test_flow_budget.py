"""The per-run spend ceiling, and the telemetry that makes a run costable.

Why this exists: one `/process` request could make an unbounded number of
provider calls. The transcript path's call count grows with the transcript, and
`flow_max_segments` was enforced only on the staged and single-pass paths, so a
long upload turned one request into as much spend as it liked. A real run then
truncated at a 16,000-token ceiling that unbounded Gemini 3 thinking had already
consumed 70-97% of, and because failed `llm_calls` rows roll back with the run,
the most expensive calls left no record at all.

No provider is called anywhere here, and no key is read: the guard is pure and
the service is driven through `FakeProvider`.
"""

import json
import uuid
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy.orm import Session

from app.config import Settings
from app.core.errors import AppError, BudgetExceededError, LLMError
from app.flow.budget import RunBudget
from app.flow.service import (
    TRANSCRIPT_EXTRACT_PURPOSE,
    TRANSCRIPT_FLOW_PURPOSE,
    TRANSCRIPT_REPAIR_PURPOSE,
    TRANSCRIPT_SECOND_LOOK_PURPOSE,
    FlowReconstructionService,
)
from app.flow.telemetry import CallTelemetry, append_call_telemetry, read_run_telemetry
from app.models import LLMCall, ProcessingRun
from tests.fakes import FakeProvider
from tests.test_flow_transcript import (
    calls_of,
    chunk_segments,
    english_segments,
    seed_transcript,
    transcript_service,
)
from tests.transcript_flow_fixtures import (
    ENGLISH_FINDINGS,
    batch_for,
    empty_batch,
    merged_evidence,
    synthesis_script,
)


def budget(**overrides: Any) -> RunBudget:
    base: dict[str, Any] = {"max_calls": 3, "max_output_tokens": 30_000}
    return RunBudget(**(base | overrides))


# --- the pure guard ---------------------------------------------------------------


def test_the_call_ceiling_refuses_the_call_that_would_exceed_it() -> None:
    """Pre-flight: the refused call is never made, so it costs nothing."""
    limit = budget(max_calls=2)
    limit.reserve(purpose="a", max_output_tokens=100)
    limit.reserve(purpose="b", max_output_tokens=100)

    with pytest.raises(BudgetExceededError) as exc:
        limit.reserve(purpose="c", max_output_tokens=100)

    assert limit.calls_made == 2, "the refused call is not counted as made"
    assert exc.value.code == "budget_exceeded"
    assert exc.value.details["limit"] == "calls"
    assert exc.value.details["limit_allowed"] == 2
    assert exc.value.details["limit_would_reach"] == 3
    assert exc.value.details["refused_purpose"] == "c"


def test_the_output_ceiling_charges_the_worst_case_before_the_call() -> None:
    """Reserving the ceiling is what makes the guard preventive rather than forensic."""
    limit = budget(max_calls=10, max_output_tokens=10_000)
    limit.reserve(purpose="a", max_output_tokens=9_000)

    with pytest.raises(BudgetExceededError) as exc:
        limit.reserve(purpose="b", max_output_tokens=9_000)

    assert exc.value.details["limit"] == "output_tokens"
    assert exc.value.details["limit_would_reach"] == 18_000


def test_recording_real_usage_releases_the_pessimistic_reservation() -> None:
    """A run of cheap calls is not punished for a worst-case reservation."""
    limit = budget(max_calls=10, max_output_tokens=10_000)
    limit.reserve(purpose="a", max_output_tokens=9_000)
    limit.record(reserved=9_000, input_tokens=500, output_tokens=120, thinking_tokens=90)

    # The 9,000 was released and only 120 charged, so a second call now fits.
    limit.reserve(purpose="b", max_output_tokens=9_000)

    assert limit.to_metrics()["output_tokens"] == 120
    assert limit.to_metrics()["thinking_tokens"] == 90


def test_a_failure_with_no_reported_usage_keeps_its_reservation() -> None:
    """An unknown outcome is read conservatively: it may well have been billed."""
    limit = budget(max_calls=10, max_output_tokens=10_000)
    limit.reserve(purpose="a", max_output_tokens=9_000)

    with pytest.raises(BudgetExceededError):
        limit.reserve(purpose="b", max_output_tokens=9_000)


def test_the_estimate_is_none_only_without_any_pricing() -> None:
    """A hand-built budget may carry no rates; `from_settings` always does."""
    limit = budget()
    limit.reserve(purpose="a", max_output_tokens=100)
    limit.record(reserved=100, input_tokens=1_000_000, output_tokens=1_000_000)

    assert limit.estimated_cost is None
    assert limit.to_metrics()["pricing_configured"] is False
    assert limit.to_metrics()["input_tokens"] == 1_000_000


def test_a_run_prices_itself_with_the_projects_own_rates() -> None:
    """One cost model, so a run's spend and the project total cannot drift apart."""
    limit = RunBudget.from_settings(Settings(_env_file=None), transcript=True)
    limit.reserve(purpose="a", max_output_tokens=100)
    limit.record(reserved=100, input_tokens=1_000_000, output_tokens=1_000_000)

    # INR 50 per 1M text input + INR 300 per 1M output, at the verified rates.
    assert limit.estimated_cost == pytest.approx(50.0 + 300.0)
    assert limit.to_metrics()["estimated_cost_currency"] == "INR"
    assert limit.to_metrics()["pricing_configured"] is True


def test_a_runs_cost_counts_thinking_as_output() -> None:
    """Google prices output including reasoning, so thinking is not free here."""
    limit = RunBudget.from_settings(Settings(_env_file=None), transcript=True)
    limit.reserve(purpose="a", max_output_tokens=100)
    # 100,000 output tokens of which 76,000 are thinking: the audit log's ratio.
    limit.record(reserved=100, output_tokens=100_000, thinking_tokens=76_000)

    assert limit.estimated_cost == pytest.approx(30.0), "100k x INR 300/1M"
    assert limit.to_metrics()["thinking_tokens"] == 76_000


def test_the_metrics_answer_every_question_the_next_run_needs() -> None:
    """Calls, tokens, thinking, exposure and remaining budget, in one place."""
    limit = budget(max_calls=5, max_output_tokens=1_000)
    limit.reserve(purpose="a", max_output_tokens=400)
    limit.record(reserved=400, input_tokens=90, output_tokens=200, thinking_tokens=150)

    metrics = limit.to_metrics()
    assert metrics["calls_made"] == 1
    assert metrics["calls_allowed"] == 5
    assert metrics["calls_remaining"] == 4
    assert metrics["input_tokens"] == 90
    assert metrics["output_tokens"] == 200
    assert metrics["thinking_tokens"] == 150
    assert metrics["thinking_share_of_output"] == 0.75
    assert metrics["output_tokens_remaining"] == 800
    json.dumps(metrics), "must be storable in processing_runs.input_summary"


def test_the_transcript_and_walkthrough_ceilings_are_separate() -> None:
    """The walkthrough path makes one call per screen by design, so it needs its own.

    Applying the transcript ceiling to it would reject work that already
    succeeds, which is why `from_settings` takes the strategy.
    """
    configured = Settings(_env_file=None)
    transcript = RunBudget.from_settings(configured, transcript=True)
    walkthrough = RunBudget.from_settings(configured, transcript=False)

    assert transcript.max_calls == configured.flow_max_provider_calls_per_run == 96
    assert walkthrough.max_calls == configured.flow_max_walkthrough_provider_calls_per_run
    assert walkthrough.max_calls > transcript.max_calls
    assert walkthrough.max_output_tokens > transcript.max_output_tokens


# --- the guard inside a real run --------------------------------------------------


def test_a_planned_run_is_not_refused_by_a_low_call_ceiling(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """**Replaces the test that pinned the opposite**, deliberately.

    It used to assert that `flow_max_provider_calls_per_run=1` stopped this
    fixture at its second call. That is the failure this change exists to
    remove: a real fifteen-chunk transcript made thirty successful calls and
    was then refused at its synthesis, because the ceiling counted planned
    units as if they were retries of a failed request.

    The run now declares its plan (`RunBudget.admit_plan`) before its first
    call, so the ceiling cannot refuse work the plan already accounted for -
    and here with the ceiling *enforced*, which is the stronger statement.
    What it still refuses is pinned by
    `test_the_call_ceiling_still_refuses_calls_beyond_the_plan`.
    """
    segments = english_segments()
    seed_transcript(db_session, project_id, segments)
    chunks = chunk_segments(segments)
    assert len(chunks) > 1, "the fixture must need more calls than the ceiling allows"
    batches = [
        batch_for([s.segment_id for s in chunk.segments], ENGLISH_FINDINGS[:3]) for chunk in chunks
    ]
    evidence = merged_evidence(batches)
    service = transcript_service(
        *batches,
        *synthesis_script(evidence),
        attempts=0,
        flow_max_provider_calls_per_run=1,
        llm_budget_enforced=True,
    )

    result = service.reconstruct(db_session, project_id=project_id)

    assert len(calls_of(service)) > 1, "every planned chunk was asked about"
    run = db_session.get(ProcessingRun, result.processing_run_id)
    reported = run.input_summary["run_budget"]
    # The count is still taken and still reported: the ceiling stopped
    # refusing, it did not stop measuring.
    assert reported["calls_made"] == len(calls_of(service))
    assert reported["calls_configured"] == 1
    assert reported["calls_planned"] >= len(chunks)
    assert reported["calls_allowed"] == 1 + reported["calls_planned"]


def test_the_call_ceiling_still_refuses_calls_beyond_the_plan() -> None:
    """A declared plan widens the ceiling by exactly itself, and no further.

    The distinction the old ceiling could not make: three planned units are
    three calls the run is entitled to, while the allowance on top is what
    bounds everything it did not plan.
    """
    limit = budget(max_calls=2)
    limit.admit_plan(3, stage="extract")
    assert limit.call_ceiling == 5

    for index in range(5):
        limit.reserve(purpose=f"call-{index}", max_output_tokens=100)

    with pytest.raises(BudgetExceededError) as exc:
        limit.reserve(purpose="one-too-many", max_output_tokens=100)
    assert exc.value.details["limit"] == "calls"
    assert exc.value.details["limit_allowed"] == 5


def test_declaring_the_same_stage_twice_does_not_inflate_the_ceiling() -> None:
    """A resumed run re-plans the chunks an earlier request already finished."""
    limit = budget(max_calls=2)
    limit.admit_plan(4, stage="extract")
    limit.admit_plan(4, stage="extract")
    assert limit.call_ceiling == 6, "the stage's figure is replaced, not added"

    limit.admit_plan(3, stage="represent")
    assert limit.call_ceiling == 9, "a different stage is its own plan"


def test_an_unenforced_call_ceiling_does_not_stop_the_run() -> None:
    """The deployment's spending policy governs this ceiling like every other."""
    limit = budget(max_calls=1, enforce_calls=False)
    for index in range(6):
        limit.reserve(purpose=f"call-{index}", max_output_tokens=10)

    assert limit.calls_made == 6, "unenforced means measured, never unrecorded"
    assert limit.to_metrics()["calls_enforced"] is False


def test_a_run_stops_at_its_output_token_ceiling(
    db_session: Session, project_id: uuid.UUID
) -> None:
    segments = english_segments()
    seed_transcript(db_session, project_id, segments)
    chunks = chunk_segments(segments)
    batches = [
        batch_for([s.segment_id for s in chunk.segments], ENGLISH_FINDINGS[:3]) for chunk in chunks
    ]
    # Two extraction calls' worth of ceiling, and the fixture needs more.
    #
    # `llm_budget_enforced=True` is now explicit: a *usage* ceiling refuses
    # only where the deployment says ceilings may refuse. With it off - the
    # default, and what this deployment runs - the same run proceeds and is
    # merely measured, which is pinned by
    # `test_an_unenforced_output_ceiling_does_not_stop_the_run` below.
    service = transcript_service(
        *batches,
        attempts=0,
        flow_max_provider_calls_per_run=100,
        flow_max_output_tokens_per_run=10_000,
        llm_budget_enforced=True,
    )

    with pytest.raises(BudgetExceededError) as exc:
        service.reconstruct(db_session, project_id=project_id)

    assert exc.value.details["limit"] == "output_tokens"
    assert len(calls_of(service)) == 1


def test_the_budget_is_not_repairable_and_is_not_an_llm_error(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Re-asking is another call, which is the thing being refused."""
    segments = english_segments()
    seed_transcript(db_session, project_id, segments)
    chunks = chunk_segments(segments)
    batches = [
        batch_for([s.segment_id for s in chunk.segments], ENGLISH_FINDINGS[:3]) for chunk in chunks
    ]
    # Driven by the output-token ceiling rather than the call count: this test
    # is about what a budget refusal *is* - not repairable, not an `LLMError` -
    # and the call count no longer refuses a call the plan covers, which is the
    # subject of `test_a_planned_run_is_not_refused_by_a_low_call_ceiling`.
    service = transcript_service(
        *batches,
        attempts=3,
        flow_max_output_tokens_per_run=10_000,
        llm_budget_enforced=True,
    )

    with pytest.raises(BudgetExceededError) as exc:
        service.reconstruct(db_session, project_id=project_id)

    assert "repairable" not in exc.value.details
    assert len(calls_of(service)) == 1, "the repair bound did not buy extra calls"


def test_the_budget_counts_every_kind_of_transcript_call(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """First passes, second looks, synthesis and coverage repair all count."""
    segments = english_segments()
    seed_transcript(db_session, project_id, segments)
    chunks = chunk_segments(segments)
    # A partial first chunk, so a second look fires and is counted too.
    first_ids = [s.segment_id for s in chunks[0].segments]
    partial = batch_for(first_ids[:-4], ENGLISH_FINDINGS[:3])
    second = batch_for(first_ids[-4:], ENGLISH_FINDINGS[3:5])
    rest = [empty_batch() for _ in chunks[1:]]
    evidence = merged_evidence([partial, second, *rest])
    service = transcript_service(
        partial,
        second,
        *rest,
        *synthesis_script(evidence),
        attempts=0,
        flow_max_provider_calls_per_run=100,
    )

    service.reconstruct(db_session, project_id=project_id)

    purposes = [c.purpose for c in calls_of(service)]
    assert TRANSCRIPT_SECOND_LOOK_PURPOSE in purposes, "the second look is counted too"
    assert TRANSCRIPT_FLOW_PURPOSE in purposes
    assert service._budget.calls_made == len(purposes)


def test_a_successful_run_reports_its_budget_in_the_processing_run(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Telemetry an operator reads before deciding to run again."""
    segments = english_segments()
    seed_transcript(db_session, project_id, segments)
    chunks = chunk_segments(segments)
    batches = [
        batch_for([s.segment_id for s in chunk.segments], ENGLISH_FINDINGS[:3]) for chunk in chunks
    ]
    evidence = merged_evidence(batches)
    service = transcript_service(*batches, *synthesis_script(evidence), attempts=0)

    result = service.reconstruct(db_session, project_id=project_id)

    run = db_session.get(ProcessingRun, result.processing_run_id)
    reported = run.input_summary["run_budget"]
    assert reported["calls_made"] == len(calls_of(service))
    # Derived from configuration rather than pinned, so sizing the ceiling for
    # a longer input does not break an assertion about bookkeeping. The run's
    # declared plan is the second term: `calls_allowed` is the setting plus
    # what this input planned, and both are reported separately so the sum can
    # be read back apart. See `RunBudget.admit_plan`.
    configured = Settings(_env_file=None).flow_max_provider_calls_per_run
    assert reported["calls_configured"] == configured
    assert reported["calls_planned"] > 0, "the transcript declared its chunk plan"
    assert reported["calls_allowed"] == configured + reported["calls_planned"]
    assert reported["calls_remaining"] == reported["calls_allowed"] - reported["calls_made"]
    assert reported["output_tokens"] > 0
    assert reported["estimated_cost"] is not None, "the verified rates are configured"
    assert reported["estimated_cost_currency"] == "INR"


# --- purpose-specific ceilings ----------------------------------------------------


def test_each_transcript_purpose_asks_for_its_own_ceiling_and_thinking_level(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """One global 16,000 is what truncated a real run; each stage now differs."""
    segments = english_segments()
    seed_transcript(db_session, project_id, segments)
    chunks = chunk_segments(segments)
    first_ids = [s.segment_id for s in chunks[0].segments]
    # Partial first chunk so a second look fires, and a short flow so the gap
    # is handed to a repair stage too. With the representation stage off, that
    # stage is the coverage repair, which keeps this run's four purposes the
    # four it has always asserted; the representation stage's own ceiling is
    # pinned by `test_the_representation_stage_asks_for_its_own_ceiling`.
    partial = batch_for(first_ids[:-4], ENGLISH_FINDINGS[:4])
    second = batch_for(first_ids[-4:], ENGLISH_FINDINGS[4:6])
    rest = [empty_batch() for _ in chunks[1:]]
    evidence = merged_evidence(
        [partial, second, *rest]  # type: ignore[list-item]
    )
    from tests.transcript_flow_fixtures import additions_for

    service = transcript_service(
        partial,
        second,
        *rest,
        *synthesis_script(evidence, drop=1),
        additions_for(evidence[-1:]),
        attempts=1,
        transcript_max_representation_batches=0,
    )
    configured = Settings(_env_file=None)

    service.reconstruct(db_session, project_id=project_id)

    expected = {
        TRANSCRIPT_EXTRACT_PURPOSE: (
            configured.transcript_extraction_max_output_tokens,
            configured.transcript_extraction_thinking_level,
        ),
        TRANSCRIPT_SECOND_LOOK_PURPOSE: (
            configured.transcript_second_look_max_output_tokens,
            configured.transcript_second_look_thinking_level,
        ),
        TRANSCRIPT_FLOW_PURPOSE: (
            configured.transcript_synthesis_max_output_tokens,
            configured.transcript_synthesis_thinking_level,
        ),
        TRANSCRIPT_REPAIR_PURPOSE: (
            configured.transcript_coverage_repair_max_output_tokens,
            configured.transcript_coverage_repair_thinking_level,
        ),
    }
    seen = {c.purpose for c in calls_of(service)}
    assert set(expected) <= seen, f"every purpose must appear; saw {seen}"
    for call in calls_of(service):
        if call.purpose in expected:
            ceiling, thinking = expected[call.purpose]
            assert call.max_output_tokens == ceiling, call.purpose
            assert call.thinking_level == thinking, call.purpose


def test_extraction_and_second_look_ask_for_low_thinking() -> None:
    """The two reading stages, where thinking is the bulk of the bill."""
    configured = Settings(_env_file=None)
    assert configured.transcript_extraction_thinking_level == "low"
    assert configured.transcript_second_look_thinking_level == "low"


def test_the_second_look_ceiling_is_smaller_than_extractions() -> None:
    """Its catalogue is a few segments, so its ceiling should not be a chunk's."""
    configured = Settings(_env_file=None)
    assert (
        configured.transcript_second_look_max_output_tokens
        < configured.transcript_extraction_max_output_tokens
    )


def test_no_transcript_ceiling_is_the_old_global_default() -> None:
    """Every stage was sharing 16,000; none should still be relying on it."""
    configured = Settings(_env_file=None)
    assert configured.llm_max_output_tokens == 16_000
    for value in (
        configured.transcript_extraction_max_output_tokens,
        configured.transcript_second_look_max_output_tokens,
        configured.transcript_synthesis_max_output_tokens,
        configured.transcript_coverage_repair_max_output_tokens,
    ):
        assert value < configured.llm_max_output_tokens


def test_the_walkthrough_path_keeps_the_global_ceiling_and_no_thinking_config(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """The protected subsystem's requests must be byte-identical in these respects.

    A transcript-shaped fix must not quietly re-tune the pipeline that already
    works, so the staged path still sends the configured global ceiling and no
    thinking level at all.
    """
    from tests.flow_fixtures import canonical_flow
    from tests.test_flow_service import seed_document

    seed_document(db_session, project_id)
    configured = Settings(_env_file=None, flow_repair_attempts=0, flow_staged_generation=False)
    service = FlowReconstructionService(
        provider=FakeProvider.always(canonical_flow()), settings=configured
    )

    service.reconstruct(db_session, project_id=project_id)

    assert calls_of(service), "the run must have made a call to assert anything about"
    for call in calls_of(service):
        assert call.max_output_tokens == configured.llm_max_output_tokens
        assert call.thinking_level is None, "no thinking configuration is sent"


# --- the transcript segment cap ---------------------------------------------------


def test_a_transcript_over_the_accepted_input_size_fails_before_any_call(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """An oversized transcript still fails before any call — on the right bound.

    This used to be checked against `flow_max_segments`, which is the catalogue
    one *call* may carry. That conflated two questions: a 600-segment
    transcript is not one call of 600 segments, it is thirty-four calls of
    eighteen, so a per-call bound was refusing work the architecture can do.

    The property worth keeping is the one this still asserts: a transcript above
    what a run accepts is refused before a single provider call, and never by
    truncating. Only the bound it is measured against changed.
    """
    segments = english_segments()
    seed_transcript(db_session, project_id, segments)
    service = transcript_service(attempts=0, flow_max_total_segments=len(segments) - 1)

    with pytest.raises(AppError) as exc:
        service.reconstruct(db_session, project_id=project_id)

    assert "more source segments than one reconstruction accepts" in exc.value.message
    assert exc.value.details["segment_count"] == len(segments)
    assert exc.value.details["max_total_segments"] == len(segments) - 1
    assert exc.value.details["setting"] == "FLOW_MAX_TOTAL_SEGMENTS"
    assert calls_of(service) == [], "no provider call was made"


def test_the_per_call_cap_no_longer_refuses_a_chunked_transcript(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """The regression this replaces: `flow_max_segments` is per call, not per run.

    With the per-call cap set below the transcript's length the run used to be
    refused outright. It now proceeds, because no call carries the whole
    catalogue — `chunk_segments` bounds each one well under the cap.
    """
    segments = english_segments()
    seed_transcript(db_session, project_id, segments)
    # The first extraction call fails, which is the cheapest way to prove the
    # run reached extraction at all instead of being refused up front.
    service = transcript_service(
        LLMError("reached extraction"), attempts=0, max_segments=len(segments) - 1
    )

    with pytest.raises(LLMError, match="reached extraction"):
        service.reconstruct(db_session, project_id=project_id)

    calls = calls_of(service)
    assert calls, "extraction was reached rather than refused up front"
    assert calls[0].purpose == TRANSCRIPT_EXTRACT_PURPOSE


def test_a_transcript_at_the_cap_is_still_processed(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """The cap is a limit, not an off-by-one."""
    segments = english_segments()
    seed_transcript(db_session, project_id, segments)
    chunks = chunk_segments(segments)
    batches = [
        batch_for([s.segment_id for s in chunk.segments], ENGLISH_FINDINGS[:3]) for chunk in chunks
    ]
    evidence = merged_evidence(batches)
    service = transcript_service(
        *batches, *synthesis_script(evidence), attempts=0, max_segments=len(segments)
    )

    result = service.reconstruct(db_session, project_id=project_id)

    assert result.traceability.ok is True


# --- durable telemetry ------------------------------------------------------------


def test_telemetry_records_one_line_per_call(tmp_path: Path) -> None:
    append_call_telemetry(
        tmp_path,
        CallTelemetry(run_id="run-1", project_id="p", purpose="x", attempt=0, status="succeeded"),
    )
    append_call_telemetry(
        tmp_path,
        CallTelemetry(run_id="run-1", project_id="p", purpose="y", attempt=1, status="failed"),
    )

    records = read_run_telemetry(tmp_path, "run-1")
    assert [r["purpose"] for r in records] == ["x", "y"]
    assert records[0]["telemetry_version"] == 1


def test_telemetry_never_writes_a_prompt_or_a_credential(tmp_path: Path) -> None:
    """The allowlist is the guarantee: there is no field a prompt could travel in."""
    append_call_telemetry(
        tmp_path,
        CallTelemetry(
            run_id="run-1",
            project_id="p",
            purpose="x",
            attempt=0,
            status="succeeded",
            auth="api_key",
        ),
    )

    written = (tmp_path / "run_run-1.jsonl").read_text(encoding="utf-8")
    record = json.loads(written)
    assert record["auth"] == "api_key", "the mode is a label"
    assert set(record) == {
        "telemetry_version",
        "recorded_at",
        "run_id",
        "project_id",
        "purpose",
        "attempt",
        "status",
        "provider",
        "model",
        "endpoint",
        "auth",
        "project",
        "location",
        "max_output_tokens",
        "thinking_level",
        "response_schema",
        "response_schema_fingerprint",
        "prompt_version",
        "segment_count",
        "input_tokens",
        "output_tokens",
        "thinking_tokens",
        "latency_ms",
        "stop_reason",
        "error_type",
        "error_code",
        "calls_made",
        "run_output_tokens",
        "run_estimated_cost",
    }, "every field is named in the allowlist; none can carry a prompt"


def test_a_malformed_trailing_line_does_not_make_the_file_unreadable(tmp_path: Path) -> None:
    append_call_telemetry(
        tmp_path,
        CallTelemetry(run_id="r", project_id="p", purpose="x", attempt=0, status="ok"),
    )
    with (tmp_path / "run_r.jsonl").open("a", encoding="utf-8") as handle:
        handle.write("{truncated\n")

    assert len(read_run_telemetry(tmp_path, "r")) == 1


def test_telemetry_survives_a_rolled_back_run(
    db_session: Session, project_id: uuid.UUID, tmp_path: Path
) -> None:
    """The case `llm_calls` cannot cover: a failed run's rows are rolled back.

    The most expensive calls in this system are the ones that failed, and they
    used to leave nothing behind at all.
    """
    segments = english_segments()
    seed_transcript(db_session, project_id, segments)
    chunks = chunk_segments(segments)
    batches = [
        batch_for([s.segment_id for s in chunk.segments], ENGLISH_FINDINGS[:3]) for chunk in chunks
    ]
    # Any refusal after exactly one call will do, and the output-token ceiling
    # is the one that still refuses a count the plan does not cover. See
    # `test_a_planned_run_is_not_refused_by_a_low_call_ceiling`.
    service = transcript_service(
        *batches,
        attempts=0,
        flow_max_output_tokens_per_run=10_000,
        llm_budget_enforced=True,
        flow_telemetry_dir=str(tmp_path),
    )

    with pytest.raises(BudgetExceededError):
        service.reconstruct(db_session, project_id=project_id)
    run_id = str(db_session.query(ProcessingRun).one().id)
    db_session.rollback()

    assert db_session.query(LLMCall).count() == 0, "the rows are gone, as before"
    records = read_run_telemetry(tmp_path, run_id)
    assert len(records) == 1, "but the call is still costable"
    assert all(r["purpose"] == TRANSCRIPT_EXTRACT_PURPOSE for r in records)
    assert all(r["max_output_tokens"] == 10_000 for r in records)
    assert all(r["thinking_level"] == "low" for r in records)


def test_an_unwritable_telemetry_directory_does_not_fail_the_run(
    db_session: Session, project_id: uuid.UUID, tmp_path: Path
) -> None:
    """Telemetry must never replace the operation it was measuring."""
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("", encoding="utf-8")
    segments = english_segments()
    seed_transcript(db_session, project_id, segments)
    chunks = chunk_segments(segments)
    batches = [
        batch_for([s.segment_id for s in chunk.segments], ENGLISH_FINDINGS[:3]) for chunk in chunks
    ]
    evidence = merged_evidence(batches)
    service = transcript_service(
        *batches,
        *synthesis_script(evidence),
        attempts=0,
        flow_telemetry_dir=str(blocker),
    )

    result = service.reconstruct(db_session, project_id=project_id)

    assert result.traceability.ok is True
